"""
Joint Super-Resolution + Denoising Restoration Network
=======================================================

Architecture:
  Input (NoisyLR) -> Shallow Feature Extraction -> Degradation Estimator (FiLM cond.)
    -> Dual-Branch Core (Structure branch + Detail branch, NAFNet blocks)
    -> Frequency Gate Fusion
    -> Mixture-of-Experts head (sparse top-k routing)
    -> PixelShuffle Upsampler (x2)
    -> Log-domain residual output head
  -> Output (Restored HR)

Designed for: 256x256 -> 512x512 and 128x128 -> 256x256 (2x joint SR + denoise)
Backbone building block: simplified NAFNet block (no softmax attention -> fast).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Basic building blocks
# ---------------------------------------------------------------------------

class SimpleGate(nn.Module):
    """Splits channels in half and multiplies them together (NAFNet gating)."""
    def forward(self, x):
        x1, x2 = x.chunk(2, dim=1)
        return x1 * x2


class FiLM(nn.Module):
    """Feature-wise Linear Modulation: scale + shift features from a conditioning vector."""
    def __init__(self, cond_dim, num_channels):
        super().__init__()
        self.to_scale_shift = nn.Linear(cond_dim, num_channels * 2)

    def forward(self, x, cond):
        # x: (B, C, H, W), cond: (B, cond_dim)
        scale_shift = self.to_scale_shift(cond)  # (B, 2C)
        scale, shift = scale_shift.chunk(2, dim=1)
        scale = scale.unsqueeze(-1).unsqueeze(-1)  # (B, C, 1, 1)
        shift = shift.unsqueeze(-1).unsqueeze(-1)
        return x * (1 + scale) + shift


class NAFBlock(nn.Module):
    """
    Simplified NAFNet block:
      LayerNorm -> 1x1 conv -> depthwise 3x3 conv -> SimpleGate -> channel attention
      -> 1x1 conv -> residual add
      LayerNorm -> 1x1 conv -> SimpleGate -> 1x1 conv -> residual add  (feed-forward part)
    Optionally FiLM-conditioned on a degradation embedding.
    """
    def __init__(self, channels, cond_dim=None, expand=2):
        super().__init__()
        hidden = channels * expand

        self.norm1 = nn.GroupNorm(1, channels)  # channel-wise layernorm-like
        self.conv1 = nn.Conv2d(channels, hidden, 1)
        self.dwconv = nn.Conv2d(hidden, hidden, 3, padding=1, groups=hidden)
        self.gate1 = SimpleGate()  # hidden -> hidden // 2
        # simplified channel attention (squeeze-excite style, no softmax)
        self.sca = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(hidden // 2, hidden // 2, 1),
        )
        self.conv2 = nn.Conv2d(hidden // 2, channels, 1)

        self.norm2 = nn.GroupNorm(1, channels)
        self.conv3 = nn.Conv2d(channels, hidden, 1)
        self.gate2 = SimpleGate()
        self.conv4 = nn.Conv2d(hidden // 2, channels, 1)

        self.film = FiLM(cond_dim, channels) if cond_dim is not None else None

        # learnable residual scaling (helps stabilize deep stacks)
        self.beta = nn.Parameter(torch.zeros(1, channels, 1, 1))
        self.gamma = nn.Parameter(torch.zeros(1, channels, 1, 1))

    def forward(self, x, cond=None):
        # --- spatial mixing branch ---
        y = self.norm1(x)
        if self.film is not None and cond is not None:
            y = self.film(y, cond)
        y = self.conv1(y)
        y = self.dwconv(y)
        y = self.gate1(y)
        y = y * torch.sigmoid(self.sca(y))  # simplified channel attention
        y = self.conv2(y)
        x = x + y * self.beta

        # --- feed-forward branch ---
        z = self.norm2(x)
        z = self.conv3(z)
        z = self.gate2(z)
        z = self.conv4(z)
        x = x + z * self.gamma

        return x


class NAFGroup(nn.Module):
    """Stack of NAFBlocks, all sharing the same FiLM conditioning vector."""
    def __init__(self, channels, num_blocks, cond_dim=None):
        super().__init__()
        self.blocks = nn.ModuleList(
            [NAFBlock(channels, cond_dim=cond_dim) for _ in range(num_blocks)]
        )

    def forward(self, x, cond=None):
        for block in self.blocks:
            x = block(x, cond)
        return x


# ---------------------------------------------------------------------------
# [2] Degradation Estimator
# ---------------------------------------------------------------------------

class DegradationEstimator(nn.Module):
    """
    Small side-network estimating a per-image degradation/noise-severity embedding.
    Used to FiLM-condition the restoration core (stronger conditioning on the
    detail branch, since that's where noise-vs-edge conflict lives).
    """
    def __init__(self, in_channels=3, embed_dim=32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, 16, 3, stride=2, padding=1), nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(16, 32, 3, stride=2, padding=1), nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(32, 32, 3, stride=2, padding=1), nn.LeakyReLU(0.1, inplace=True),
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(32, embed_dim)

    def forward(self, x):
        feat = self.net(x)
        feat = self.pool(feat).flatten(1)
        embed = self.fc(feat)
        return embed  # (B, embed_dim)


# ---------------------------------------------------------------------------
# [3] Dual-Branch Restoration Core
# ---------------------------------------------------------------------------

class DualBranchCore(nn.Module):
    """
    Structure branch: operates on a low-pass (avg-pooled + upsampled back) version
                       of the features -> global content / layout.
    Detail branch:    operates on the high-frequency residual (features - low_pass)
                       -> fine detail vs. noise decision, more strongly FiLM-conditioned.
    """
    def __init__(self, channels, cond_dim, struct_blocks=5, detail_blocks=5):
        super().__init__()
        self.structure_branch = NAFGroup(channels, struct_blocks, cond_dim=cond_dim)
        self.detail_branch = NAFGroup(channels, detail_blocks, cond_dim=cond_dim)

        # a learned scale on how strongly degradation conditioning hits the detail branch
        self.detail_cond_gain = nn.Parameter(torch.tensor(1.5))

    @staticmethod
    def low_pass(x, kernel_size=5):
        pad = kernel_size // 2
        return F.avg_pool2d(x, kernel_size, stride=1, padding=pad, count_include_pad=False)

    def forward(self, feat, cond):
        low = self.low_pass(feat)
        high = feat - low

        struct_out = self.structure_branch(low, cond)
        detail_out = self.detail_branch(high, cond * self.detail_cond_gain)

        return struct_out, detail_out


class FrequencyGateFusion(nn.Module):
    """
    Learned per-pixel gate deciding how much high-frequency detail to trust
    (implicit noise-vs-edge classifier), fusing structure + detail branches.
    """
    def __init__(self, channels):
        super().__init__()
        self.gate_conv = nn.Sequential(
            nn.Conv2d(channels * 2, channels, 3, padding=1),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(channels, channels, 1),
            nn.Sigmoid(),
        )

    def forward(self, struct_out, detail_out):
        gate = self.gate_conv(torch.cat([struct_out, detail_out], dim=1))
        fused = struct_out + gate * detail_out
        return fused, gate


# ---------------------------------------------------------------------------
# [5] Mixture-of-Experts Head (sparse routing)
# ---------------------------------------------------------------------------

class ExpertBlock(nn.Module):
    """A small specialist NAFGroup (no FiLM needed here, kept lightweight)."""
    def __init__(self, channels, num_blocks=2):
        super().__init__()
        self.body = NAFGroup(channels, num_blocks, cond_dim=None)

    def forward(self, x):
        return self.body(x)


class MoEHead(nn.Module):
    """
    A handful of lightweight expert branches with a learned gating network.
    At inference, only the top-k experts (default k=1) are actually executed,
    keeping compute close to a single-expert forward pass.
    """
    def __init__(self, channels, num_experts=3, top_k=1):
        super().__init__()
        self.num_experts = num_experts
        self.top_k = top_k
        self.experts = nn.ModuleList([ExpertBlock(channels) for _ in range(num_experts)])
        self.gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(channels, channels // 2),
            nn.ReLU(inplace=True),
            nn.Linear(channels // 2, num_experts),
        )

    def forward(self, x):
        B = x.shape[0]
        logits = self.gate(x)                      # (B, num_experts)
        weights = F.softmax(logits, dim=-1)         # (B, num_experts)

        topk_w, topk_idx = torch.topk(weights, self.top_k, dim=-1)  # (B, top_k)
        topk_w = topk_w / topk_w.sum(dim=-1, keepdim=True)          # renormalize

        out = torch.zeros_like(x)

        if self.training:
            # dense path during training so all experts get gradient signal
            for e_idx, expert in enumerate(self.experts):
                e_out = expert(x)
                w = weights[:, e_idx].view(B, 1, 1, 1)
                out = out + w * e_out
        else:
            # sparse path at inference: only run selected experts, per-sample
            for b in range(B):
                acc = None
                for k in range(self.top_k):
                    e_idx = topk_idx[b, k].item()
                    w = topk_w[b, k]
                    e_out = self.experts[e_idx](x[b : b + 1])
                    acc = e_out * w if acc is None else acc + e_out * w
                out[b : b + 1] = acc

        return out, weights


# ---------------------------------------------------------------------------
# [6] PixelShuffle Upsampler
# ---------------------------------------------------------------------------

class PixelShuffleUpsampler(nn.Module):
    def __init__(self, channels, scale=2):
        super().__init__()
        self.conv = nn.Conv2d(channels, channels * (scale ** 2), 3, padding=1)
        self.shuffle = nn.PixelShuffle(scale)
        self.act = nn.LeakyReLU(0.1, inplace=True)
        self.refine = nn.Conv2d(channels, channels, 3, padding=1)

    def forward(self, x):
        x = self.act(self.conv(x))
        x = self.shuffle(x)
        x = self.refine(x)
        return x


# ---------------------------------------------------------------------------
# [7] Log-Domain Residual Output Head
# ---------------------------------------------------------------------------

class LogResidualHead(nn.Module):
    """
    Predicts a log-domain residual on top of a cheap bicubic-upsampled anchor,
    matching the multiplicative nature of speckle noise:
        noisy ~= clean * (1 + noise)
    """
    def __init__(self, channels, out_channels=3, eps=1e-3):
        super().__init__()
        self.eps = eps
        self.to_residual = nn.Conv2d(channels, out_channels, 3, padding=1)

    def forward(self, feat, lr_input, scale=2):
        anchor = F.interpolate(lr_input, scale_factor=scale, mode="bicubic", align_corners=False)
        anchor = anchor.clamp(min=0.0)  # avoid log of negatives

        log_residual = self.to_residual(feat)
        log_residual = log_residual.clamp(-8.0, 8.0)  # clamp to prevent exp() overflow and 0*inf NaN backprop
        out = torch.exp(torch.log(anchor + self.eps) + log_residual) - self.eps
        out = out.clamp(0.0, 1.0)
        return out


# ---------------------------------------------------------------------------
# Full Model
# ---------------------------------------------------------------------------

class RestorationNet(nn.Module):
    """
    End-to-end joint super-resolution + denoising network.

    Args:
        in_channels: input image channels (3 for RGB, 1 for grayscale)
        base_channels: feature width used throughout the core
        cond_dim: dimensionality of the degradation embedding
        struct_blocks / detail_blocks: depth of each branch
        num_experts / top_k: MoE head configuration
        scale: upsampling factor (2, matching 256->512 / 128->256)
    """
    def __init__(
        self,
        in_channels=1,
        base_channels=48,
        cond_dim=32,
        struct_blocks=5,
        detail_blocks=5,
        num_experts=3,
        top_k=1,
        scale=2,
    ):
        super().__init__()
        self.scale = scale

        # [1] shallow feature extraction
        self.shallow = nn.Conv2d(in_channels, base_channels, 3, padding=1)

        # [2] degradation estimator
        self.degrad_estimator = DegradationEstimator(in_channels, embed_dim=cond_dim)

        # [3] dual-branch core
        self.dual_branch = DualBranchCore(
            base_channels, cond_dim, struct_blocks=struct_blocks, detail_blocks=detail_blocks
        )

        # [4] frequency gate fusion
        self.fusion = FrequencyGateFusion(base_channels)

        # [5] MoE head
        self.moe = MoEHead(base_channels, num_experts=num_experts, top_k=top_k)

        # [6] upsampler
        self.upsampler = PixelShuffleUpsampler(base_channels, scale=scale)

        # [7] output head
        self.output_head = LogResidualHead(base_channels, out_channels=in_channels)

    def forward(self, x):
        """
        x: (B, C, H, W) noisy low-res input, values in [0, 1]
        returns: (B, C, H*scale, W*scale) restored image, values in [0, 1]
        """
        cond = self.degrad_estimator(x)                  # (B, cond_dim)

        feat = self.shallow(x)                            # (B, base_ch, H, W)
        struct_out, detail_out = self.dual_branch(feat, cond)
        fused, gate = self.fusion(struct_out, detail_out)  # (B, base_ch, H, W)

        moe_out, expert_weights = self.moe(fused)
        feat_final = fused + moe_out                       # residual around fused features

        up_feat = self.upsampler(feat_final)                # (B, base_ch, H*scale, W*scale)
        out = self.output_head(up_feat, x, scale=self.scale)

        return out


# ---------------------------------------------------------------------------
# Quick self-test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import gc

    for h, w in [(256, 256), (128, 128)]:
        model = RestorationNet(in_channels=1, base_channels=48)
        n_params = sum(p.numel() for p in model.parameters())

        model.eval()
        x = torch.rand(1, 1, h, w)
        with torch.no_grad():
            y = model(x)
        print(f"[eval]  input {tuple(x.shape)} -> output {tuple(y.shape)} | params: {n_params/1e6:.2f}M")
        del y
        gc.collect()

        # also test training mode (dense MoE path) with a smaller crop to keep memory sane on this box
        model.train()
        x_small = torch.rand(1, 1, 64, 64)
        y_train = model(x_small)
        loss = y_train.mean()
        loss.backward()
        print(f"  [train] forward+backward OK on 64x64 crop, loss={loss.item():.4f}")

        del model, x, x_small, y_train, loss
        gc.collect()
