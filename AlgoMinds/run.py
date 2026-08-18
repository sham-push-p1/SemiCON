#!/usr/bin/env python3
"""
KLA Problem Statement: AI-Based Restoration of Degraded Images
Entry Script: run.py (Self-Contained Model & Inference Engine)

Usage:
    python run.py <input-dir> <output-dir>

Execution Requirements:
    - Reads all .npy files from <input-dir>
    - Creates <output-dir> if missing
    - Generates one restored .npy file for every input file with identical filename
    - Outputs are grayscale float32 arrays with shape (H, W)
    - Output values clamped to [0, 1] with zero NaN / Inf values
    - Target resolution: 2x upscaled (joint super-resolution + denoising)
    - Runs on NVIDIA GPU (CUDA) if available, fallback to CPU
    - Completely offline execution with zero internet or manual intervention
"""

import argparse
import glob
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ===========================================================================
# Model Architecture (RestorationNet)
# ===========================================================================

class SimpleGate(nn.Module):
    """Splits channels in half and multiplies them together (NAFNet gating)."""
    def forward(self, x):
        x1, x2 = x.chunk(2, dim=1)
        return x1 * x2


class FiLM(nn.Module):
    """Feature-wise Linear Modulation: scale + shift features from conditioning vector."""
    def __init__(self, cond_dim, num_channels):
        super().__init__()
        self.to_scale_shift = nn.Linear(cond_dim, num_channels * 2)

    def forward(self, x, cond):
        scale_shift = self.to_scale_shift(cond)
        scale, shift = scale_shift.chunk(2, dim=1)
        scale = scale.unsqueeze(-1).unsqueeze(-1)
        shift = shift.unsqueeze(-1).unsqueeze(-1)
        return x * (1 + scale) + shift


class NAFBlock(nn.Module):
    """Simplified FiLM-conditioned NAFNet block."""
    def __init__(self, channels, cond_dim=None, expand=2):
        super().__init__()
        hidden = channels * expand

        self.norm1 = nn.GroupNorm(1, channels)
        self.conv1 = nn.Conv2d(channels, hidden, 1)
        self.dwconv = nn.Conv2d(hidden, hidden, 3, padding=1, groups=hidden)
        self.gate1 = SimpleGate()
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
        self.beta = nn.Parameter(torch.zeros(1, channels, 1, 1))
        self.gamma = nn.Parameter(torch.zeros(1, channels, 1, 1))

    def forward(self, x, cond=None):
        y = self.norm1(x)
        if self.film is not None and cond is not None:
            y = self.film(y, cond)
        y = self.conv1(y)
        y = self.dwconv(y)
        y = self.gate1(y)
        y = y * torch.sigmoid(self.sca(y))
        y = self.conv2(y)
        x = x + y * self.beta

        z = self.norm2(x)
        z = self.conv3(z)
        z = self.gate2(z)
        z = self.conv4(z)
        x = x + z * self.gamma

        return x


class NAFGroup(nn.Module):
    def __init__(self, channels, num_blocks, cond_dim=None):
        super().__init__()
        self.blocks = nn.ModuleList(
            [NAFBlock(channels, cond_dim=cond_dim) for _ in range(num_blocks)]
        )

    def forward(self, x, cond=None):
        for block in self.blocks:
            x = block(x, cond)
        return x


class DegradationEstimator(nn.Module):
    def __init__(self, in_channels=1, embed_dim=32):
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
        return self.fc(feat)


class DualBranchCore(nn.Module):
    def __init__(self, channels, cond_dim, struct_blocks=5, detail_blocks=5):
        super().__init__()
        self.structure_branch = NAFGroup(channels, struct_blocks, cond_dim=cond_dim)
        self.detail_branch = NAFGroup(channels, detail_blocks, cond_dim=cond_dim)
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


class ExpertBlock(nn.Module):
    def __init__(self, channels, num_blocks=2):
        super().__init__()
        self.body = NAFGroup(channels, num_blocks, cond_dim=None)

    def forward(self, x):
        return self.body(x)


class MoEHead(nn.Module):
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
        logits = self.gate(x)
        weights = F.softmax(logits, dim=-1)

        topk_w, topk_idx = torch.topk(weights, self.top_k, dim=-1)
        topk_w = topk_w / topk_w.sum(dim=-1, keepdim=True)
        out = torch.zeros_like(x)

        if self.training:
            for e_idx, expert in enumerate(self.experts):
                e_out = expert(x)
                w = weights[:, e_idx].view(B, 1, 1, 1)
                out = out + w * e_out
        else:
            for b in range(B):
                acc = None
                for k in range(self.top_k):
                    e_idx = topk_idx[b, k].item()
                    w = topk_w[b, k]
                    e_out = self.experts[e_idx](x[b : b + 1])
                    acc = e_out * w if acc is None else acc + e_out * w
                out[b : b + 1] = acc

        return out, weights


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


class LogResidualHead(nn.Module):
    def __init__(self, channels, out_channels=1, eps=1e-3):
        super().__init__()
        self.eps = eps
        self.to_residual = nn.Conv2d(channels, out_channels, 3, padding=1)

    def forward(self, feat, lr_input, scale=2):
        anchor = F.interpolate(lr_input, scale_factor=scale, mode="bicubic", align_corners=False)
        anchor = anchor.clamp(min=0.0)
        log_residual = self.to_residual(feat).clamp(-8.0, 8.0)
        out = torch.exp(torch.log(anchor + self.eps) + log_residual) - self.eps
        return out.clamp(0.0, 1.0)


class RestorationNet(nn.Module):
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
        self.shallow = nn.Conv2d(in_channels, base_channels, 3, padding=1)
        self.degrad_estimator = DegradationEstimator(in_channels, embed_dim=cond_dim)
        self.dual_branch = DualBranchCore(base_channels, cond_dim, struct_blocks, detail_blocks)
        self.fusion = FrequencyGateFusion(base_channels)
        self.moe = MoEHead(base_channels, num_experts=num_experts, top_k=top_k)
        self.upsampler = PixelShuffleUpsampler(base_channels, scale=scale)
        self.output_head = LogResidualHead(base_channels, out_channels=in_channels)

    def forward(self, x):
        cond = self.degrad_estimator(x)
        feat = self.shallow(x)
        struct_out, detail_out = self.dual_branch(feat, cond)
        fused, _ = self.fusion(struct_out, detail_out)
        moe_out, _ = self.moe(fused)
        feat_final = fused + moe_out
        up_feat = self.upsampler(feat_final)
        out = self.output_head(up_feat, x, scale=self.scale)
        return out


# ===========================================================================
# Inference Pipeline
# ===========================================================================

def find_checkpoint():
    """Locates model weights in standard submission locations."""
    candidates = [
        os.path.join("models", "best.pt"),
        os.path.join("checkpoints", "best.pt"),
        "best.pt",
    ]
    for candidate in candidates:
        if os.path.exists(candidate):
            return candidate

    script_dir = os.path.dirname(os.path.abspath(__file__))
    for candidate in candidates:
        full_path = os.path.join(script_dir, candidate)
        if os.path.exists(full_path):
            return full_path

    return None


def load_npy_to_tensor(file_path):
    """Loads a .npy file and returns a (1, H, W) float32 PyTorch tensor."""
    arr = np.load(file_path).astype(np.float32)

    if arr.ndim == 3:
        if arr.shape[0] == 1:
            arr = arr.squeeze(0)
        elif arr.shape[2] == 1:
            arr = arr.squeeze(2)
        else:
            arr = arr[..., 0]

    tensor = torch.from_numpy(arr).unsqueeze(0)  # (1, H, W)
    return tensor


def tensor_to_npy(tensor):
    """Converts a tensor to clean (H, W) float32 numpy array in [0, 1]."""
    if tensor.dim() == 3:
        tensor = tensor.squeeze(0)
    arr = tensor.clamp(0.0, 1.0).cpu().numpy().astype(np.float32)
    arr = np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=0.0)
    arr = np.clip(arr, 0.0, 1.0)
    return arr


def build_model(checkpoint_path, device, base_channels=48, scale=2):
    """Instantiates RestorationNet and loads trained weights."""
    model = RestorationNet(in_channels=1, base_channels=base_channels, scale=scale)
    if checkpoint_path and os.path.exists(checkpoint_path):
        ckpt = torch.load(checkpoint_path, map_location=device)
        state_dict = ckpt["model_state"] if "model_state" in ckpt else ckpt
        model.load_state_dict(state_dict)
        print(f"[SemiCON] Loaded checkpoint successfully from: {checkpoint_path}")
    else:
        print(f"[WARNING] Checkpoint not found at '{checkpoint_path}'. Using initialized weights.")

    model.to(device)
    model.eval()
    return model


def main():
    parser = argparse.ArgumentParser(description="KLA SemiCON Image Restoration Inference Engine")
    parser.add_argument("input_dir", type=str, help="Path to input directory containing .npy files")
    parser.add_argument("output_dir", type=str, help="Path to output directory to save restored .npy files")
    parser.add_argument("--checkpoint", type=str, default=None, help="Path to model weights file (.pt)")
    parser.add_argument("--batch_size", type=int, default=8, help="Inference batch size")
    parser.add_argument("--scale", type=int, default=2, help="Super-resolution scale factor")

    args = parser.parse_args()

    input_dir = args.input_dir
    output_dir = args.output_dir

    t0 = time.time()
    os.makedirs(output_dir, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[SemiCON] Running inference on device: {device}")

    ckpt_path = args.checkpoint if args.checkpoint else find_checkpoint()
    model = build_model(ckpt_path, device, scale=args.scale)

    input_files = sorted(glob.glob(os.path.join(input_dir, "*.npy")))
    if not input_files:
        print(f"[ERROR] No .npy files found in input directory: {input_dir}")
        sys.exit(1)

    print(f"[SemiCON] Found {len(input_files)} .npy input file(s). Starting restoration...")

    processed_count = 0
    with torch.no_grad():
        for i in range(0, len(input_files), args.batch_size):
            batch_paths = input_files[i : i + args.batch_size]
            tensors = [load_npy_to_tensor(p) for p in batch_paths]
            shapes = {t.shape for t in tensors}

            if len(shapes) == 1:
                batch_tensor = torch.stack(tensors, dim=0).to(device)
                outputs = model(batch_tensor)
                for j, p in enumerate(batch_paths):
                    out_arr = tensor_to_npy(outputs[j])
                    out_file = os.path.join(output_dir, os.path.basename(p))
                    np.save(out_file, out_arr)
                    processed_count += 1
            else:
                for t, p in zip(tensors, batch_paths):
                    single_tensor = t.unsqueeze(0).to(device)
                    out_single = model(single_tensor)[0]
                    out_arr = tensor_to_npy(out_single)
                    out_file = os.path.join(output_dir, os.path.basename(p))
                    np.save(out_file, out_arr)
                    processed_count += 1

    elapsed = time.time() - t0
    print(f"[SemiCON] Restoration complete! Processed {processed_count} files in {elapsed:.2f}s "
          f"({elapsed / max(processed_count, 1) * 1000:.2f} ms/image).")


if __name__ == "__main__":
    main()
