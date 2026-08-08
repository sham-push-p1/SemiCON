"""
Combined loss for joint SR + denoising:
    L = w_charb * Charbonnier(pred, gt)
      + w_ssim  * (1 - SSIM(pred, gt))
      + w_lpips * LPIPS(pred, gt)

LPIPS requires the `lpips` package (pip install lpips --break-system-packages).
If unavailable, the loss gracefully falls back to Charbonnier + SSIM only.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import lpips as lpips_lib
    _LPIPS_AVAILABLE = True
except ImportError:
    _LPIPS_AVAILABLE = False


class CharbonnierLoss(nn.Module):
    """Robust L1 variant: sqrt((pred-gt)^2 + eps^2). Smoother gradient near 0 than L1."""
    def __init__(self, eps=1e-3):
        super().__init__()
        self.eps = eps

    def forward(self, pred, gt):
        diff = pred - gt
        return torch.mean(torch.sqrt(diff * diff + self.eps * self.eps))


def gaussian_window(window_size, sigma, channels, device):
    coords = torch.arange(window_size, dtype=torch.float32, device=device) - window_size // 2
    g = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
    g = (g / g.sum()).unsqueeze(0)
    window_1d = g
    window_2d = window_1d.t() @ window_1d
    window = window_2d.expand(channels, 1, window_size, window_size).contiguous()
    return window


class SSIMLoss(nn.Module):
    """Standard SSIM implemented via Gaussian-windowed local statistics."""
    def __init__(self, window_size=11, sigma=1.5, channels=1):
        super().__init__()
        self.window_size = window_size
        self.sigma = sigma
        self.channels = channels
        self.register_buffer(
            "window", gaussian_window(window_size, sigma, channels, device="cpu"), persistent=False
        )

    def forward(self, pred, gt):
        c = pred.shape[1]
        window = self.window.to(pred.device)
        if c != self.channels:
            window = gaussian_window(self.window_size, self.sigma, c, pred.device)

        pad = self.window_size // 2
        mu1 = F.conv2d(pred, window, padding=pad, groups=c)
        mu2 = F.conv2d(gt, window, padding=pad, groups=c)

        mu1_sq, mu2_sq, mu1_mu2 = mu1 * mu1, mu2 * mu2, mu1 * mu2

        sigma1_sq = F.conv2d(pred * pred, window, padding=pad, groups=c) - mu1_sq
        sigma2_sq = F.conv2d(gt * gt, window, padding=pad, groups=c) - mu2_sq
        sigma12 = F.conv2d(pred * gt, window, padding=pad, groups=c) - mu1_mu2

        C1, C2 = 0.01 ** 2, 0.03 ** 2
        ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / (
            (mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2)
        )
        ssim_val = ssim_map.mean()
        return 1.0 - ssim_val  # loss form


class CombinedRestorationLoss(nn.Module):
    def __init__(self, w_charb=1.0, w_ssim=0.5, w_lpips=0.1, use_lpips=True, device="cpu"):
        super().__init__()
        self.charb = CharbonnierLoss()
        self.ssim = SSIMLoss()
        self.w_charb = w_charb
        self.w_ssim = w_ssim
        self.w_lpips = w_lpips

        self.use_lpips = use_lpips and _LPIPS_AVAILABLE
        if self.use_lpips:
            self.lpips_fn = lpips_lib.LPIPS(net="alex").to(device)
            for p in self.lpips_fn.parameters():
                p.requires_grad = False
        else:
            self.lpips_fn = None

    def forward(self, pred, gt):
        # pred, gt expected in [0, 1]
        loss_charb = self.charb(pred, gt)
        loss_ssim = self.ssim(pred, gt)

        logs = {"charbonnier": loss_charb.item(), "ssim_loss": loss_ssim.item()}
        total = self.w_charb * loss_charb + self.w_ssim * loss_ssim

        if self.use_lpips:
            # lpips expects inputs roughly in [-1, 1]
            pred_n = pred * 2 - 1
            gt_n = gt * 2 - 1
            loss_lpips = self.lpips_fn(pred_n, gt_n).mean()
            total = total + self.w_lpips * loss_lpips
            logs["lpips"] = loss_lpips.item()

        logs["total"] = total.item()
        return total, logs


if __name__ == "__main__":
    torch.manual_seed(0)
    pred = torch.rand(2, 3, 64, 64)
    gt = torch.rand(2, 3, 64, 64)

    loss_fn = CombinedRestorationLoss(use_lpips=False)  # keep test fast/dependency-free
    total, logs = loss_fn(pred, gt)
    print("loss:", total.item(), logs)
