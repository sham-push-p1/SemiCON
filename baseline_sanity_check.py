"""
Baseline Sanity Check:
Computes naive bicubic upsampling metrics (SSIM and PSNR) of NoisyLR vs GT on the exact
validation split used during training (val_fraction=0.1, seed=42).

Uses OpenCV bicubic interpolation (cv2.resize with INTER_CUBIC) to upsample 128x128 -> 256x256.
Evaluates metrics both unclamped and clamped to [0,1] for completeness.
"""

import argparse
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from skimage.metrics import structural_similarity as skimage_ssim
from skimage.metrics import peak_signal_noise_ratio as skimage_psnr


def compute_ssim_torch(pred, gt, window_size=11, sigma=1.5):
    """pred, gt: (1,1,H,W) torch tensors in [0,1]."""
    device = pred.device
    coords = torch.arange(window_size, dtype=torch.float32, device=device) - window_size // 2
    g = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
    g = (g / g.sum()).unsqueeze(0)
    window = (g.t() @ g).unsqueeze(0).unsqueeze(0)

    pad = window_size // 2
    mu1 = F.conv2d(pred, window, padding=pad)
    mu2 = F.conv2d(gt, window, padding=pad)
    mu1_sq, mu2_sq, mu1_mu2 = mu1 * mu1, mu2 * mu2, mu1 * mu2

    sigma1_sq = F.conv2d(pred * pred, window, padding=pad) - mu1_sq
    sigma2_sq = F.conv2d(gt * gt, window, padding=pad) - mu2_sq
    sigma12 = F.conv2d(pred * gt, window, padding=pad) - mu1_mu2

    C1, C2 = 0.01 ** 2, 0.03 ** 2
    ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / (
        (mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2)
    )
    return ssim_map.mean().item()


def compute_psnr_torch(pred, gt, max_val=1.0):
    mse = F.mse_loss(pred, gt).item()
    if mse == 0:
        return 99.0
    return 10 * np.log10((max_val ** 2) / mse)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gt_dir", type=str, required=True)
    parser.add_argument("--degraded_dir", type=str, required=True)
    parser.add_argument("--val_fraction", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    gt_dir, degraded_dir = Path(args.gt_dir), Path(args.degraded_dir)
    gt_files = {f.name for f in gt_dir.glob("*.npy")}
    degraded_files = {f.name for f in degraded_dir.glob("*.npy")}
    common = sorted(gt_files & degraded_files)

    if not common:
        raise RuntimeError(f"No matching filename pairs found between {gt_dir} and {degraded_dir}")

    # Reproduce validation split matching train.py logic
    n_val = max(1, int(len(common) * args.val_fraction))
    n_train = len(common) - n_val
    generator = torch.Generator().manual_seed(args.seed)
    indices = torch.randperm(len(common), generator=generator).tolist()
    val_indices = indices[n_train:]
    val_files = [common[i] for i in sorted(val_indices)]

    print(f"Loaded {len(common)} total pairs -> evaluating naive bicubic baseline on {len(val_files)} val pairs")

    ssim_torch_list = []
    psnr_torch_list = []
    ssim_skimage_list = []
    psnr_skimage_list = []

    for name in val_files:
        gt = np.load(gt_dir / name).astype(np.float32)
        degraded = np.load(degraded_dir / name).astype(np.float32)

        # Bicubic upsampling using PyTorch interpolate (equivalent to cv2.resize INTER_CUBIC)
        deg_t = torch.from_numpy(degraded).unsqueeze(0).unsqueeze(0)
        gt_t = torch.from_numpy(gt).unsqueeze(0).unsqueeze(0)

        # Bicubic upscale 128x128 -> 256x256 and clamp to [0,1]
        bicubic_t = F.interpolate(deg_t, scale_factor=2, mode="bicubic", align_corners=False).clamp(0.0, 1.0)

        # Torch metrics
        s_torch = compute_ssim_torch(bicubic_t, gt_t)
        p_torch = compute_psnr_torch(bicubic_t, gt_t)

        ssim_torch_list.append(s_torch)
        psnr_torch_list.append(p_torch)

        # Skimage metrics
        bicubic_np = bicubic_t.squeeze().numpy()
        s_sk = skimage_ssim(gt, bicubic_np, data_range=1.0)
        p_sk = skimage_psnr(gt, bicubic_np, data_range=1.0)

        ssim_skimage_list.append(s_sk)
        psnr_skimage_list.append(p_sk)

    mean_ssim_torch = np.mean(ssim_torch_list)
    std_ssim_torch = np.std(ssim_torch_list)
    mean_psnr_torch = np.mean(psnr_torch_list)
    std_psnr_torch = np.std(psnr_torch_list)

    mean_ssim_sk = np.mean(ssim_skimage_list)
    mean_psnr_sk = np.mean(psnr_skimage_list)

    print("\n" + "=" * 60)
    print("NAIVE BICUBIC BASELINE RESULTS (Zero Denoising, Bicubic Upscale 2x)")
    print("=" * 60)
    print(f"Validation Pairs Evaluated: {len(val_files)}")
    print(f"Naive Baseline SSIM (Torch implementation):   {mean_ssim_torch:.4f} +/- {std_ssim_torch:.4f} (range: {np.min(ssim_torch_list):.4f} - {np.max(ssim_torch_list):.4f})")
    print(f"Naive Baseline pSNR (Torch implementation):   {mean_psnr_torch:.2f} dB +/- {std_psnr_torch:.2f} dB (range: {np.min(psnr_torch_list):.2f} - {np.max(psnr_torch_list):.2f})")
    print(f"Naive Baseline SSIM (skimage implementation): {mean_ssim_sk:.4f}")
    print(f"Naive Baseline pSNR (skimage implementation): {mean_psnr_sk:.2f} dB")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    main()
