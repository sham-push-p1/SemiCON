"""
Metric Cross-Check Script:
Selects 3 random validation images, runs model prediction, and compares metrics computed
by analyze_predictions.py (PyTorch conv2d SSIM) vs skimage.metrics (structural_similarity & peak_signal_noise_ratio)
side-by-side.
"""

import argparse
from pathlib import Path
import numpy as np
import torch
from skimage.metrics import structural_similarity as skimage_ssim
from skimage.metrics import peak_signal_noise_ratio as skimage_psnr

from model import RestorationNet
from analyze_predictions import compute_ssim as torch_ssim, compute_psnr as torch_psnr


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gt_dir", type=str, required=True)
    parser.add_argument("--degraded_dir", type=str, required=True)
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--val_fraction", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num_samples", type=int, default=3)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    gt_dir, degraded_dir = Path(args.gt_dir), Path(args.degraded_dir)
    gt_files = {f.name for f in gt_dir.glob("*.npy")}
    degraded_files = {f.name for f in degraded_dir.glob("*.npy")}
    common = sorted(gt_files & degraded_files)

    if not common:
        raise RuntimeError("No matching filename pairs found")

    n_val = max(1, int(len(common) * args.val_fraction))
    n_train = len(common) - n_val
    generator = torch.Generator().manual_seed(args.seed)
    indices = torch.randperm(len(common), generator=generator).tolist()
    val_indices = indices[n_train:]
    val_files = [common[i] for i in val_indices]

    # Pick num_samples random val images
    sample_rng = np.random.default_rng(123)
    chosen_files = sample_rng.choice(val_files, size=min(args.num_samples, len(val_files)), replace=False)

    # Load model
    model = RestorationNet(in_channels=1, base_channels=48, scale=2)
    ckpt = torch.load(args.checkpoint, map_location=device)
    state = ckpt["model_state"] if "model_state" in ckpt else ckpt
    model.load_state_dict(state)
    model.to(device).eval()

    print("=" * 80)
    print(f"METRIC CROSS-CHECK COMPARISON: Custom PyTorch vs skimage.metrics ({len(chosen_files)} Samples)")
    print("=" * 80)
    print(f"{'Filename':<15} | {'Metric':<6} | {'Custom PyTorch':<15} | {'skimage.metrics':<15} | {'Diff':<10}")
    print("-" * 80)

    with torch.no_grad():
        for name in chosen_files:
            gt = np.load(gt_dir / name).astype(np.float32)
            degraded = np.load(degraded_dir / name).astype(np.float32)

            gt_t = torch.from_numpy(gt).unsqueeze(0).unsqueeze(0).to(device)
            degraded_t = torch.from_numpy(degraded).unsqueeze(0).unsqueeze(0).to(device)

            pred_t = model(degraded_t).clamp(0.0, 1.0)
            pred_np = pred_t.squeeze().cpu().numpy()

            # Custom PyTorch metrics
            ssim_py = torch_ssim(pred_t, gt_t)
            psnr_py = torch_psnr(pred_t, gt_t)

            # skimage metrics
            ssim_sk = skimage_ssim(gt, pred_np, data_range=1.0)
            psnr_sk = skimage_psnr(gt, pred_np, data_range=1.0)

            diff_ssim = abs(ssim_py - ssim_sk)
            diff_psnr = abs(psnr_py - psnr_sk)

            print(f"{name:<15} | SSIM   | {ssim_py:<15.6f} | {ssim_sk:<15.6f} | {diff_ssim:<10.6f}")
            print(f"{name:<15} | pSNR   | {psnr_py:<15.4f} | {psnr_sk:<15.4f} | {diff_psnr:<10.4f}")
            print("-" * 80)

    print("Cross-check finished.\n")


if __name__ == "__main__":
    main()
