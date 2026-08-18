#!/usr/bin/env python3
"""
Test run a single image through the trained RestorationNet model.

Supports both .npy arrays (KLA dataset format) and standard image formats (.png, .jpg, .bmp).
Generates both the restored .npy array and a high-resolution PNG visual comparison plot.

Usage:
    # Test on a test set .npy file:
    python test_single_image.py --input raw_data/Test_NoisyLR/NoisyLR/000000.npy

    # Test on a paired validation file (with GT for metrics calculation):
    python test_single_image.py --input raw_data/train/train/NoisyLR/000000.npy --gt raw_data/train/train/GT/000000.npy

    # Test on a custom PNG/JPG image file:
    python test_single_image.py --input path/to/image.png
"""

import argparse
import os
from pathlib import Path

import numpy as np
import cv2
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from model import RestorationNet
from analyze_predictions import compute_ssim, compute_psnr


def load_input_image(path):
    """Loads .npy array or standard image format as single-channel float32 tensor (1, 1, H, W)."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Input file not found: {path}")

    if p.suffix.lower() == ".npy":
        arr = np.load(path).astype(np.float32)
        if arr.ndim == 3 and arr.shape[0] == 1:
            arr = arr.squeeze(0)
    else:
        # Load standard image as grayscale float32 in [0, 1]
        img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise ValueError(f"Could not read image file: {path}")
        arr = img.astype(np.float32) / 255.0

    tensor = torch.from_numpy(arr).unsqueeze(0).unsqueeze(0)
    return arr, tensor


def main():
    parser = argparse.ArgumentParser(description="Run inference on a single test image.")
    parser.add_argument("--input", type=str, required=True, help="Path to input image (.npy, .png, .jpg)")
    parser.add_argument("--gt", type=str, default=None, help="Optional path to ground truth image for metrics calculation")
    parser.add_argument("--checkpoint", type=str, default="./checkpoints/best.pt", help="Path to model checkpoint")
    parser.add_argument("--out_dir", type=str, default="./single_test_results", help="Directory to save output files")
    parser.add_argument("--scale", type=int, default=2, help="Super-resolution scale factor")
    parser.add_argument("--base_channels", type=int, default=48, help="Model base channels")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    # Load input
    input_arr, input_t = load_input_image(args.input)
    print(f"Input image loaded: shape={input_arr.shape}, range=[{input_arr.min():.3f}, {input_arr.max():.3f}]")

    # Load GT if provided
    gt_arr, gt_t = None, None
    if args.gt:
        gt_arr, gt_t = load_input_image(args.gt)
        print(f"GT image loaded: shape={gt_arr.shape}, range=[{gt_arr.min():.3f}, {gt_arr.max():.3f}]")

    # Load Model
    model = RestorationNet(in_channels=1, base_channels=args.base_channels, scale=args.scale)
    if os.path.exists(args.checkpoint):
        ckpt = torch.load(args.checkpoint, map_location=device)
        state = ckpt["model_state"] if "model_state" in ckpt else ckpt
        model.load_state_dict(state)
        print(f"Loaded model checkpoint: {args.checkpoint}")
    else:
        raise FileNotFoundError(f"Checkpoint not found: {args.checkpoint}")

    model.to(device).eval()

    # Run inference
    with torch.no_grad():
        input_t_dev = input_t.to(device)
        pred_t_dev = model(input_t_dev).clamp(0.0, 1.0)
        pred_arr = pred_t_dev.squeeze().cpu().numpy()

    print(f"Restored output shape: {pred_arr.shape}, range=[{pred_arr.min():.3f}, {pred_arr.max():.3f}]")

    # Compute metrics if GT provided
    ssim_val, psnr_val = None, None
    if gt_t is not None:
        gt_t_dev = gt_t.to(device)
        ssim_val = compute_ssim(pred_t_dev, gt_t_dev)
        psnr_val = compute_psnr(pred_t_dev, gt_t_dev)
        print(f"Metrics vs GT -> SSIM: {ssim_val:.4f} | PSNR: {psnr_val:.2f} dB")

    # Save output .npy file
    input_stem = Path(args.input).stem
    npy_out_path = os.path.join(args.out_dir, f"{input_stem}_restored.npy")
    np.save(npy_out_path, pred_arr)
    print(f"Saved restored array -> {npy_out_path}")

    # Create & Save PNG visual comparison plot
    num_cols = 3 if gt_arr is not None else 2
    fig, axes = plt.subplots(1, num_cols, figsize=(4 * num_cols, 4.5))

    # Column 1: Input (NoisyLR)
    axes[0].imshow(np.clip(input_arr, 0, 1), cmap="gray")
    axes[0].set_title(f"Input NoisyLR\n({input_arr.shape[0]}x{input_arr.shape[1]})\nRange: [{input_arr.min():.2f}, {input_arr.max():.2f}]", fontsize=10)
    axes[0].axis("off")

    # Column 2: Restored Output
    title_str = f"Restored Output (SR x{args.scale})\n({pred_arr.shape[0]}x{pred_arr.shape[1]})"
    if ssim_val is not None:
        title_str += f"\nSSIM={ssim_val:.4f} | PSNR={psnr_val:.2f}dB"
    axes[1].imshow(pred_arr, cmap="gray", vmin=0, vmax=1)
    axes[1].set_title(title_str, fontsize=10)
    axes[1].axis("off")

    # Column 3: Ground Truth (if available)
    if gt_arr is not None:
        axes[2].imshow(gt_arr, cmap="gray", vmin=0, vmax=1)
        axes[2].set_title(f"Ground Truth (GT)\n({gt_arr.shape[0]}x{gt_arr.shape[1]})\nClean Baseline", fontsize=10)
        axes[2].axis("off")

    plt.tight_layout()
    viz_out_path = os.path.join(args.out_dir, f"{input_stem}_visual_comparison.png")
    plt.savefig(viz_out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved visual comparison plot -> {viz_out_path}")
    print("\nTest run finished successfully!")


if __name__ == "__main__":
    main()
