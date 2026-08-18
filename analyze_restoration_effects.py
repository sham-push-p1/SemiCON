#!/usr/bin/env python3
"""
Detailed Restoration Effect Analysis Script.
Computes quantitative breakdown of Denoising, Edge Sharpening, Dynamic Range Correction,
and High-Frequency Detail Recovery comparing NoisyLR vs Restored Output vs GT.
"""

import numpy as np
import cv2
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from model import RestorationNet
from analyze_predictions import compute_ssim, compute_psnr


def compute_gradient_magnitude(img):
    """Computes Sobel gradient magnitude (measure of edge sharpness)."""
    sobelx = cv2.Sobel(img, cv2.CV_64F, 1, 0, ksize=3)
    sobely = cv2.Sobel(img, cv2.CV_64F, 0, 1, ksize=3)
    return np.sqrt(sobelx**2 + sobely**2)


def compute_fft_high_freq_energy(img, cutoff_ratio=0.25):
    """Computes energy ratio in high spatial frequencies via 2D FFT."""
    f = np.fft.fft2(img)
    fshift = np.fft.fftshift(f)
    magnitude = np.abs(fshift)
    
    h, w = img.shape
    cy, cx = h // 2, w // 2
    rh, rw = int(h * cutoff_ratio), int(w * cutoff_ratio)
    
    mask = np.ones((h, w), dtype=bool)
    mask[cy - rh : cy + rh, cx - rw : cx + rw] = False
    
    high_freq_energy = np.sum(magnitude[mask]**2)
    total_energy = np.sum(magnitude**2)
    return high_freq_energy / (total_energy + 1e-8)


def analyze_sample(gt_path, degraded_path, checkpoint_path):
    gt = np.load(gt_path).astype(np.float32)
    degraded = np.load(degraded_path).astype(np.float32)
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = RestorationNet(in_channels=1, base_channels=48, scale=2)
    ckpt = torch.load(checkpoint_path, map_location=device)
    state = ckpt["model_state"] if "model_state" in ckpt else ckpt
    model.load_state_dict(state)
    model.to(device).eval()
    
    deg_t = torch.from_numpy(degraded).unsqueeze(0).unsqueeze(0).to(device)
    gt_t = torch.from_numpy(gt).unsqueeze(0).unsqueeze(0).to(device)
    
    with torch.no_grad():
        pred_t = model(deg_t).clamp(0.0, 1.0)
        pred = pred_t.squeeze().cpu().numpy()
        
        # Bicubic baseline upsampling of degraded for direct 256x256 comparison
        bicubic_deg = cv2.resize(degraded, (256, 256), interpolation=cv2.INTER_CUBIC)
        bicubic_deg_t = torch.from_numpy(np.clip(bicubic_deg, 0, 1)).unsqueeze(0).unsqueeze(0).to(device)
        
        ssim_before = compute_ssim(bicubic_deg_t, gt_t)
        psnr_before = compute_psnr(bicubic_deg_t, gt_t)
        
        ssim_after = compute_ssim(pred_t, gt_t)
        psnr_after = compute_psnr(pred_t, gt_t)
    
    # 1. Denoising & Intensity Dynamic Range Analysis
    outliers_before = np.sum((degraded < 0.0) | (degraded > 1.0))
    outlier_pct_before = (outliers_before / degraded.size) * 100
    
    outliers_after = np.sum((pred < 0.0) | (pred > 1.0))
    outlier_pct_after = (outliers_after / pred.size) * 100
    
    # 2. Edge Sharpness & Gradient Magnitude Analysis
    grad_gt = compute_gradient_magnitude(gt)
    grad_deg = compute_gradient_magnitude(np.clip(bicubic_deg, 0, 1))
    grad_pred = compute_gradient_magnitude(pred)
    
    mean_grad_gt = np.mean(grad_gt)
    mean_grad_deg = np.mean(grad_deg)
    mean_grad_pred = np.mean(grad_pred)
    
    # 3. High-Frequency Fourier Analysis
    hf_gt = compute_fft_high_freq_energy(gt)
    hf_deg = compute_fft_high_freq_energy(np.clip(bicubic_deg, 0, 1))
    hf_pred = compute_fft_high_freq_energy(pred)
    
    # Error maps
    err_before = np.abs(np.clip(bicubic_deg, 0, 1) - gt)
    err_after = np.abs(pred - gt)
    
    report = {
        "ssim_before": ssim_before,
        "ssim_after": ssim_after,
        "ssim_gain": ssim_after - ssim_before,
        "psnr_before": psnr_before,
        "psnr_after": psnr_after,
        "psnr_gain": psnr_after - psnr_before,
        "outlier_pct_before": outlier_pct_before,
        "outlier_pct_after": outlier_pct_after,
        "mean_grad_gt": mean_grad_gt,
        "mean_grad_deg": mean_grad_deg,
        "mean_grad_pred": mean_grad_pred,
        "hf_gt": hf_gt,
        "hf_deg": hf_deg,
        "hf_pred": hf_pred,
        "err_mean_before": np.mean(err_before),
        "err_mean_after": np.mean(err_after),
    }
    
    # Create 6-panel comprehensive analysis figure
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    
    # Row 1: Images
    axes[0, 0].imshow(np.clip(degraded, 0, 1), cmap="gray")
    axes[0, 0].set_title(f"Input NoisyLR (128x128)\nPSNR: {psnr_before:.2f}dB | SSIM: {ssim_before:.4f}", fontsize=10)
    axes[0, 0].axis("off")
    
    axes[0, 1].imshow(pred, cmap="gray", vmin=0, vmax=1)
    axes[0, 1].set_title(f"Restored Model Output (256x256)\nPSNR: {psnr_after:.2f}dB (+{psnr_after-psnr_before:.2f}dB)\nSSIM: {ssim_after:.4f} (+{ssim_after-ssim_before:.4f})", fontsize=10)
    axes[0, 1].axis("off")
    
    axes[0, 2].imshow(gt, cmap="gray", vmin=0, vmax=1)
    axes[0, 2].set_title("Ground Truth (256x256)\nClean Baseline Pattern", fontsize=10)
    axes[0, 2].axis("off")
    
    # Row 2: Analysis Maps & Histograms
    # Error Map Before vs After
    axes[1, 0].imshow(err_after, cmap="inferno", vmin=0, vmax=0.5)
    axes[1, 0].set_title(f"Absolute Error Map (Restored vs GT)\nMean Abs Error: {np.mean(err_after):.4f}", fontsize=10)
    axes[1, 0].axis("off")
    
    # Gradient / Edge map of Restored
    axes[1, 1].imshow(grad_pred, cmap="magma")
    axes[1, 1].set_title(f"Sobel Edge Gradient Map\nMean Gradient: {mean_grad_pred:.3f} (GT: {mean_grad_gt:.3f})", fontsize=10)
    axes[1, 1].axis("off")
    
    # Pixel Intensity Distribution Histograms
    axes[1, 2].hist(degraded.ravel(), bins=50, alpha=0.5, label="NoisyLR Input", color="red", density=True)
    axes[1, 2].hist(pred.ravel(), bins=50, alpha=0.6, label="Restored Output", color="green", density=True)
    axes[1, 2].hist(gt.ravel(), bins=50, alpha=0.4, label="Ground Truth", color="blue", density=True)
    axes[1, 2].set_title("Pixel Intensity Distribution (Histogram)", fontsize=10)
    axes[1, 2].set_xlabel("Pixel Value")
    axes[1, 2].set_ylabel("Density")
    axes[1, 2].legend(fontsize=8)
    axes[1, 2].grid(True, linestyle="--", alpha=0.5)
    
    plt.tight_layout()
    plt.savefig("single_test_results/restoration_effect_analysis.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    
    return report


if __name__ == "__main__":
    rep = analyze_sample(
        "raw_data/train/train/GT/000000.npy",
        "raw_data/train/train/NoisyLR/000000.npy",
        "checkpoints/best.pt",
    )
    
    print("================================================================================")
    print("RESTORATION EFFECT QUANTITATIVE ANALYSIS REPORT")
    print("================================================================================")
    print(f"1. PSNR Improvement         : {rep['psnr_before']:.2f} dB  ==>  {rep['psnr_after']:.2f} dB  (Gain: +{rep['psnr_gain']:.2f} dB)")
    print(f"2. SSIM Quality Improvement  : {rep['ssim_before']:.4f}     ==>  {rep['ssim_after']:.4f}     (Gain: +{rep['ssim_gain']:.4f})")
    print(f"3. Mean Absolute Error (MAE) : {rep['err_mean_before']:.4f}     ==>  {rep['err_mean_after']:.4f}     (Error Reduced by {((rep['err_mean_before']-rep['err_mean_after'])/rep['err_mean_before'])*100:.1f}%)")
    print(f"4. Outliers Exceeding [0,1]  : {rep['outlier_pct_before']:.2f}%     ==>  {rep['outlier_pct_after']:.2f}%     (Dynamic range normalized)")
    print(f"5. Edge Gradient Magnitude   : NoisyLR: {rep['mean_grad_deg']:.3f} | Restored: {rep['mean_grad_pred']:.3f} | GT: {rep['mean_grad_gt']:.3f}")
    print(f"6. High Frequency Energy Ratio: NoisyLR: {rep['hf_deg']:.4f} | Restored: {rep['hf_pred']:.4f} | GT: {rep['hf_gt']:.4f}")
    print("================================================================================")
