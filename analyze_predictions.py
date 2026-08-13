"""
Analysis script: per-category metric breakdown + failure-case gallery.

Purpose: turn "we have a good average SSIM" into "we know exactly where our
model is strong/weak" -- the kind of evidence that's far more convincing to
judges than an aggregate number, and directly targets the explicitly-scored
generalization/robustness axis.

What it does:
    1. Runs the trained model on a validation set (paired GT + degraded .npy)
    2. Computes SSIM / pSNR / LPIPS per image
    3. Groups results by category (if you can supply one -- see --category_map)
       or just reports overall distribution + worst-K cases if not
    4. Saves a metrics CSV + a PNG gallery of the worst-performing cases with
       GT / degraded / restored side by side, so you can see *what* is failing

Usage:
    python analyze_predictions.py \
        --gt_dir raw_data/train/train/GT \
        --degraded_dir raw_data/train/train/NoisyLR \
        --checkpoint ./checkpoints/best.pt \
        --out_dir ./analysis \
        --num_val 50

    # optional: if filenames encode category (e.g. "texture_000012.npy"),
    # or you have a separate CSV mapping filename -> category:
    python analyze_predictions.py ... --category_csv categories.csv
"""

import argparse
import csv
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from model import RestorationNet

try:
    import lpips as lpips_lib
    _LPIPS_AVAILABLE = True
except ImportError:
    _LPIPS_AVAILABLE = False

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def compute_ssim(pred, gt, window_size=11, sigma=1.5):
    """pred, gt: (1,1,H,W) torch tensors in [0,1]. Returns scalar SSIM (higher better)."""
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


def compute_psnr(pred, gt, max_val=1.0):
    mse = F.mse_loss(pred, gt).item()
    if mse == 0:
        return 99.0
    return 10 * np.log10((max_val ** 2) / mse)


# ---------------------------------------------------------------------------
# Category inference
# ---------------------------------------------------------------------------

def load_category_map(category_csv):
    """CSV with columns: filename,category"""
    mapping = {}
    with open(category_csv, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            mapping[row["filename"]] = row["category"]
    return mapping


def infer_category_from_filename(name):
    """Fallback: if filenames have a recognizable prefix like 'texture_0001.npy'
    or 'dendrite_0001.npy', use the prefix as category. Otherwise 'unknown'."""
    stem = Path(name).stem
    for sep in ("_", "-"):
        if sep in stem:
            prefix = stem.split(sep)[0]
            if not prefix.isdigit():
                return prefix
    return "unknown"


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gt_dir", type=str, required=True)
    parser.add_argument("--degraded_dir", type=str, required=True)
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--out_dir", type=str, default="./analysis")
    parser.add_argument("--base_channels", type=int, default=48)
    parser.add_argument("--scale", type=int, default=2)
    parser.add_argument("--num_val", type=int, default=50,
                         help="max number of pairs to evaluate (use -1 for all)")
    parser.add_argument("--category_csv", type=str, default=None,
                         help="optional CSV with filename,category columns")
    parser.add_argument("--worst_k", type=int, default=6,
                         help="how many worst cases to include in the failure gallery")
    parser.add_argument("--use_lpips", action="store_true", default=False)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    gt_dir, degraded_dir = Path(args.gt_dir), Path(args.degraded_dir)
    gt_files = {f.name for f in gt_dir.glob("*.npy")}
    degraded_files = {f.name for f in degraded_dir.glob("*.npy")}
    common = sorted(gt_files & degraded_files)
    if not common:
        raise RuntimeError("No matching filename pairs between gt_dir and degraded_dir")

    rng = np.random.default_rng(args.seed)
    if args.num_val > 0 and args.num_val < len(common):
        idx = rng.choice(len(common), size=args.num_val, replace=False)
        common = [common[i] for i in sorted(idx)]
    print(f"evaluating {len(common)} pairs")

    category_map = load_category_map(args.category_csv) if args.category_csv else None

    model = RestorationNet(in_channels=1, base_channels=args.base_channels, scale=args.scale)
    ckpt = torch.load(args.checkpoint, map_location=device)
    state = ckpt["model_state"] if "model_state" in ckpt else ckpt
    model.load_state_dict(state)
    model.to(device).eval()

    lpips_fn = None
    if args.use_lpips and _LPIPS_AVAILABLE:
        lpips_fn = lpips_lib.LPIPS(net="alex").to(device)
    elif args.use_lpips:
        print("WARNING: lpips not installed, skipping LPIPS (pip install lpips --break-system-packages)")

    results = []  # list of dicts: filename, category, ssim, psnr, lpips

    with torch.no_grad():
        for name in common:
            gt = np.load(gt_dir / name).astype(np.float32)
            degraded = np.load(degraded_dir / name).astype(np.float32)

            gt_t = torch.from_numpy(gt).unsqueeze(0).unsqueeze(0).to(device)
            degraded_t = torch.from_numpy(degraded).unsqueeze(0).unsqueeze(0).to(device)

            pred_t = model(degraded_t).clamp(0, 1)

            ssim_val = compute_ssim(pred_t, gt_t)
            psnr_val = compute_psnr(pred_t, gt_t)
            lpips_val = None
            if lpips_fn is not None:
                pred_rgb = pred_t.repeat(1, 3, 1, 1) * 2 - 1
                gt_rgb = gt_t.repeat(1, 3, 1, 1) * 2 - 1
                lpips_val = lpips_fn(pred_rgb, gt_rgb).item()

            if category_map is not None:
                category = category_map.get(name, "unknown")
            else:
                category = infer_category_from_filename(name)

            results.append({
                "filename": name,
                "category": category,
                "ssim": ssim_val,
                "psnr": psnr_val,
                "lpips": lpips_val,
                "pred": pred_t.squeeze().cpu().numpy(),
                "gt": gt,
                "degraded": degraded,
            })

    # --- write metrics CSV ---
    csv_path = os.path.join(args.out_dir, "metrics_per_image.csv")
    with open(csv_path, "w", newline="") as f:
        fieldnames = ["filename", "category", "ssim", "psnr", "lpips"]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in results:
            writer.writerow({k: r[k] for k in fieldnames})
    print(f"wrote per-image metrics -> {csv_path}")

    # --- per-category breakdown ---
    categories = sorted(set(r["category"] for r in results))
    print("\n=== Per-category breakdown ===")
    breakdown_path = os.path.join(args.out_dir, "category_breakdown.csv")
    with open(breakdown_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["category", "n", "mean_ssim", "mean_psnr", "mean_lpips"])
        for cat in categories:
            subset = [r for r in results if r["category"] == cat]
            mean_ssim = np.mean([r["ssim"] for r in subset])
            mean_psnr = np.mean([r["psnr"] for r in subset])
            lpips_vals = [r["lpips"] for r in subset if r["lpips"] is not None]
            mean_lpips = np.mean(lpips_vals) if lpips_vals else float("nan")
            print(f"  {cat:20s} n={len(subset):4d}  SSIM={mean_ssim:.4f}  "
                  f"pSNR={mean_psnr:.2f}  LPIPS={mean_lpips:.4f}")
            writer.writerow([cat, len(subset), mean_ssim, mean_psnr, mean_lpips])
    print(f"wrote category breakdown -> {breakdown_path}")

    overall_ssim = np.mean([r["ssim"] for r in results])
    overall_psnr = np.mean([r["psnr"] for r in results])
    print(f"\nOVERALL  SSIM={overall_ssim:.4f}  pSNR={overall_psnr:.2f}")

    # --- failure gallery: worst-K by SSIM ---
    worst = sorted(results, key=lambda r: r["ssim"])[: args.worst_k]
    fig, axes = plt.subplots(len(worst), 3, figsize=(9, 3 * len(worst)))
    if len(worst) == 1:
        axes = axes[None, :]
    for row, r in enumerate(worst):
        axes[row, 0].imshow(r["gt"], cmap="gray", vmin=0, vmax=1)
        axes[row, 0].set_title(f"GT ({r['filename']})", fontsize=8)
        axes[row, 1].imshow(np.clip(r["degraded"], 0, 1), cmap="gray")
        axes[row, 1].set_title("NoisyLR", fontsize=8)
        axes[row, 2].imshow(r["pred"], cmap="gray", vmin=0, vmax=1)
        axes[row, 2].set_title(f"Restored (SSIM={r['ssim']:.3f})", fontsize=8)
        for col in range(3):
            axes[row, col].axis("off")
    plt.tight_layout()
    gallery_path = os.path.join(args.out_dir, "failure_gallery.png")
    plt.savefig(gallery_path, dpi=120)
    plt.close(fig)
    print(f"wrote failure gallery ({len(worst)} worst cases) -> {gallery_path}")


if __name__ == "__main__":
    main()
