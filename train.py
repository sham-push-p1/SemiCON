"""
Training script for the joint SR + denoising RestorationNet.

Real KLA data layout (single-channel .npy arrays):

    raw_data/train/train/GT/000000.npy         256x256 float32, range [0,1]
    raw_data/train/train/NoisyLR/000000.npy     128x128 float32, range can exceed [0,1]

KLA only ships one "train" set (no separate val folder), so this script
internally holds out a fraction of it for validation (--val_fraction).

Usage:
    python train.py --gt_dir raw_data/train/train/GT \
                     --degraded_dir raw_data/train/train/NoisyLR \
                     --epochs 50 --scale 2 --out_dir ./checkpoints
"""

import argparse
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

from model import RestorationNet
from losses import CombinedRestorationLoss


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

class RestorationDataset(Dataset):
    """
    Loads paired (degraded_LR, clean_GT) single-channel .npy arrays.

    Real KLA data layout (as extracted from their zips):
        raw_data/train/train/GT/000000.npy        <- (256,256) float32, range [0,1]
        raw_data/train/train/NoisyLR/000000.npy    <- (128,128) float32, range can exceed [0,1]
                                                       due to multiplicative speckle noise

    Pairing is by matching filename (same index) across the GT and NoisyLR folders.
    NOTE: values are loaded AS-IS (no clipping) -- the log-residual head in model.py
    is specifically designed to handle NoisyLR values that exceed [0,1].
    """

    def __init__(self, gt_dir, degraded_dir, cache_ram=True):
        self.gt_dir = Path(gt_dir)
        self.degraded_dir = Path(degraded_dir)

        gt_files = {f.name for f in self.gt_dir.glob("*.npy")}
        degraded_files = {f.name for f in self.degraded_dir.glob("*.npy")}
        common = sorted(gt_files & degraded_files)

        missing_gt = degraded_files - gt_files
        missing_deg = gt_files - degraded_files
        if missing_gt:
            print(f"WARNING: {len(missing_gt)} NoisyLR files have no matching GT, skipped")
        if missing_deg:
            print(f"WARNING: {len(missing_deg)} GT files have no matching NoisyLR, skipped")

        if len(common) == 0:
            raise RuntimeError(
                f"No matching filename pairs found between {self.gt_dir} and {self.degraded_dir}"
            )

        self.filenames = common
        self.cache_ram = cache_ram
        if self.cache_ram:
            print(f"Pre-loading {len(common)} image pairs into RAM for maximum training speed...")
            self.cached_samples = []
            for name in common:
                gt = np.load(self.gt_dir / name).astype(np.float32)
                degraded = np.load(self.degraded_dir / name).astype(np.float32)
                gt_t = torch.from_numpy(gt).unsqueeze(0)
                degraded_t = torch.from_numpy(degraded).unsqueeze(0)
                self.cached_samples.append((degraded_t, gt_t))
            print("Pre-loading complete.")

    def __len__(self):
        return len(self.filenames)

    def __getitem__(self, idx):
        if self.cache_ram:
            return self.cached_samples[idx]
        name = self.filenames[idx]
        gt = np.load(self.gt_dir / name).astype(np.float32)
        degraded = np.load(self.degraded_dir / name).astype(np.float32)

        # (H, W) -> (1, H, W) single-channel tensors, values kept as-is (no clipping)
        gt_t = torch.from_numpy(gt).unsqueeze(0)
        degraded_t = torch.from_numpy(degraded).unsqueeze(0)
        return degraded_t, gt_t


# ---------------------------------------------------------------------------
# Train / validate loops
# ---------------------------------------------------------------------------

def train_one_epoch(model, loader, loss_fn, optimizer, device, epoch, total_epochs):
    model.train()
    running = {}
    t0 = time.time()

    pbar = tqdm(loader, desc=f"Epoch {epoch+1}/{total_epochs}", leave=True)
    for step, (degraded, gt) in enumerate(pbar):
        degraded, gt = degraded.to(device), gt.to(device)

        optimizer.zero_grad(set_to_none=True)
        pred = model(degraded)
        loss, logs = loss_fn(pred, gt)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer.step()

        for k, v in logs.items():
            running[k] = running.get(k, 0.0) + v

        avg = {k: v / (step + 1) for k, v in running.items()}
        pbar.set_postfix({k: f"{v:.4f}" for k, v in avg.items()})

    elapsed = time.time() - t0
    avg = {k: v / len(loader) for k, v in running.items()}
    print(f"[train] Epoch {epoch+1}/{total_epochs} done in {elapsed:.1f}s | " +
          " ".join(f"{k}={v:.4f}" for k, v in avg.items()))
    return avg


@torch.no_grad()
def validate(model, loader, loss_fn, device):
    model.eval()
    running = {}
    pbar = tqdm(loader, desc="Validation", leave=False)
    for degraded, gt in pbar:
        degraded, gt = degraded.to(device), gt.to(device)
        pred = model(degraded)
        _, logs = loss_fn(pred, gt)
        for k, v in logs.items():
            running[k] = running.get(k, 0.0) + v
    avg = {k: v / len(loader) for k, v in running.items()}
    print("[val]   " + " ".join(f"{k}={v:.4f}" for k, v in avg.items()))
    return avg


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gt_dir", type=str, required=True,
                         help="e.g. raw_data/train/train/GT")
    parser.add_argument("--degraded_dir", type=str, required=True,
                         help="e.g. raw_data/train/train/NoisyLR")
    parser.add_argument("--val_fraction", type=float, default=0.1,
                         help="fraction of the train set held out for validation "
                              "(KLA ships no separate val set)")
    parser.add_argument("--out_dir", type=str, default="./checkpoints")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--scale", type=int, default=2)
    parser.add_argument("--base_channels", type=int, default=48)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--use_lpips", action="store_true", default=False)
    parser.add_argument("--lpips_warmup_epochs", type=int, default=3,
                         help="epochs of Charbonnier+SSIM only before enabling LPIPS")
    parser.add_argument("--resume", type=str, default=None)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device: {device}")

    os.makedirs(args.out_dir, exist_ok=True)

    full_set = RestorationDataset(args.gt_dir, args.degraded_dir)
    n_val = max(1, int(len(full_set) * args.val_fraction))
    n_train = len(full_set) - n_val
    generator = torch.Generator().manual_seed(args.seed)
    train_set, val_set = torch.utils.data.random_split(
        full_set, [n_train, n_val], generator=generator
    )
    print(f"dataset: {len(full_set)} total pairs -> {n_train} train / {n_val} val")

    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True,
                               num_workers=args.num_workers, pin_memory=(device == "cuda"))
    val_loader = DataLoader(val_set, batch_size=args.batch_size, shuffle=False,
                             num_workers=args.num_workers, pin_memory=(device == "cuda"))

    # single-channel input/output (confirmed from actual KLA .npy data: (H,W) grayscale arrays)
    model = RestorationNet(in_channels=1, base_channels=args.base_channels, scale=args.scale).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"model params: {n_params/1e6:.2f}M")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    start_epoch = 0
    best_val = float("inf")

    if args.resume and os.path.exists(args.resume):
        ckpt = torch.load(args.resume, map_location=device)
        model.load_state_dict(ckpt["model_state"])
        optimizer.load_state_dict(ckpt["optimizer_state"])
        start_epoch = ckpt["epoch"] + 1
        best_val = ckpt.get("best_val", best_val)
        print(f"resumed from {args.resume} at epoch {start_epoch}")
        if "scheduler_state" in ckpt:
            scheduler.load_state_dict(ckpt["scheduler_state"])
        else:
            for _ in range(start_epoch):
                scheduler.step()

    for epoch in range(start_epoch, args.epochs):
        # LPIPS warmup: start with Charbonnier+SSIM only, then ramp in LPIPS
        use_lpips_now = args.use_lpips and epoch >= args.lpips_warmup_epochs
        loss_fn = CombinedRestorationLoss(
            w_charb=1.0, w_ssim=0.5, w_lpips=0.1, use_lpips=use_lpips_now, device=device
        )

        train_one_epoch(model, train_loader, loss_fn, optimizer, device, epoch, args.epochs)
        val_logs = validate(model, val_loader, loss_fn, device)
        scheduler.step()

        ckpt = {
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "scheduler_state": scheduler.state_dict(),
            "epoch": epoch,
            "best_val": best_val,
            "args": vars(args),
        }
        torch.save(ckpt, os.path.join(args.out_dir, "last.pt"))

        if val_logs["total"] < best_val:
            best_val = val_logs["total"]
            ckpt["best_val"] = best_val
            torch.save(ckpt, os.path.join(args.out_dir, "best.pt"))
            print(f"  new best checkpoint saved (val total={best_val:.4f})")

    print("training complete.")


if __name__ == "__main__":
    main()
