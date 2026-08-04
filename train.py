"""
Training script for the joint SR + denoising RestorationNet.

Expected data layout (adjust `RestorationDataset` if yours differs):

    data_root/
        train/
            gt/        512x512 (or 256x256) clean ground-truth images
            degraded/  256x256 (or 128x128) noisy low-res inputs, matching filenames
        val/
            gt/
            degraded/

Usage:
    python train.py --data_root /path/to/data --epochs 50 --scale 2 \
        --out_dir ./checkpoints
"""

import argparse
import os
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image

from model import RestorationNet
from losses import CombinedRestorationLoss


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

class RestorationDataset(Dataset):
    """Loads paired (degraded_LR, clean_GT) images. Filenames must match across folders."""

    def __init__(self, root, split="train"):
        self.gt_dir = Path(root) / split / "gt"
        self.degraded_dir = Path(root) / split / "degraded"

        exts = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
        self.filenames = sorted(
            f.name for f in self.gt_dir.iterdir() if f.suffix.lower() in exts
        )
        if len(self.filenames) == 0:
            raise RuntimeError(f"No images found in {self.gt_dir}")

        self.to_tensor = transforms.ToTensor()

    def __len__(self):
        return len(self.filenames)

    def __getitem__(self, idx):
        name = self.filenames[idx]
        gt = Image.open(self.gt_dir / name).convert("RGB")
        degraded = Image.open(self.degraded_dir / name).convert("RGB")
        return self.to_tensor(degraded), self.to_tensor(gt)


# ---------------------------------------------------------------------------
# Train / validate loops
# ---------------------------------------------------------------------------

def train_one_epoch(model, loader, loss_fn, optimizer, device, epoch, log_every=50):
    model.train()
    running = {}
    t0 = time.time()

    for step, (degraded, gt) in enumerate(loader):
        degraded, gt = degraded.to(device), gt.to(device)

        optimizer.zero_grad(set_to_none=True)
        pred = model(degraded)
        loss, logs = loss_fn(pred, gt)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer.step()

        for k, v in logs.items():
            running[k] = running.get(k, 0.0) + v

        if step % log_every == 0:
            avg = {k: v / (step + 1) for k, v in running.items()}
            print(f"  epoch {epoch} step {step}/{len(loader)} | " +
                  " ".join(f"{k}={v:.4f}" for k, v in avg.items()))

    elapsed = time.time() - t0
    avg = {k: v / len(loader) for k, v in running.items()}
    print(f"[train] epoch {epoch} done in {elapsed:.1f}s | " +
          " ".join(f"{k}={v:.4f}" for k, v in avg.items()))
    return avg


@torch.no_grad()
def validate(model, loader, loss_fn, device):
    model.eval()
    running = {}
    for degraded, gt in loader:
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
    parser.add_argument("--data_root", type=str, required=True)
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
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device: {device}")

    os.makedirs(args.out_dir, exist_ok=True)

    train_set = RestorationDataset(args.data_root, split="train")
    val_set = RestorationDataset(args.data_root, split="val")
    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True,
                               num_workers=args.num_workers, pin_memory=(device == "cuda"))
    val_loader = DataLoader(val_set, batch_size=args.batch_size, shuffle=False,
                             num_workers=args.num_workers, pin_memory=(device == "cuda"))

    model = RestorationNet(in_channels=3, base_channels=args.base_channels, scale=args.scale).to(device)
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

    for epoch in range(start_epoch, args.epochs):
        # LPIPS warmup: start with Charbonnier+SSIM only, then ramp in LPIPS
        use_lpips_now = args.use_lpips and epoch >= args.lpips_warmup_epochs
        loss_fn = CombinedRestorationLoss(
            w_charb=1.0, w_ssim=0.5, w_lpips=0.1, use_lpips=use_lpips_now, device=device
        )

        train_one_epoch(model, train_loader, loss_fn, optimizer, device, epoch)
        val_logs = validate(model, val_loader, loss_fn, device)
        scheduler.step()

        ckpt = {
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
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
