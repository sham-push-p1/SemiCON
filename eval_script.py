#!/usr/bin/env python3
"""
Standalone evaluation script for the joint SR + denoising submission.

Usage:
    python eval_script.py --input_dir /path/to/test_images --output_dir /path/to/save_outputs \
        --checkpoint ./checkpoints/best.pt [--scale 2] [--fp16] [--batch_size 8]

Requirements:
    - No manual edits needed. All configuration via CLI args.
    - Runs end-to-end: load model -> read images -> restore -> write images.
    - Timed externally (wall clock covers model load, I/O, and inference),
      so this script minimizes overhead: batched inference, fast image I/O,
      optional FP16/TorchScript execution.
"""

import argparse
import os
import time
import glob

import numpy as np
import torch
import cv2

from model import RestorationNet


IMG_EXTENSIONS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")


def list_images(input_dir):
    files = []
    for ext in IMG_EXTENSIONS:
        files.extend(glob.glob(os.path.join(input_dir, f"*{ext}")))
        files.extend(glob.glob(os.path.join(input_dir, f"*{ext.upper()}")))
    return sorted(set(files))


def load_image_bgr_to_tensor(path):
    """Fast image read via OpenCV, BGR->RGB, HWC uint8 -> CHW float32 [0,1] tensor."""
    img = cv2.imread(path, cv2.IMREAD_COLOR)  # BGR, uint8
    if img is None:
        raise RuntimeError(f"Failed to read image: {path}")
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    tensor = torch.from_numpy(img).permute(2, 0, 1).float() / 255.0
    return tensor


def tensor_to_bgr_uint8(tensor):
    """CHW float32 [0,1] tensor -> HWC uint8 BGR numpy array for cv2.imwrite."""
    arr = tensor.clamp(0, 1).mul(255).round().byte().permute(1, 2, 0).cpu().numpy()
    arr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
    return arr


def build_model(checkpoint_path, device, base_channels=48, scale=2):
    model = RestorationNet(in_channels=3, base_channels=base_channels, scale=scale)
    if checkpoint_path is not None and os.path.exists(checkpoint_path):
        ckpt = torch.load(checkpoint_path, map_location=device)
        state = ckpt["model_state"] if "model_state" in ckpt else ckpt
        model.load_state_dict(state)
        print(f"loaded checkpoint: {checkpoint_path}")
    else:
        print("WARNING: no checkpoint found, running with randomly initialized weights.")
    model.to(device)
    model.eval()
    return model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_dir", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--checkpoint", type=str, default="./checkpoints/best.pt")
    parser.add_argument("--scale", type=int, default=2)
    parser.add_argument("--base_channels", type=int, default=48)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--fp16", action="store_true", default=False)
    args = parser.parse_args()

    t_start = time.time()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(args.output_dir, exist_ok=True)

    model = build_model(args.checkpoint, device, base_channels=args.base_channels, scale=args.scale)
    use_fp16 = args.fp16 and device == "cuda"
    if use_fp16:
        model.half()

    image_paths = list_images(args.input_dir)
    if len(image_paths) == 0:
        raise RuntimeError(f"No images found in {args.input_dir}")
    print(f"found {len(image_paths)} images")

    t_load_done = time.time()

    processed = 0
    with torch.no_grad():
        for i in range(0, len(image_paths), args.batch_size):
            batch_paths = image_paths[i : i + args.batch_size]

            # NOTE: assumes uniform resolution within a batch (per the problem's
            # fixed scale pairs, 256x256 or 128x128). If input resolutions vary,
            # fall back to batch_size=1 processing.
            tensors = [load_image_bgr_to_tensor(p) for p in batch_paths]
            shapes = {t.shape for t in tensors}

            if len(shapes) == 1:
                batch = torch.stack(tensors, dim=0).to(device)
                if use_fp16:
                    batch = batch.half()
                out = model(batch)
                for j, p in enumerate(batch_paths):
                    out_img = tensor_to_bgr_uint8(out[j].float())
                    out_name = os.path.join(args.output_dir, os.path.basename(p))
                    cv2.imwrite(out_name, out_img)
                    processed += 1
            else:
                # mixed resolutions in this chunk -> process individually
                for t, p in zip(tensors, batch_paths):
                    single = t.unsqueeze(0).to(device)
                    if use_fp16:
                        single = single.half()
                    out = model(single)[0].float()
                    out_img = tensor_to_bgr_uint8(out)
                    out_name = os.path.join(args.output_dir, os.path.basename(p))
                    cv2.imwrite(out_name, out_img)
                    processed += 1

    t_end = time.time()

    print(f"processed {processed} images")
    print(f"model load time: {t_load_done - t_start:.3f}s")
    print(f"inference + I/O time: {t_end - t_load_done:.3f}s")
    print(f"total wall-clock time: {t_end - t_start:.3f}s")
    print(f"avg time/image: {(t_end - t_load_done) / max(processed, 1) * 1000:.2f}ms")


if __name__ == "__main__":
    main()
