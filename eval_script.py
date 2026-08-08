#!/usr/bin/env python3
"""
Standalone evaluation script for the joint SR + denoising submission.

KLA test data format: single-channel .npy arrays (float32), e.g.
    Test_NoisyLR/NoisyLR/000000.npy   (128x128, values can exceed [0,1])

Usage:
    python eval_script.py --input_dir raw_data/Test_NoisyLR/NoisyLR --output_dir ./test_output \
        --checkpoint ./checkpoints/best.pt [--scale 2] [--fp16] [--batch_size 8]

Requirements:
    - No manual edits needed. All configuration via CLI args.
    - Runs end-to-end: load model -> read .npy -> restore -> write .npy.
    - Timed externally (wall clock covers model load, I/O, and inference),
      so this script minimizes overhead: batched inference, fast I/O,
      optional FP16/TorchScript execution.
"""

import argparse
import os
import time
import glob

import numpy as np
import torch

from model import RestorationNet


def list_npy(input_dir):
    files = glob.glob(os.path.join(input_dir, "*.npy"))
    return sorted(files)


def load_npy_to_tensor(path):
    """(H, W) float32 .npy -> (1, H, W) tensor. Values kept as-is (can exceed [0,1])."""
    arr = np.load(path).astype(np.float32)
    return torch.from_numpy(arr).unsqueeze(0)


def tensor_to_npy(tensor):
    """(1, H, W) or (H, W) float32 tensor -> (H, W) float32 numpy array, clamped to [0,1]
    since the network output is the final restored (clean) image."""
    if tensor.dim() == 3:
        tensor = tensor.squeeze(0)
    return tensor.clamp(0.0, 1.0).cpu().numpy().astype(np.float32)


def build_model(checkpoint_path, device, base_channels=48, scale=2):
    model = RestorationNet(in_channels=1, base_channels=base_channels, scale=scale)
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

    file_paths = list_npy(args.input_dir)
    if len(file_paths) == 0:
        raise RuntimeError(f"No .npy files found in {args.input_dir}")
    print(f"found {len(file_paths)} .npy files")

    t_load_done = time.time()

    processed = 0
    with torch.no_grad():
        for i in range(0, len(file_paths), args.batch_size):
            batch_paths = file_paths[i : i + args.batch_size]

            # NOTE: assumes uniform resolution within a batch (per the problem's
            # fixed scale pairs, 256x256 or 128x128). If input resolutions vary,
            # falls back to batch_size=1 processing for that chunk.
            tensors = [load_npy_to_tensor(p) for p in batch_paths]
            shapes = {t.shape for t in tensors}

            if len(shapes) == 1:
                batch = torch.stack(tensors, dim=0).to(device)
                if use_fp16:
                    batch = batch.half()
                out = model(batch)
                for j, p in enumerate(batch_paths):
                    out_arr = tensor_to_npy(out[j].float())
                    out_name = os.path.join(args.output_dir, os.path.basename(p))
                    np.save(out_name, out_arr)
                    processed += 1
            else:
                # mixed resolutions in this chunk -> process individually
                for t, p in zip(tensors, batch_paths):
                    single = t.unsqueeze(0).to(device)
                    if use_fp16:
                        single = single.half()
                    out = model(single)[0].float()
                    out_arr = tensor_to_npy(out)
                    out_name = os.path.join(args.output_dir, os.path.basename(p))
                    np.save(out_name, out_arr)
                    processed += 1

    t_end = time.time()

    print(f"processed {processed} images")
    print(f"model load time: {t_load_done - t_start:.3f}s")
    print(f"inference + I/O time: {t_end - t_load_done:.3f}s")
    print(f"total wall-clock time: {t_end - t_start:.3f}s")
    print(f"avg time/image: {(t_end - t_load_done) / max(processed, 1) * 1000:.2f}ms")


if __name__ == "__main__":
    main()
