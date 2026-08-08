"""
Generate a synthetic paired (degraded, ground-truth) dataset matching
train.py's expected folder structure:

    out_dir/
        train/
            gt/
            degraded/
        val/
            gt/
            degraded/

Two modes:
  1. --source_dir /path/to/clean/images   -> tiles/uses your own clean images as GT
  2. (no --source_dir)                     -> falls back to built-in scikit-image
                                               sample images + procedural textures,
                                               so this runs with ZERO external
                                               downloads while you wait on the
                                               real KLA dataset.

Usage:
    # fully self-contained placeholder dataset (no downloads, runs immediately):
    python generate_synthetic_dataset.py --out_dir ./data --num_samples 200

    # once you have real clean images (e.g. DIV2K) locally:
    python generate_synthetic_dataset.py --out_dir ./data --source_dir /path/to/DIV2K \
        --num_samples 800
"""

import argparse
import glob
import os
from pathlib import Path

import cv2
import numpy as np

from degrade import randomized_degrade, degrade


IMG_EXTENSIONS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")


# ---------------------------------------------------------------------------
# GT source #1: user-provided clean images
# ---------------------------------------------------------------------------

def load_and_crop(path, crop_size, rng):
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        return None
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    h, w = img.shape[:2]
    if h < crop_size or w < crop_size:
        img = cv2.resize(img, (max(crop_size, w), max(crop_size, h)))
        h, w = img.shape[:2]
    top = rng.integers(0, h - crop_size + 1)
    left = rng.integers(0, w - crop_size + 1)
    return img[top : top + crop_size, left : left + crop_size]


def gt_generator_from_source(source_dir, crop_size, rng):
    files = []
    for ext in IMG_EXTENSIONS:
        files.extend(glob.glob(os.path.join(source_dir, "**", f"*{ext}"), recursive=True))
    if not files:
        raise RuntimeError(f"No images found under {source_dir}")
    while True:
        path = files[rng.integers(0, len(files))]
        crop = load_and_crop(path, crop_size, rng)
        if crop is not None:
            yield crop


# ---------------------------------------------------------------------------
# GT source #2: built-in, zero-download fallback
#   - scikit-image sample images (natural + texture-like: brick/grass/gravel)
#   - procedural synthetic textures (Perlin-ish noise, dendrite-like branching
#     patterns) to add variety and roughly mimic the "texture" / "dendrite"
#     categories shown in the KLA slides
# ---------------------------------------------------------------------------

def _skimage_gt_pool():
    from skimage import data
    names = ["astronaut", "camera", "coffee", "brick", "grass", "gravel", "chelsea",
             "cell", "clock", "coins", "horse", "moon", "page", "rocket", "text"]
    imgs = []
    for n in names:
        try:
            img = getattr(data, n)()
            if img.ndim == 2:
                img = np.stack([img] * 3, axis=-1)
            imgs.append(img.astype(np.float32) / 255.0)
        except Exception:
            continue
    return imgs


def _procedural_texture(size, rng):
    """Simple layered-noise procedural texture, loosely mimicking granular /
    dendrite-like structure so the placeholder set isn't purely natural photos."""
    img = np.zeros((size, size), dtype=np.float32)
    for octave in range(1, 6):
        freq = 2 ** octave
        small = rng.random((freq, freq)).astype(np.float32)
        layer = cv2.resize(small, (size, size), interpolation=cv2.INTER_CUBIC)
        img += layer / octave
    img -= img.min()
    img /= (img.max() + 1e-8)

    # add branching "dendrite-like" streaks via thresholded gradient structure
    gx = cv2.Sobel(img, cv2.CV_32F, 1, 0, ksize=5)
    gy = cv2.Sobel(img, cv2.CV_32F, 0, 1, ksize=5)
    edges = np.sqrt(gx ** 2 + gy ** 2)
    edges -= edges.min()
    edges /= (edges.max() + 1e-8)

    combined = 0.6 * img + 0.4 * edges
    combined = np.stack([combined] * 3, axis=-1)
    return np.clip(combined, 0, 1)


def gt_generator_builtin(crop_size, rng):
    pool = _skimage_gt_pool()
    while True:
        if rng.random() < 0.5 and pool:
            src = pool[rng.integers(0, len(pool))]
            h, w = src.shape[:2]
            if h < crop_size or w < crop_size:
                src = cv2.resize(src, (max(crop_size, w), max(crop_size, h)))
                h, w = src.shape[:2]
            top = rng.integers(0, h - crop_size + 1)
            left = rng.integers(0, w - crop_size + 1)
            yield src[top : top + crop_size, left : left + crop_size]
        else:
            yield _procedural_texture(crop_size, rng)


# ---------------------------------------------------------------------------
# Main generation loop
# ---------------------------------------------------------------------------

def to_uint8(img):
    """Handles both in-range GT (clip to [0,1]) and out-of-range degraded images
    (rescale/clip for saving as a standard 8-bit PNG; the float degradation
    values themselves are what matter for training realism, this is just for
    on-disk storage as viewable images)."""
    out = np.clip(img, 0.0, 1.0)
    return (out * 255.0).round().astype(np.uint8)


def generate_split(gt_gen, out_dir, split, num_samples, gt_size, scale, rng, randomize_severity=True):
    gt_dir = Path(out_dir) / split / "gt"
    degraded_dir = Path(out_dir) / split / "degraded"
    gt_dir.mkdir(parents=True, exist_ok=True)
    degraded_dir.mkdir(parents=True, exist_ok=True)

    for i in range(num_samples):
        gt = next(gt_gen)
        if randomize_severity:
            degraded = randomized_degrade(gt, scale=scale, rng=rng)
        else:
            degraded = degrade(gt, scale=scale, speckle_sigma=0.15, blur_sigma=0.4, rng=rng)

        name = f"synth_{i:05d}.png"
        cv2.imwrite(str(gt_dir / name), cv2.cvtColor(to_uint8(gt), cv2.COLOR_RGB2BGR))
        cv2.imwrite(str(degraded_dir / name), cv2.cvtColor(to_uint8(degraded), cv2.COLOR_RGB2BGR))

    print(f"[{split}] wrote {num_samples} pairs -> {gt_dir} / {degraded_dir}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out_dir", type=str, default="./data")
    parser.add_argument("--source_dir", type=str, default=None,
                         help="Optional: folder of clean images to use as GT (e.g. local DIV2K). "
                              "If omitted, uses built-in scikit-image samples + procedural textures.")
    parser.add_argument("--num_samples", type=int, default=200)
    parser.add_argument("--val_fraction", type=float, default=0.1)
    parser.add_argument("--gt_size", type=int, default=256,
                         help="GT crop size (use 256 for the 256->128 pair, 512 for 512->256).")
    parser.add_argument("--scale", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)

    if args.source_dir:
        gt_gen = gt_generator_from_source(args.source_dir, args.gt_size, rng)
        print(f"using source images from: {args.source_dir}")
    else:
        gt_gen = gt_generator_builtin(args.gt_size, rng)
        print("no --source_dir given -> using built-in scikit-image samples + "
              "procedural textures (zero external downloads).")

    n_val = max(1, int(args.num_samples * args.val_fraction))
    n_train = args.num_samples - n_val

    generate_split(gt_gen, args.out_dir, "train", n_train, args.gt_size, args.scale, rng)
    generate_split(gt_gen, args.out_dir, "val", n_val, args.gt_size, args.scale, rng)

    print("\ndone. Folder structure created at:", args.out_dir)
    print("You can now run:")
    print(f"  python train.py --data_root {args.out_dir} --scale {args.scale}")


if __name__ == "__main__":
    main()
