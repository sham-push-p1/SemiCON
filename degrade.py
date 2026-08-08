"""
Synthetic degradation pipeline matching the KLA problem statement's description:

    1. Spatial resolution reduction: downsample 512x512 -> 256x256, or 256x256 -> 128x128
    2. Speckle noise: multiplicative noise (noisy ~= clean * (1 + noise)) that can push
       pixel intensities beyond the ground-truth range
    3. (Optional, per slide 9) mild Gaussian softening of edges/sharpness

All functions operate on float images in [0, 1], HWC or CHW-agnostic (numpy, HWC assumed).
"""

import numpy as np
import cv2


def downsample(img, scale=2, method="bicubic"):
    """img: HWC float32 [0,1]. Returns downsampled HWC float32 [0,1]."""
    h, w = img.shape[:2]
    new_h, new_w = h // scale, w // scale
    interp = {"bicubic": cv2.INTER_CUBIC, "area": cv2.INTER_AREA, "bilinear": cv2.INTER_LINEAR}[method]
    out = cv2.resize(img, (new_w, new_h), interpolation=interp)
    return out


def add_speckle_noise(img, sigma=0.15, allow_exceed_range=True, rng=None):
    """
    Multiplicative speckle noise: noisy = clean * (1 + N(0, sigma^2)).
    By design this can push values above 1.0 (matches the PPT's stated behavior
    that NoisyLR intensity range exceeds ground truth range) unless clipped.
    """
    rng = rng or np.random.default_rng()
    noise = rng.normal(0.0, sigma, size=img.shape).astype(np.float32)
    noisy = img * (1.0 + noise)
    if not allow_exceed_range:
        noisy = np.clip(noisy, 0.0, 1.0)
    return noisy.astype(np.float32)


def add_gaussian_blur(img, sigma=0.6):
    """Mild softening of edges/sharpness, per slide 9 ('Gaussian noise - reduction in
    image sharpness and edge detail'). Interpreted here as blur, since it's described
    as a sharpness/edge-detail reduction rather than additive pixel noise."""
    ksize = max(3, int(2 * round(3 * sigma) + 1))
    return cv2.GaussianBlur(img, (ksize, ksize), sigma)


def degrade(
    gt_img,
    scale=2,
    speckle_sigma=0.15,
    blur_sigma=0.4,
    apply_blur=True,
    rng=None,
):
    """
    Full degradation pipeline: blur (mild) -> downsample -> speckle noise.
    gt_img: HWC float32 [0,1]
    returns: degraded HWC float32, NOT clamped to [0,1] (matches expected behavior
             that degraded intensity range can exceed ground truth range)
    """
    x = gt_img.copy()
    if apply_blur:
        x = add_gaussian_blur(x, sigma=blur_sigma)
    x = downsample(x, scale=scale)
    x = add_speckle_noise(x, sigma=speckle_sigma, allow_exceed_range=True, rng=rng)
    return x


def randomized_degrade(gt_img, scale=2, rng=None):
    """
    Randomizes degradation severity per-sample, for training-time augmentation.
    This is what gives you OOD robustness: the real test set noise level is
    unknown, so training across a spread of severities helps the model
    generalize beyond a single fixed noise profile.
    """
    rng = rng or np.random.default_rng()
    speckle_sigma = rng.uniform(0.05, 0.30)   # vary noise strength
    blur_sigma = rng.uniform(0.0, 0.8)         # vary sharpness loss, sometimes none
    apply_blur = blur_sigma > 0.05
    return degrade(
        gt_img,
        scale=scale,
        speckle_sigma=speckle_sigma,
        blur_sigma=blur_sigma,
        apply_blur=apply_blur,
        rng=rng,
    )


if __name__ == "__main__":
    # quick visual sanity check using a built-in sample image (no download needed)
    from skimage import data

    rng = np.random.default_rng(0)
    gt = data.astronaut().astype(np.float32) / 255.0  # 512x512x3
    degraded = degrade(gt, scale=2, speckle_sigma=0.15, blur_sigma=0.4, rng=rng)

    print(f"gt shape: {gt.shape}, range: [{gt.min():.3f}, {gt.max():.3f}]")
    print(f"degraded shape: {degraded.shape}, range: [{degraded.min():.3f}, {degraded.max():.3f}]")
    print("-> degraded range exceeding [0,1] confirms multiplicative speckle behavior matches the PPT.")
