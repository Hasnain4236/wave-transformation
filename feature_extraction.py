"""
feature_extraction.py
=====================
Computes FFT-based wave signatures from image data.

Intuition: In the frequency domain, global image statistics are captured
           in a compact representation. Low freqs capture coarse structure,
           high freqs capture fine textures. Different image classes tend
           to have different energy distributions across these frequencies.

           A "wave signature" for a class is the *average* FFT magnitude
           spectrum across all training images of that class. This template
           represents the "typical" frequency fingerprint of the class.
"""

import numpy as np


# ─── Core FFT Computation ────────────────────────────────────────────────────

def compute_fft_magnitude(image, use_log=True, color=True):
    """
    Compute the 2D FFT magnitude spectrum of an image.

    Args:
        image: np.ndarray of shape (H, W, 3) or (H, W), values in [0, 1]
        use_log: if True, apply log(1 + magnitude) to compress dynamic range
                 — this is critically important because FFT magnitudes span
                   many orders of magnitude (a few huge low-freq coefficients
                   would otherwise swamp everything else)
        color: if True, compute FFT per RGB channel and concatenate;
               if False, convert to grayscale and compute single FFT

    Returns:
        fft_feat: 1D numpy array representing the frequency signature
                  (flattened magnitude spectrum, shift-centered)
    """
    if color and image.ndim == 3:
        # Per-channel FFT: captures color-frequency patterns
        # e.g., a red sunset has different R vs B FFT than a blue ocean
        channels = []
        for c in range(image.shape[2]):
            ch = image[:, :, c].astype(np.float32)
            fft = np.fft.fft2(ch)
            fft_shifted = np.fft.fftshift(fft)   # center DC component
            magnitude = np.abs(fft_shifted)
            if use_log:
                magnitude = np.log1p(magnitude)
            channels.append(magnitude)
        # Stack into (H, W, 3) then flatten
        fft_feat = np.stack(channels, axis=-1).ravel()
    else:
        # Grayscale: lose color info but captures pure spatial frequency structure
        if image.ndim == 3:
            gray = 0.2989 * image[:, :, 0] + 0.5870 * image[:, :, 1] + 0.1140 * image[:, :, 2]
        else:
            gray = image.astype(np.float32)
        fft = np.fft.fft2(gray)
        fft_shifted = np.fft.fftshift(fft)
        magnitude = np.abs(fft_shifted)
        if use_log:
            magnitude = np.log1p(magnitude)
        fft_feat = magnitude.ravel()

    # L2-normalize so cosine similarity = dot product
    norm = np.linalg.norm(fft_feat)
    if norm > 0:
        fft_feat = fft_feat / norm
    return fft_feat


def compute_fft_with_phase(image):
    """
    Compute combined magnitude + phase FFT feature.

    Intuition: Phase encodes WHERE structures are in space (spatial layout).
               Magnitude encodes HOW MUCH of each frequency is present.
               Together they capture a more complete frequency fingerprint.

    Returns:
        fft_feat: concatenation of [log_magnitude, cos_phase, sin_phase]
                  (sin/cos encoding avoids phase-wrapping discontinuities)
    """
    if image.ndim == 3:
        gray = 0.2989 * image[:, :, 0] + 0.5870 * image[:, :, 1] + 0.1140 * image[:, :, 2]
    else:
        gray = image.astype(np.float32)

    fft = np.fft.fft2(gray)
    fft_shifted = np.fft.fftshift(fft)

    magnitude = np.log1p(np.abs(fft_shifted))
    phase = np.angle(fft_shifted)
    cos_phase = np.cos(phase)
    sin_phase = np.sin(phase)

    feat = np.concatenate([magnitude.ravel(), cos_phase.ravel(), sin_phase.ravel()])
    norm = np.linalg.norm(feat)
    if norm > 0:
        feat = feat / norm
    return feat


def compute_pixel_feature(image):
    """
    Baseline: raw flattened pixel values, L2-normalized.
    Used for pixel-KNN comparison.
    """
    feat = image.ravel().astype(np.float32)
    norm = np.linalg.norm(feat)
    if norm > 0:
        feat = feat / norm
    return feat


# ─── Wave Signature Template Building ────────────────────────────────────────

def build_wave_signatures(class_images_dict, use_log=True, color=True, use_phase=False):
    """
    Build the wave signature template for each class.

    This is the heart of the idea: for each class, average the FFT magnitude
    spectra across all training examples. The result is a single representative
    frequency template per class.

    Why averaging? The hypothesis is that class-specific frequency patterns
    are *stable* across instances (an airplane always has certain horizontal
    structures, a frog always has certain fine skin textures), while
    instance-specific variations average out.

    Args:
        class_images_dict: {class_id: np.ndarray of shape (n_k, H, W, 3)}
        use_log: whether to apply log compression
        color: whether to use color FFT (vs grayscale)
        use_phase: whether to include phase information

    Returns:
        templates: dict {class_id: 1D np.ndarray, L2-normalized template}
    """
    templates = {}
    for cls, images in class_images_dict.items():
        feat_accum = None
        for img in images:
            if use_phase:
                feat = compute_fft_with_phase(img)
            else:
                feat = compute_fft_magnitude(img, use_log=use_log, color=color)
            if feat_accum is None:
                feat_accum = feat.copy()
            else:
                feat_accum += feat
        # Average the accumulated features
        avg_feat = feat_accum / len(images)
        # Re-normalize the template
        norm = np.linalg.norm(avg_feat)
        if norm > 0:
            avg_feat = avg_feat / norm
        templates[cls] = avg_feat
    return templates


def build_wave_signatures_augmented(class_images_dict, use_log=True, color=True,
                                     noise_sigmas=(0.05, 0.1, 0.2, 0.3),
                                     brightness_range=(0.8, 1.2),
                                     n_augments=None):
    """
    Fix 1: Noise-Augmented Template Construction.

    Instead of averaging FFTs of clean images only, we also include
    FFTs of augmented versions (noisy + brightness-jittered).
    The template now represents the 'stable' frequency signature that
    survives these corruptions — not just the clean-image signature.

    Intuition: If we ask "what frequency pattern is consistently present
    for class k even when noise is added?", the augmented average answers
    this: it emphasizes freqs that are stable under corruption.

    Args:
        noise_sigmas: tuple of sigma values for Gaussian noise augmentation
        brightness_range: (min, max) multipliers for brightness jitter
        n_augments: if None, use all (1 clean + len(sigmas) + 2 brightness = ~7x)
    """
    rng = np.random.default_rng(42)
    templates = {}
    for cls, images in class_images_dict.items():
        feat_accum = None
        n_total = 0
        for img in images:
            img = img.astype(np.float32)
            # Build list of augmented versions: clean first, then corrupted
            variants = [img]
            # Gaussian noise at each sigma level
            for sigma in noise_sigmas:
                noisy = np.clip(img + rng.standard_normal(img.shape).astype(np.float32) * sigma, 0, 1)
                variants.append(noisy)
            # Brightness jitter (low and high)
            lo, hi = brightness_range
            for brt in [lo, hi]:
                variants.append(np.clip(img * brt, 0, 1))

            for variant in variants:
                feat = compute_fft_magnitude(variant, use_log=use_log, color=color)
                if feat_accum is None:
                    feat_accum = feat.copy()
                else:
                    feat_accum += feat
                n_total += 1

        avg_feat = feat_accum / n_total
        norm = np.linalg.norm(avg_feat)
        if norm > 0:
            avg_feat = avg_feat / norm
        templates[cls] = avg_feat
    return templates


def build_wave_signatures_median(class_images_dict, use_log=True, color=True):
    """
    Fix 3: Median-based template (robust to outliers).

    Instead of averaging FFT magnitudes (which can be pulled toward
    outlier images with unusual frequencies), we take the per-frequency
    MEDIAN across all class examples.

    Median is more robust to outliers than mean — if one image in the
    class has an unusual lighting artifact creating a spike at freq X,
    the median template ignores it, but the mean template would include it.

    Cost: requires storing all per-image FFTs in memory (O(N * D)).
    For CIFAR-10 at 5000 images/class this is ~5000 * 3072 * 4 bytes = ~60MB.
    """
    templates = {}
    for cls, images in class_images_dict.items():
        all_feats = []
        for img in images:
            feat = compute_fft_magnitude(img, use_log=use_log, color=color)
            all_feats.append(feat)
        # Stack to (N, D) and take median along axis 0
        feat_matrix = np.stack(all_feats, axis=0)   # (N, D)
        median_feat = np.median(feat_matrix, axis=0) # (D,)
        norm = np.linalg.norm(median_feat)
        if norm > 0:
            median_feat = median_feat / norm
        templates[cls] = median_feat
    return templates


def apply_dc_anchoring(features):
    """
    Fix 2: DC-Anchored Normalization.

    After log compression, the DC (zero-frequency) component is at the
    center of the shifted FFT — it represents overall image energy/brightness.
    Dividing by DC makes the features relative: we compare frequency RATIOS
    rather than absolute magnitudes.

    This helps with brightness shifts and noise because both primarily
    affect the DC component, and dividing by DC cancels this out.

    For color FFT features (shape D=3072=32*32*3):
    The DC for each channel is at position H//2 * W + W//2 within the channel.
    We normalize each channel independently.

    For grayscale (D=1024=32*32):
    There is one DC at position H//2 * W + W//2.
    """
    H, W = 32, 32
    dc_idx = (H // 2) * W + (W // 2)  # center of shifted FFT

    if features.ndim == 1:
        features = features[np.newaxis, :]
        squeeze = True
    else:
        squeeze = False

    N, D = features.shape
    anchored = features.copy()

    if D == H * W * 3:  # color FFT
        channel_size = H * W
        for c in range(3):
            offset = c * channel_size
            dc_vals = features[:, offset + dc_idx:offset + dc_idx + 1]  # (N, 1)
            dc_vals = np.where(dc_vals == 0, 1.0, dc_vals)
            anchored[:, offset:offset + channel_size] /= dc_vals
    else:  # grayscale
        dc_vals = features[:, dc_idx:dc_idx + 1]
        dc_vals = np.where(dc_vals == 0, 1.0, dc_vals)
        anchored /= dc_vals

    # Re-normalize after DC division
    norms = np.linalg.norm(anchored, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    anchored = anchored / norms

    return anchored.squeeze(0) if squeeze else anchored


def build_pixel_templates(class_images_dict):
    """
    Build pixel-domain templates (average image per class).
    Used as a sanity-check baseline.
    """
    templates = {}
    for cls, images in class_images_dict.items():
        avg = images.mean(axis=0).ravel().astype(np.float32)
        norm = np.linalg.norm(avg)
        if norm > 0:
            avg = avg / norm
        templates[cls] = avg
    return templates


# ─── Batch Feature Extraction ─────────────────────────────────────────────────

def extract_features_batch(images, mode='fft_color_log'):
    """
    Extract features from a batch of images.

    Args:
        images: (N, H, W, 3) float32 numpy array
        mode: one of:
            'fft_color_log'   — color FFT with log compression (default)
            'fft_gray_log'    — grayscale FFT with log compression
            'fft_color_raw'   — color FFT without log compression
            'fft_phase'       — grayscale FFT magnitude + phase
            'pixel'           — raw pixels

    Returns:
        features: (N, D) float32 numpy array
    """
    feats = []
    for img in images:
        if mode == 'fft_color_log':
            f = compute_fft_magnitude(img, use_log=True, color=True)
        elif mode == 'fft_gray_log':
            f = compute_fft_magnitude(img, use_log=True, color=False)
        elif mode == 'fft_color_raw':
            f = compute_fft_magnitude(img, use_log=False, color=True)
        elif mode == 'fft_phase':
            f = compute_fft_with_phase(img)
        elif mode == 'pixel':
            f = compute_pixel_feature(img)
        else:
            raise ValueError(f"Unknown mode: {mode}")
        feats.append(f)
    return np.stack(feats, axis=0).astype(np.float32)


if __name__ == '__main__':
    # Quick sanity check
    dummy_img = np.random.rand(32, 32, 3).astype(np.float32)
    feat_color = compute_fft_magnitude(dummy_img, use_log=True, color=True)
    feat_gray  = compute_fft_magnitude(dummy_img, use_log=True, color=False)
    feat_phase = compute_fft_with_phase(dummy_img)
    print(f"Color FFT feature dim: {feat_color.shape[0]}")   # 32*32*3 = 3072
    print(f"Gray FFT feature dim:  {feat_gray.shape[0]}")    # 32*32   = 1024
    print(f"Phase FFT feature dim: {feat_phase.shape[0]}")   # 32*32*3 = 3072
    print(f"L2 norms (should be ~1.0): {np.linalg.norm(feat_color):.4f}, "
          f"{np.linalg.norm(feat_gray):.4f}")
