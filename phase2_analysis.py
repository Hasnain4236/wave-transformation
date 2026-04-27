# -*- coding: utf-8 -*-
import sys, io
# Suppress stderr during imports (numpy/bottleneck compatibility warnings)
_stderr_backup = sys.stderr
sys.stderr = io.StringIO()


"""
phase2_analysis.py
==================
Phase 2: Deep Analysis and Targeted Improvements

Parts:
  A — Failure Analysis (most-confused pairs, side-by-side templates)
  B — Frequency Band Analysis (low / mid / high bands)
  C — Weighted Wave Signature (Fisher discriminability scoring)
  D — Low Data Regime Test (wave sig vs CNN at 10..5000 examples/class)
  E — Noise Robustness Test (Gaussian noise at multiple sigma levels)

Usage:
    python phase2_analysis.py [--fast]
      --fast  uses reduced CNN epochs and fewer noise/data points (much faster)
"""

import argparse
import os
import time
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from sklearn.metrics import confusion_matrix, accuracy_score
from sklearn.preprocessing import normalize

from data_loader import (load_cifar10, split_by_class,
                          get_low_data_subset, CIFAR10_CLASSES)
from feature_extraction import (build_wave_signatures,
                                  extract_features_batch,
                                  compute_fft_magnitude)
from classification import (WaveSignatureClassifier, SimpleCNNClassifier)

RESULTS_DIR = './results'
os.makedirs(RESULTS_DIR, exist_ok=True)

# Restore stderr (was suppressed during imports to hide numpy/bottleneck warnings)
sys.stderr = _stderr_backup


# ── Global Plot Style ─────────────────────────────────────────────────────────
DARK_BG    = '#0D1117'
GRID_COLOR = '#21262D'
TEXT_COLOR = '#E6EDF3'
ACCENT     = '#58A6FF'
PALETTE = [
    '#FF6B6B', '#FFD93D', '#6BCB77', '#4D96FF', '#C77DFF',
    '#FF9A3C', '#00C9A7', '#FF5E8A', '#56CFE1', '#B0E0A8'
]

plt.rcParams.update({
    'figure.facecolor': DARK_BG, 'axes.facecolor': DARK_BG,
    'axes.edgecolor': GRID_COLOR, 'axes.labelcolor': TEXT_COLOR,
    'axes.titlecolor': TEXT_COLOR, 'xtick.color': TEXT_COLOR,
    'ytick.color': TEXT_COLOR, 'text.color': TEXT_COLOR,
    'grid.color': GRID_COLOR, 'grid.linewidth': 0.6,
    'legend.facecolor': '#161B22', 'legend.edgecolor': GRID_COLOR,
    'font.family': 'sans-serif', 'font.size': 10,
    'axes.titlesize': 12, 'axes.labelsize': 10,
})


def banner(text):
    print(f'\n{"=" * 65}')
    print(f'  {text}')
    print('=' * 65)


def save_fig(fig, fname):
    path = os.path.join(RESULTS_DIR, fname)
    fig.savefig(path, dpi=150, bbox_inches='tight',
                facecolor=DARK_BG, edgecolor='none')
    plt.close(fig)
    print(f'  Saved: {path}')
    return path


# =============================================================================
# PART A — Failure Analysis
# =============================================================================

def part_a_failure_analysis(test_labels, preds_wave, templates_color):
    """
    A1: Find the 3 most-confused class pairs from the confusion matrix.
    A2: Plot wave signature templates side-by-side for confused pairs.
    A3: Per-class accuracy bar chart (already in Phase 1, but now annotated).
    """
    banner('Part A — Failure Analysis')
    cm = confusion_matrix(test_labels, preds_wave)

    # ── A1: Top confused pairs ────────────────────────────────────────────────
    # Off-diagonal counts represent confusions. We want biggest off-diagonal cells.
    cm_offdiag = cm.copy()
    np.fill_diagonal(cm_offdiag, 0)

    # Flatten and find top 3
    flat_idx = np.argsort(cm_offdiag.ravel())[::-1][:6]  # top 6 to get ~3 pairs
    confused_pairs = []
    seen = set()
    for idx in flat_idx:
        true_cls = idx // 10
        pred_cls = idx % 10
        pair = tuple(sorted([true_cls, pred_cls]))
        if pair not in seen and true_cls != pred_cls:
            confused_pairs.append((true_cls, pred_cls, cm_offdiag[true_cls, pred_cls]))
            seen.add(pair)
        if len(confused_pairs) == 3:
            break

    print('\n  Top 3 Most-Confused Class Pairs:')
    print(f'  {"True Class":<15} {"Predicted As":<15} {"Count":>8}')
    print('  ' + '-' * 42)
    for tc, pc, count in confused_pairs:
        print(f'  {CIFAR10_CLASSES[tc]:<15} {CIFAR10_CLASSES[pc]:<15} {count:>8}')

    # ── A2: Side-by-side template comparison for confused pairs ───────────────
    print('\n  Plotting side-by-side FFT template comparisons...')
    H, W = 32, 32

    fig, axes = plt.subplots(3, 2, figsize=(10, 13))
    fig.suptitle('Most-Confused Class Pairs — FFT Template Comparison\n'
                 '(Do their frequency signatures look similar?)',
                 fontsize=13, fontweight='bold', y=1.01)

    for row_idx, (tc, pc, count) in enumerate(confused_pairs):
        for col_idx, cls_id in enumerate([tc, pc]):
            ax = axes[row_idx, col_idx]
            # Reshape the flat template back to (H, W, 3) → mean across channels
            tmpl = templates_color[cls_id].reshape(H, W, 3).mean(axis=2)
            vmin, vmax = tmpl.min(), tmpl.max()
            display = (tmpl - vmin) / (vmax - vmin + 1e-8)

            im = ax.imshow(display, cmap='inferno', interpolation='nearest')
            label = CIFAR10_CLASSES[cls_id]
            per_cls_acc = cm[cls_id, cls_id] / cm[cls_id].sum()
            ax.set_title(f'{label}  (acc: {per_cls_acc*100:.1f}%)',
                         fontsize=11, fontweight='bold', color=PALETTE[cls_id])
            ax.set_xticks([])
            ax.set_yticks([])
            ax.spines[:].set_edgecolor(PALETTE[cls_id])
            ax.spines[:].set_linewidth(2)
            plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

        # Row label
        axes[row_idx, 0].set_ylabel(
            f'Confusion #{row_idx+1}\n{count} mistakes',
            fontsize=9, color='#8B949E', labelpad=8)

    fig.text(0.5, -0.01,
             'Center = low freq (global structure) | Corners = high freq (fine texture)\n'
             'Similar-looking templates = harder to distinguish via wave signatures',
             ha='center', fontsize=9, color='#8B949E')
    plt.tight_layout()
    save_fig(fig, 'p2a_confused_pairs_templates.png')

    # ── A3: Per-class accuracy bar chart ─────────────────────────────────────
    per_class_acc = cm.diagonal() / cm.sum(axis=1)
    order = np.argsort(per_class_acc)[::-1]

    fig, ax = plt.subplots(figsize=(13, 5))
    colors = [PALETTE[i] for i in order]
    names  = [CIFAR10_CLASSES[i] for i in order]
    accs   = [per_class_acc[i] * 100 for i in order]

    bars = ax.bar(names, accs, color=colors, edgecolor=DARK_BG, linewidth=0.5)
    for bar, acc in zip(bars, accs):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                f'{acc:.1f}%', ha='center', va='bottom', fontsize=9,
                fontweight='bold', color=TEXT_COLOR)

    mean_acc = per_class_acc.mean() * 100
    ax.axhline(y=mean_acc, color=ACCENT, linestyle='--', linewidth=1.5,
               label=f'Mean: {mean_acc:.1f}%')
    ax.axhline(y=10, color='#30363D', linestyle=':', linewidth=1, label='Random: 10%')
    ax.set_ylim(0, max(accs) * 1.2)
    ax.set_ylabel('Per-Class Test Accuracy (%)', fontsize=11)
    ax.set_title('Wave Signature — Per-Class Accuracy (sorted best to worst)\n'
                 'CIFAR-10 | Color FFT with Log Compression',
                 fontsize=13, fontweight='bold')
    ax.legend(fontsize=9)
    ax.grid(axis='y', alpha=0.3)
    plt.xticks(rotation=15, fontsize=10)
    plt.tight_layout()
    save_fig(fig, 'p2a_per_class_accuracy_sorted.png')

    return confused_pairs, per_class_acc


# =============================================================================
# PART B — Frequency Band Analysis
# =============================================================================

def _make_band_mask(H, W, r_min, r_max):
    """
    Create a boolean mask for a ring-shaped frequency band.

    Intuition: After fftshift, DC (zero frequency) is at the center (H/2, W/2).
    Points at radius r from center correspond to spatial frequency r.
    - Low freq  (r < 5):  large-scale color blobs, global shape
    - Mid freq  (5-10):   edges, coarse object boundaries
    - High freq (r > 10): fine textures, noise, detail
    """
    cy, cx = H // 2, W // 2
    Y, X = np.ogrid[:H, :W]
    dist = np.sqrt((Y - cy)**2 + (X - cx)**2)
    return (dist >= r_min) & (dist < r_max)


def _extract_band_features(images, mask, use_log=True):
    """
    Extract FFT features using ONLY the frequencies in `mask`.

    We compute the full FFT but zero out all frequencies outside the band,
    then flatten what remains (masked values only) into a feature vector.
    """
    feats = []
    for img in images:
        # Grayscale FFT for band analysis (cleaner)
        gray = 0.2989*img[:,:,0] + 0.5870*img[:,:,1] + 0.1140*img[:,:,2]
        fft = np.fft.fft2(gray.astype(np.float32))
        fft_s = np.fft.fftshift(fft)
        mag = np.abs(fft_s)
        if use_log:
            mag = np.log1p(mag)
        # Apply mask: keep only band frequencies
        band_vals = mag[mask]
        norm = np.linalg.norm(band_vals)
        if norm > 0:
            band_vals = band_vals / norm
        feats.append(band_vals)
    return np.stack(feats, axis=0).astype(np.float32)


def _build_band_templates(class_images_dict, mask):
    """Build wave signature templates using only the masked frequency band."""
    templates = {}
    for cls, images in class_images_dict.items():
        accum = None
        for img in images:
            gray = 0.2989*img[:,:,0] + 0.5870*img[:,:,1] + 0.1140*img[:,:,2]
            fft = np.fft.fft2(gray.astype(np.float32))
            fft_s = np.fft.fftshift(fft)
            mag = np.abs(fft_s)
            mag = np.log1p(mag)
            band_vals = mag[mask]
            if accum is None:
                accum = band_vals.copy()
            else:
                accum += band_vals
        avg = accum / len(images)
        norm = np.linalg.norm(avg)
        if norm > 0:
            avg /= norm
        templates[cls] = avg
    return templates


def part_b_frequency_band_analysis(class_images, test_images, test_labels):
    """
    Test wave signature classification using only frequencies in each band.

    This reveals WHERE in frequency space the class-discriminative
    information lives: low (shape), mid (edges), or high (texture)?
    """
    banner('Part B — Frequency Band Analysis')
    H, W = 32, 32

    # Define bands (radii in FFT pixel units, max is sqrt(16^2+16^2) ~ 22.6)
    bands = {
        'Low  (r=0-5, global shape)':   (0,  5),
        'Mid  (r=5-10, edges/texture)': (5,  10),
        'High (r=10+, fine detail)':    (10, 25),
        'All  (full spectrum)':          (0,  25),
    }

    results_band = {}
    band_masks   = {}

    for band_name, (r_min, r_max) in bands.items():
        mask = _make_band_mask(H, W, r_min, r_max)
        band_masks[band_name] = mask
        n_freq = mask.sum()
        print(f'\n  Band: {band_name}  ({n_freq} frequency coefficients)')

        templates = _build_band_templates(class_images, mask)
        X_test    = _extract_band_features(test_images, mask)

        clf = WaveSignatureClassifier()
        # Manually stuff the dict-style templates into the classifier
        clf.classes   = sorted(templates.keys())
        clf.templates = normalize(
            np.stack([templates[c] for c in clf.classes], axis=0), norm='l2')

        preds = clf.predict(X_test)
        acc   = accuracy_score(test_labels, preds)
        results_band[band_name] = acc
        print(f'    Accuracy: {acc*100:.2f}%')

    # ── Plot: Band Accuracy Comparison ───────────────────────────────────────
    fig, ax = plt.subplots(figsize=(11, 5))
    names = list(results_band.keys())
    accs  = [results_band[n] * 100 for n in names]

    # Color-code by band type
    band_colors = ['#4D96FF', '#FFD93D', '#FF6B6B', ACCENT]
    bars = ax.barh(names, accs, color=band_colors,
                   edgecolor=GRID_COLOR, linewidth=0.8, height=0.55)

    for bar, acc in zip(bars, accs):
        ax.text(bar.get_width() + 0.3, bar.get_y() + bar.get_height()/2,
                f'{acc:.2f}%', va='center', fontsize=10,
                fontweight='bold', color=TEXT_COLOR)

    ax.axvline(x=10, color='#30363D', linestyle='--', linewidth=1,
               label='Random chance 10%')
    ax.set_xlabel('Test Accuracy (%)', fontsize=11)
    ax.set_title('Wave Signature Accuracy by Frequency Band\n'
                 'Which band carries the most class information?',
                 fontsize=13, fontweight='bold')
    ax.set_xlim(0, max(accs) * 1.2)
    ax.legend(fontsize=9)
    ax.grid(axis='x', alpha=0.4)
    ax.invert_yaxis()
    plt.tight_layout()
    save_fig(fig, 'p2b_frequency_band_accuracy.png')

    # ── Plot: Band Mask Visualization ────────────────────────────────────────
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    fig.suptitle('FFT Frequency Bands (masks on 32x32 spectrum)',
                 fontsize=13, fontweight='bold')

    band_items = [(n, r, c) for (n, r), c in zip(
        [('Low\n(r=0-5)', (0,5)), ('Mid\n(r=5-10)', (5,10)), ('High\n(r=10+)', (10,25))],
        ['#4D96FF', '#FFD93D', '#FF6B6B'])]

    for ax, (name, (r_min, r_max), color) in zip(axes, band_items):
        mask = _make_band_mask(H, W, r_min, r_max)
        display = mask.astype(float)
        im = ax.imshow(display, cmap='Blues', interpolation='nearest')
        acc_key = [k for k in results_band if name.split('\n')[0].strip() in k]
        if acc_key:
            acc_str = f'Acc: {results_band[acc_key[0]]*100:.1f}%'
        else:
            acc_str = ''
        ax.set_title(f'{name}\n{acc_str}', fontsize=11,
                     fontweight='bold', color=color)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.spines[:].set_edgecolor(color)
        ax.spines[:].set_linewidth(2)

    plt.tight_layout()
    save_fig(fig, 'p2b_frequency_band_masks.png')

    return results_band


# =============================================================================
# PART C — Weighted Wave Signature (Fisher Discriminability)
# =============================================================================

def compute_discriminability_weights(templates_dict, H=32, W=32, color=True):
    """
    Compute per-frequency discriminability weights.

    Method: Fisher-inspired scoring in frequency space.
      - For each frequency position, compute variance of template values
        across all classes (high variance = this freq distinguishes classes)
      - Also penalize frequencies that are too noisy (high absolute value overall)
      - Weight = between-class variance at that frequency

    Intuition: If all classes have similar energy at frequency (fx, fy),
    cosine similarity on that frequency gives no useful info — it's just noise.
    If airplane has high energy at freq X but cat has low energy — freq X
    is highly discriminative and should be weighted more.
    """
    classes = sorted(templates_dict.keys())
    n_classes = len(classes)
    # Stack templates: (n_classes, D)
    T = np.stack([templates_dict[c] for c in classes], axis=0)  # (10, D)

    # Between-class variance per dimension
    # = variance of template values across classes
    between_class_var = np.var(T, axis=0)   # (D,)

    # Normalize weights to [0, 1]
    w_min = between_class_var.min()
    w_max = between_class_var.max()
    weights = (between_class_var - w_min) / (w_max - w_min + 1e-10)

    # Soft-threshold: very low discriminability freqs → near-zero
    # (keeps template structure intact, just de-emphasizes junk freqs)
    weights = np.power(weights, 0.5)  # sqrt softens the contrast

    return weights


def _apply_weights(features, weights):
    """Multiply feature vectors by discriminability weights, then renormalize."""
    weighted = features * weights[np.newaxis, :]
    norms = np.linalg.norm(weighted, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    return (weighted / norms).astype(np.float32)


def part_c_weighted_wave_signature(class_images, test_images, test_labels,
                                    templates_color, X_test_color):
    """
    Weighted wave signature: multiply FFT features by per-frequency discriminability
    before cosine similarity. Compare against unweighted baseline.
    """
    banner('Part C — Weighted Wave Signature (Fisher Discriminability)')

    # Unweighted baseline (best from Phase 1)
    clf_base = WaveSignatureClassifier().fit(templates_color)
    preds_unweighted = clf_base.predict(X_test_color)
    acc_unweighted = accuracy_score(test_labels, preds_unweighted)
    print(f'  Unweighted Wave Sig (Color, Log): {acc_unweighted*100:.2f}%')

    # Compute discriminability weights
    print('  Computing frequency discriminability weights...')
    weights = compute_discriminability_weights(templates_color)
    print(f'    Weight stats: min={weights.min():.4f}, max={weights.max():.4f}, '
          f'mean={weights.mean():.4f}')

    # Apply weights to test features AND templates
    X_test_weighted   = _apply_weights(X_test_color, weights)
    templates_weighted = {}
    for cls, tmpl in templates_color.items():
        w = tmpl * weights
        norm = np.linalg.norm(w)
        templates_weighted[cls] = w / norm if norm > 0 else w

    clf_weighted = WaveSignatureClassifier().fit(templates_weighted)
    preds_weighted = clf_weighted.predict(X_test_weighted)
    acc_weighted = accuracy_score(test_labels, preds_weighted)
    print(f'  Weighted Wave Sig (Color, Log):   {acc_weighted*100:.2f}%')

    gain = (acc_weighted - acc_unweighted) * 100
    print(f'  Gain from weighting: {gain:+.2f} percentage points')
    print(f'  {"IMPROVEMENT!" if gain > 0 else "No improvement — weights hurt in this regime"}')

    # ── Plot: Discriminability Weight Map ─────────────────────────────────────
    H, W = 32, 32
    # Reshape weights (3072,) → (32, 32, 3), average across channels
    w_map = weights.reshape(H, W, 3).mean(axis=2)
    w_norm = (w_map - w_map.min()) / (w_map.max() - w_map.min() + 1e-8)

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    fig.suptitle('Weighted Wave Signature — Frequency Discriminability Analysis',
                 fontsize=13, fontweight='bold')

    # Weight map
    im0 = axes[0].imshow(w_norm, cmap='hot', interpolation='nearest')
    axes[0].set_title('Discriminability Weight Map\n(bright = more class-separating)',
                      fontsize=10, fontweight='bold')
    axes[0].set_xticks([]); axes[0].set_yticks([])
    plt.colorbar(im0, ax=axes[0], fraction=0.046, pad=0.04)

    # Accuracy comparison bar
    methods = ['Unweighted\nWave Sig', 'Weighted\nWave Sig (Fisher)']
    accs    = [acc_unweighted * 100, acc_weighted * 100]
    colors  = ['#444C56', ACCENT]
    bars = axes[1].bar(methods, accs, color=colors, edgecolor=DARK_BG, linewidth=0.5)
    for bar, acc in zip(bars, accs):
        axes[1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.2,
                     f'{acc:.2f}%', ha='center', va='bottom',
                     fontsize=11, fontweight='bold', color=TEXT_COLOR)
    axes[1].set_ylim(0, max(accs) * 1.25)
    axes[1].set_ylabel('Test Accuracy (%)', fontsize=11)
    axes[1].set_title(f'Accuracy: Unweighted vs Weighted\nGain: {gain:+.2f}pp',
                      fontsize=10, fontweight='bold')
    axes[1].grid(axis='y', alpha=0.3)

    # Per-class accuracy comparison
    cm_uw = confusion_matrix(test_labels, preds_unweighted)
    cm_w  = confusion_matrix(test_labels, preds_weighted)
    acc_per_uw = cm_uw.diagonal() / cm_uw.sum(axis=1) * 100
    acc_per_w  = cm_w.diagonal()  / cm_w.sum(axis=1) * 100

    x = np.arange(10)
    width = 0.38
    axes[2].bar(x - width/2, acc_per_uw, width, label='Unweighted',
                color='#444C56', edgecolor=DARK_BG)
    axes[2].bar(x + width/2, acc_per_w,  width, label='Weighted',
                color=ACCENT, edgecolor=DARK_BG)
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(CIFAR10_CLASSES, rotation=35, fontsize=8)
    axes[2].set_ylabel('Per-Class Accuracy (%)', fontsize=10)
    axes[2].set_title('Per-Class: Unweighted vs Weighted', fontsize=10, fontweight='bold')
    axes[2].legend(fontsize=9)
    axes[2].grid(axis='y', alpha=0.3)

    plt.tight_layout()
    save_fig(fig, 'p2c_weighted_wave_signature.png')

    return acc_unweighted, acc_weighted, weights


# =============================================================================
# PART D — Low Data Regime Test
# =============================================================================

def part_d_low_data_regime(train_images, train_labels,
                             test_images, test_labels,
                             n_per_class_list, cnn_epochs=20, fast=False):
    """
    Compare wave signature vs CNN across different training set sizes.

    This is the key publishability test: does wave sig beat CNN when
    labeled data is scarce?

    The wave signature builds a template from however many examples
    are given. With very few examples, this template is noisy but
    still meaningful. A CNN with very few examples overfits catastrophically.
    """
    banner('Part D — Low Data Regime: Wave Signature vs CNN')
    print(f'  Training sizes to test: {n_per_class_list} examples/class')
    print(f'  Total test set: {len(test_images)} images')

    wave_accs = []
    cnn_accs  = []

    # Extract full test features once (reused for all sizes)
    print('  Extracting test features...')
    X_test_color = extract_features_batch(test_images, mode='fft_color_log')

    for n in n_per_class_list:
        print(f'\n  --- n_per_class = {n} (total train = {n*10}) ---')

        # Get subset
        sub_imgs, sub_labels = get_low_data_subset(
            train_images, train_labels, n_per_class=n, seed=42)
        class_imgs = split_by_class(sub_imgs, sub_labels)

        # Wave signature (ultra-fast: just template building + dot product)
        t0 = time.time()
        templates = build_wave_signatures(class_imgs, use_log=True, color=True)
        clf = WaveSignatureClassifier().fit(templates)
        preds_wave = clf.predict(X_test_color)
        wave_acc = accuracy_score(test_labels, preds_wave)
        wave_accs.append(wave_acc)
        print(f'        Wave Sig: {wave_acc*100:.2f}%  ({time.time()-t0:.1f}s)')

        # CNN — train from scratch on this subset
        t0 = time.time()
        cnn = SimpleCNNClassifier(epochs=cnn_epochs)
        cnn.fit(sub_imgs, sub_labels, verbose=False)
        preds_cnn = cnn.predict(test_images)
        cnn_acc = accuracy_score(test_labels, preds_cnn)
        cnn_accs.append(cnn_acc)
        print(f'        CNN:      {cnn_acc*100:.2f}%  ({time.time()-t0:.1f}s)')
        print(f'        Delta:    {(wave_acc - cnn_acc)*100:+.2f}pp  '
              f'(wave sig {"wins" if wave_acc > cnn_acc else "loses"})')

    # ── Plot: Accuracy curves ─────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(13, 7))

    total_train = [n * 10 for n in n_per_class_list]

    ax.plot(n_per_class_list, [a*100 for a in wave_accs],
            marker='o', linewidth=2.5, markersize=8,
            color=ACCENT, label='Wave Signature (0 parameters, no training)')
    ax.plot(n_per_class_list, [a*100 for a in cnn_accs],
            marker='s', linewidth=2.5, markersize=8,
            color='#FF6B6B', label=f'Simple CNN (~200K params, {cnn_epochs} epochs)')

    # Shade region where wave sig beats CNN
    w_arr = np.array([a*100 for a in wave_accs])
    c_arr = np.array([a*100 for a in cnn_accs])
    ax.fill_between(n_per_class_list, w_arr, c_arr,
                    where=(w_arr >= c_arr), alpha=0.15, color=ACCENT,
                    label='Region where wave sig wins')
    ax.fill_between(n_per_class_list, w_arr, c_arr,
                    where=(w_arr < c_arr), alpha=0.15, color='#FF6B6B',
                    label='Region where CNN wins')

    # Annotation for crossover point
    for i in range(len(n_per_class_list) - 1):
        if (wave_accs[i] >= cnn_accs[i]) != (wave_accs[i+1] >= cnn_accs[i+1]):
            crossover_x = (n_per_class_list[i] + n_per_class_list[i+1]) / 2
            ax.axvline(x=crossover_x, color='#FFD93D', linestyle='--',
                       linewidth=1.5, alpha=0.7)
            ax.text(crossover_x + 1, ax.get_ylim()[0] + 2,
                    'Crossover', color='#FFD93D', fontsize=9, rotation=90)

    ax.axhline(y=10, color='#30363D', linestyle=':', linewidth=1, alpha=0.7,
               label='Random chance (10%)')
    ax.set_xscale('log')
    ax.set_xlabel('Training Examples per Class (log scale)', fontsize=12)
    ax.set_ylabel('Test Accuracy (%)', fontsize=12)
    ax.set_title('Low Data Regime: Wave Signature vs CNN\n'
                 'Does frequency template matching win with few labeled examples?',
                 fontsize=13, fontweight='bold')
    ax.set_xticks(n_per_class_list)
    ax.get_xaxis().set_major_formatter(plt.ScalarFormatter())
    ax.legend(fontsize=10, loc='upper left')
    ax.grid(alpha=0.3)
    plt.tight_layout()
    save_fig(fig, 'p2d_low_data_regime.png')

    # Print summary table
    print('\n  Low Data Summary Table:')
    print(f'  {"n/class":>8} {"Total":>8} {"Wave Sig":>10} {"CNN":>10} {"Delta":>10}')
    print('  ' + '-' * 52)
    for n, wa, ca in zip(n_per_class_list, wave_accs, cnn_accs):
        winner = 'Wave!' if wa > ca else 'CNN'
        print(f'  {n:>8} {n*10:>8} {wa*100:>9.2f}% {ca*100:>9.2f}% '
              f'{(wa-ca)*100:>+9.2f}pp  [{winner}]')

    return wave_accs, cnn_accs


# =============================================================================
# PART E — Noise Robustness Test
# =============================================================================

def _add_gaussian_noise(images, sigma):
    """
    Add Gaussian noise to images.

    Intuition: Most Gaussian noise energy sits in HIGH frequencies
    (it's spatially uncorrelated = white noise = flat power spectrum).
    Wave signature templates were built on CLEAN images.
    If the signal is concentrated in low/mid freqs and noise in high freqs,
    wave signatures might be naturally robust.

    After adding noise we clip to [0, 1].
    """
    noisy = images + np.random.randn(*images.shape).astype(np.float32) * sigma
    return np.clip(noisy, 0.0, 1.0)


def part_e_noise_robustness(test_images, test_labels,
                              templates_color, cnn_model,
                              sigma_levels=None):
    """
    Evaluate wave signature and CNN degradation under increasing Gaussian noise.

    Only test images are corrupted — templates/training data stays clean.
    This simulates real-world deployment where input quality varies.
    """
    banner('Part E — Noise Robustness Test')
    if sigma_levels is None:
        sigma_levels = [0.0, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0]

    print(f'  Sigma levels: {sigma_levels}')
    print(f'  Test set: {len(test_images)} images')

    # Pre-extract clean color features for template-based classifier
    clf_wave = WaveSignatureClassifier().fit(templates_color)

    wave_accs_noise   = []
    cnn_accs_noise    = []

    for sigma in sigma_levels:
        print(f'\n  sigma = {sigma:.2f}', end='  ')

        # Add noise to test images
        if sigma == 0.0:
            noisy_test = test_images
        else:
            noisy_test = _add_gaussian_noise(test_images, sigma)

        # Wave signature
        X_noisy = extract_features_batch(noisy_test, mode='fft_color_log')
        preds_w = clf_wave.predict(X_noisy)
        wa = accuracy_score(test_labels, preds_w)
        wave_accs_noise.append(wa)
        print(f'Wave Sig: {wa*100:.2f}%', end='  ')

        # CNN
        preds_c = cnn_model.predict(noisy_test)
        ca = accuracy_score(test_labels, preds_c)
        cnn_accs_noise.append(ca)
        print(f'CNN: {ca*100:.2f}%', end='  ')

        delta = (wa - ca) * 100
        print(f'Delta: {delta:+.2f}pp')

    # ── Plot: Noise Degradation Curves ────────────────────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    fig.suptitle('Noise Robustness: Wave Signature vs CNN\n'
                 'Test-time Gaussian noise only (training data clean)',
                 fontsize=13, fontweight='bold')

    # Accuracy curves
    ax = axes[0]
    ax.plot(sigma_levels, [a*100 for a in wave_accs_noise],
            marker='o', linewidth=2.5, markersize=8,
            color=ACCENT, label='Wave Signature')
    ax.plot(sigma_levels, [a*100 for a in cnn_accs_noise],
            marker='s', linewidth=2.5, markersize=8,
            color='#FF6B6B', label='Simple CNN')
    ax.axhline(y=10, color='#30363D', linestyle=':', linewidth=1,
               label='Random chance')
    ax.set_xlabel('Gaussian Noise Sigma', fontsize=12)
    ax.set_ylabel('Test Accuracy (%)', fontsize=12)
    ax.set_title('Accuracy Degradation Under Gaussian Noise', fontsize=11, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(alpha=0.4)

    # Relative degradation (% of clean accuracy retained)
    clean_wave = wave_accs_noise[0]
    clean_cnn  = cnn_accs_noise[0]
    rel_wave = [a / clean_wave * 100 for a in wave_accs_noise]
    rel_cnn  = [a / clean_cnn  * 100 for a in cnn_accs_noise]

    ax2 = axes[1]
    ax2.plot(sigma_levels, rel_wave, marker='o', linewidth=2.5, markersize=8,
             color=ACCENT, label='Wave Signature')
    ax2.plot(sigma_levels, rel_cnn,  marker='s', linewidth=2.5, markersize=8,
             color='#FF6B6B', label='Simple CNN')
    ax2.axhline(y=100, color='#30363D', linestyle='--', linewidth=1,
                label='No degradation')
    ax2.set_xlabel('Gaussian Noise Sigma', fontsize=12)
    ax2.set_ylabel('% of Clean Accuracy Retained', fontsize=12)
    ax2.set_title('Relative Robustness (100% = perfect noise tolerance)',
                  fontsize=11, fontweight='bold')
    ax2.legend(fontsize=10)
    ax2.grid(alpha=0.4)

    plt.tight_layout()
    save_fig(fig, 'p2e_noise_robustness.png')

    # Sample noisy image grid
    fig2, axes2 = plt.subplots(2, len(sigma_levels), figsize=(18, 5))
    fig2.suptitle('Noise Visualization (sample images at each sigma level)',
                  fontsize=12, fontweight='bold')
    # Pick a sample image — class 0 (airplane), first test example
    sample_idx = np.where(test_labels == 0)[0][0]
    sample_img = test_images[sample_idx]

    for col, sigma in enumerate(sigma_levels):
        if sigma == 0:
            noisy_img = sample_img
        else:
            noisy_img = np.clip(sample_img + np.random.randn(*sample_img.shape).astype(np.float32) * sigma, 0, 1)

        axes2[0, col].imshow(noisy_img)
        axes2[0, col].set_title(f's={sigma:.1f}', fontsize=9)
        axes2[0, col].axis('off')

        # FFT of noisy image
        gray = 0.2989*noisy_img[:,:,0] + 0.5870*noisy_img[:,:,1] + 0.1140*noisy_img[:,:,2]
        fft_s = np.fft.fftshift(np.fft.fft2(gray))
        mag = np.log1p(np.abs(fft_s))
        mag_norm = (mag - mag.min()) / (mag.max() - mag.min() + 1e-8)
        axes2[1, col].imshow(mag_norm, cmap='inferno')
        axes2[1, col].set_title(f'FFT|s={sigma:.1f}', fontsize=9)
        axes2[1, col].axis('off')

    axes2[0, 0].set_ylabel('Image', fontsize=9, color=TEXT_COLOR)
    axes2[1, 0].set_ylabel('FFT Mag', fontsize=9, color=TEXT_COLOR)
    plt.tight_layout()
    save_fig(fig2, 'p2e_noise_sample_fft.png')

    # Summary table
    print('\n  Noise Robustness Summary:')
    print(f'  {"Sigma":>7} {"Wave Sig":>10} {"CNN":>10} {"Rel Wave%":>11} {"Rel CNN%":>10} {"Delta":>10}')
    print('  ' + '-' * 62)
    for sig, wa, ca, rw, rc in zip(sigma_levels, wave_accs_noise, cnn_accs_noise, rel_wave, rel_cnn):
        print(f'  {sig:>7.2f} {wa*100:>9.2f}% {ca*100:>9.2f}% '
              f'{rw:>10.1f}% {rc:>9.1f}% {(wa-ca)*100:>+9.2f}pp')

    return wave_accs_noise, cnn_accs_noise


# =============================================================================
# MAIN
# =============================================================================

def run_phase2(fast=False):
    t_total = time.time()

    # ── Load Data ─────────────────────────────────────────────────────────────
    banner('Phase 2 Setup — Loading CIFAR-10')
    train_images, train_labels = load_cifar10(train=True)
    test_images,  test_labels  = load_cifar10(train=False)

    if fast:
        print('  [FAST MODE] Using 4000 train / 2000 test subset')
        train_images, train_labels = get_low_data_subset(
            train_images, train_labels, n_per_class=400)
        test_images, test_labels = get_low_data_subset(
            test_images, test_labels, n_per_class=200)

    print(f'  Train: {len(train_images)} | Test: {len(test_images)}')

    class_images = split_by_class(train_images, train_labels)

    # Build the best Phase 1 configuration (Color, Log) as our Phase 2 baseline
    print('  Building wave signature templates (Color, Log)...')
    templates_color = build_wave_signatures(class_images, use_log=True, color=True)

    print('  Extracting test FFT features...')
    X_test_color = extract_features_batch(test_images, mode='fft_color_log')

    # Get baseline predictions for confusion analysis
    clf_base = WaveSignatureClassifier().fit(templates_color)
    preds_baseline = clf_base.predict(X_test_color)
    print(f'  Baseline accuracy: {accuracy_score(test_labels, preds_baseline)*100:.2f}%')

    # ── Part A ────────────────────────────────────────────────────────────────
    confused_pairs, per_class_acc = part_a_failure_analysis(
        test_labels, preds_baseline, templates_color)

    # ── Part B ────────────────────────────────────────────────────────────────
    band_results = part_b_frequency_band_analysis(
        class_images, test_images, test_labels)

    # ── Part C ────────────────────────────────────────────────────────────────
    acc_uw, acc_w, disc_weights = part_c_weighted_wave_signature(
        class_images, test_images, test_labels,
        templates_color, X_test_color)

    # ── Part D ────────────────────────────────────────────────────────────────
    if fast:
        n_per_class_list = [10, 25, 50, 100, 200, 400]
        cnn_epochs = 15
    else:
        n_per_class_list = [10, 25, 50, 100, 200, 400, 1000, 5000]
        cnn_epochs = 25

    wave_accs_d, cnn_accs_d = part_d_low_data_regime(
        train_images, train_labels,
        test_images, test_labels,
        n_per_class_list=n_per_class_list,
        cnn_epochs=cnn_epochs,
        fast=fast)

    # ── Part E ────────────────────────────────────────────────────────────────
    # Train a CNN on the FULL available training data for noise robustness test
    banner('Part E Setup — Training CNN on full training set')
    if fast:
        sigma_levels = [0.0, 0.1, 0.3, 0.5, 0.7, 1.0]
        noise_cnn_epochs = 15
    else:
        sigma_levels = [0.0, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0]
        noise_cnn_epochs = 25

    print(f'  Training CNN ({noise_cnn_epochs} epochs) on {len(train_images)} images...')
    cnn_full = SimpleCNNClassifier(epochs=noise_cnn_epochs)
    cnn_full.fit(train_images, train_labels, verbose=True)

    wave_accs_e, cnn_accs_e = part_e_noise_robustness(
        test_images, test_labels,
        templates_color, cnn_full,
        sigma_levels=sigma_levels)

    # ── Final Summary ─────────────────────────────────────────────────────────
    elapsed = time.time() - t_total
    banner(f'Phase 2 Complete — {elapsed/60:.1f} minutes')

    print('\n  PHASE 2 SUMMARY:')
    print()
    print('  Part A — Failure Analysis:')
    print(f'    Most confused pair:   {CIFAR10_CLASSES[confused_pairs[0][0]]} <-> '
          f'{CIFAR10_CLASSES[confused_pairs[0][1]]}')
    best_cls = int(np.argmax(per_class_acc))
    worst_cls = int(np.argmin(per_class_acc))
    print(f'    Best classified:      {CIFAR10_CLASSES[best_cls]} ({per_class_acc[best_cls]*100:.1f}%)')
    print(f'    Worst classified:     {CIFAR10_CLASSES[worst_cls]} ({per_class_acc[worst_cls]*100:.1f}%)')
    print()
    print('  Part B — Frequency Bands:')
    best_band = max(band_results, key=band_results.get)
    print(f'    Best band: {best_band.strip()} -> {band_results[best_band]*100:.2f}%')
    print()
    print('  Part C — Weighted Signatures:')
    print(f'    Unweighted: {acc_uw*100:.2f}%  ->  Weighted: {acc_w*100:.2f}%  '
          f'(gain: {(acc_w - acc_uw)*100:+.2f}pp)')
    print()
    print('  Part D — Low Data Regime:')
    wins = sum(1 for wa, ca in zip(wave_accs_d, cnn_accs_d) if wa > ca)
    print(f'    Wave Sig wins at {wins}/{len(wave_accs_d)} training size points')
    if wins > 0:
        print(f'    Publishable finding: wave signature beats CNN when n_per_class <= '
              f'{n_per_class_list[wins-1]}!')
    print()
    print('  Part E — Noise Robustness:')
    rel_wave = [wave_accs_e[i]/wave_accs_e[0] for i in range(len(sigma_levels))]
    rel_cnn  = [cnn_accs_e[i]/cnn_accs_e[0]  for i in range(len(sigma_levels))]
    more_robust = sum(1 for rw, rc in zip(rel_wave, rel_cnn) if rw > rc)
    print(f'    Wave Sig more noise-robust at {more_robust}/{len(sigma_levels)} sigma levels')
    print()

    # Save all Phase 2 results
    results_p2 = {
        'band_results': band_results,
        'weighted_acc': {'unweighted': acc_uw, 'weighted': acc_w, 'gain': acc_w - acc_uw},
        'low_data': {str(n): {'wave': wa, 'cnn': ca}
                     for n, wa, ca in zip(n_per_class_list, wave_accs_d, cnn_accs_d)},
        'noise': {str(s): {'wave': wa, 'cnn': ca}
                  for s, wa, ca in zip(sigma_levels, wave_accs_e, cnn_accs_e)},
    }
    with open(os.path.join(RESULTS_DIR, 'phase2_results.json'), 'w') as f:
        json.dump(results_p2, f, indent=2)
    print(f'  All results saved to {os.path.abspath(RESULTS_DIR)}/')
    print('  Phase 2 plots:')
    for fname in ['p2a_confused_pairs_templates.png', 'p2a_per_class_accuracy_sorted.png',
                  'p2b_frequency_band_accuracy.png', 'p2b_frequency_band_masks.png',
                  'p2c_weighted_wave_signature.png', 'p2d_low_data_regime.png',
                  'p2e_noise_robustness.png', 'p2e_noise_sample_fft.png']:
        print(f'    results/{fname}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Phase 2: Deep Analysis')
    parser.add_argument('--fast', action='store_true',
                        help='Reduced epochs + subset (faster for testing)')
    args = parser.parse_args()
    run_phase2(fast=args.fast)
