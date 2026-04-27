# -*- coding: utf-8 -*-
import sys, io
# Force UTF-8 stdout so Unicode chars work on Windows consoles
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

"""
phase1_baseline.py
==================
Phase 1: Baseline Validation on CIFAR-10

Runs all classifiers and produces all Phase 1 plots + results.

Execution flow:
  1. Load CIFAR-10
  2. Extract features (FFT color, FFT gray, pixels)
  3. Build wave signature templates
  4. Evaluate all methods on test set
  5. Plot: wave signature templates, accuracy comparison,
           confusion matrix, per-class accuracy, similarity distributions
  6. Save all results to results/

Usage:
    python phase1_baseline.py [--fast]   # --fast uses 2k train/1k test subset

Expected runtime (CPU):
  - Full CIFAR-10: ~10 min (KNN is the bottleneck)
  - Fast mode   : ~2  min
"""

import argparse
import os
import time
import json
import numpy as np
from sklearn.metrics import accuracy_score

from data_loader import (load_cifar10, split_by_class, get_low_data_subset,
                          CIFAR10_CLASSES)
from feature_extraction import (build_wave_signatures, extract_features_batch)
from classification import (WaveSignatureClassifier, PixelKNNClassifier,
                             FFTKNNClassifier, FFTSVMClassifier,
                             SimpleCNNClassifier)
from visualization import (plot_wave_signatures, plot_accuracy_comparison,
                            plot_confusion_matrix, plot_per_class_accuracy,
                            plot_similarity_distributions, print_results_table)

RESULTS_DIR = './results'
os.makedirs(RESULTS_DIR, exist_ok=True)


def banner(text):
    """Print a section header."""
    print(f'\n{"=" * 60}')
    print(f'  {text}')
    print('=' * 60)


def run_phase1(fast=False):
    t0 = time.time()

    # ── 1. Load Data ──────────────────────────────────────────────────────────
    banner('Step 1/6 — Loading CIFAR-10')
    train_images, train_labels = load_cifar10(train=True)
    test_images,  test_labels  = load_cifar10(train=False)

    if fast:
        print("  [FAST MODE] Using 4000 train / 2000 test subset")
        train_images, train_labels = get_low_data_subset(
            train_images, train_labels, n_per_class=400)
        test_images, test_labels = get_low_data_subset(
            test_images, test_labels, n_per_class=200)

    print(f"  Train: {train_images.shape[0]} images | Test: {test_images.shape[0]} images")

    class_images = split_by_class(train_images, train_labels)

    # ── 2. Build Wave Signature Templates ────────────────────────────────────
    banner('Step 2/6 — Building Wave Signature Templates')

    print("  Building color FFT templates...")
    templates_color = build_wave_signatures(class_images, use_log=True, color=True)

    print("  Building grayscale FFT templates...")
    templates_gray  = build_wave_signatures(class_images, use_log=True, color=False)

    print("  Building raw (no-log) FFT templates...")
    templates_raw   = build_wave_signatures(class_images, use_log=False, color=True)

    print("  Building phase-inclusive templates...")
    templates_phase = build_wave_signatures(class_images, use_log=True,
                                             color=False, use_phase=True)

    # ── 3. Extract Test Features ──────────────────────────────────────────────
    banner('Step 3/6 — Extracting Test Features')

    print("  Color FFT features...")
    t = time.time()
    X_test_color = extract_features_batch(test_images, mode='fft_color_log')
    print(f"    Done in {time.time()-t:.1f}s | shape: {X_test_color.shape}")

    print("  Gray FFT features...")
    X_test_gray  = extract_features_batch(test_images, mode='fft_gray_log')
    print(f"    Done in {time.time()-t:.1f}s | shape: {X_test_gray.shape}")

    print("  Phase FFT features...")
    X_test_phase = extract_features_batch(test_images, mode='fft_phase')
    print(f"    Done in {time.time()-t:.1f}s | shape: {X_test_phase.shape}")

    print("  Pixel features...")
    X_test_pixel = extract_features_batch(test_images, mode='pixel')
    print(f"    Done in {time.time()-t:.1f}s | shape: {X_test_pixel.shape}")

    # Also extract TRAIN features (needed for KNN + SVM)
    print("\n  Extracting TRAIN features for KNN/SVM...")
    X_train_color = extract_features_batch(train_images, mode='fft_color_log')
    X_train_gray  = extract_features_batch(train_images, mode='fft_gray_log')
    X_train_pixel = extract_features_batch(train_images, mode='pixel')

    # ── 4. Evaluate All Methods ───────────────────────────────────────────────
    banner('Step 4/6 — Running Classifiers')
    results = {}

    # 4a. Wave Signatures (our main idea — multiple variants)
    print("\n  [1/6] Wave Signature — Color FFT (log)")
    clf = WaveSignatureClassifier(mode='fft_color_log').fit(templates_color)
    preds_wave_color = clf.predict(X_test_color)
    acc = accuracy_score(test_labels, preds_wave_color)
    results['Wave Sig (Color, Log)'] = acc
    # Also save similarity scores for the color model (used in distribution plot)
    sim_scores_color = clf.get_similarity_scores(X_test_color)
    print(f"    Accuracy: {acc:.4f} ({acc*100:.2f}%)")

    print("  [2/6] Wave Signature — Grayscale FFT (log)")
    clf_gray = WaveSignatureClassifier(mode='fft_gray_log').fit(templates_gray)
    preds_wave_gray = clf_gray.predict(X_test_gray)
    acc = accuracy_score(test_labels, preds_wave_gray)
    results['Wave Sig (Gray, Log)'] = acc
    print(f"    Accuracy: {acc:.4f} ({acc*100:.2f}%)")

    print("  [3/6] Wave Signature — Color FFT (raw, no log)")
    clf_raw = WaveSignatureClassifier(mode='fft_color_raw').fit(templates_raw)
    preds_wave_raw = clf_raw.predict(extract_features_batch(test_images, mode='fft_color_raw'))
    acc = accuracy_score(test_labels, preds_wave_raw)
    results['Wave Sig (Color, Raw)'] = acc
    print(f"    Accuracy: {acc:.4f} ({acc*100:.2f}%)")

    print("  [4/6] Wave Signature — Gray FFT + Phase")
    clf_phase = WaveSignatureClassifier(mode='fft_phase').fit(templates_phase)
    preds_wave_phase = clf_phase.predict(X_test_phase)
    acc = accuracy_score(test_labels, preds_wave_phase)
    results['Wave Sig (Phase)'] = acc
    print(f"    Accuracy: {acc:.4f} ({acc*100:.2f}%)")

    print("  [5/6] Pixel KNN (k=5) — baseline")
    knn_pix = PixelKNNClassifier(k=5).fit(X_train_pixel, train_labels)
    preds_knn_pix = knn_pix.predict(X_test_pixel)
    acc = accuracy_score(test_labels, preds_knn_pix)
    results['Pixel KNN (k=5)'] = acc
    print(f"    Accuracy: {acc:.4f} ({acc*100:.2f}%)")

    print("  [6/6] FFT KNN (k=5)")
    knn_fft = FFTKNNClassifier(k=5).fit(X_train_color, train_labels)
    preds_knn_fft = knn_fft.predict(X_test_color)
    acc = accuracy_score(test_labels, preds_knn_fft)
    results['FFT KNN (k=5)'] = acc
    print(f"    Accuracy: {acc:.4f} ({acc*100:.2f}%)")

    print("  [7/6] FFT Linear SVM")
    svm = FFTSVMClassifier(C=0.1).fit(X_train_color, train_labels)
    preds_svm = svm.predict(X_test_color)
    acc = accuracy_score(test_labels, preds_svm)
    results['FFT Linear SVM'] = acc
    print(f"    Accuracy: {acc:.4f} ({acc*100:.2f}%)")

    print("  [8/6] Simple CNN")
    cnn = SimpleCNNClassifier(epochs=30 if not fast else 15)
    cnn.fit(train_images, train_labels, verbose=True)
    preds_cnn = cnn.predict(test_images)
    acc = accuracy_score(test_labels, preds_cnn)
    results['Simple CNN'] = acc
    print(f"    Accuracy: {acc:.4f} ({acc*100:.2f}%)")

    # ── 5. Print Summary Table ────────────────────────────────────────────────
    banner('Step 5/6 — Results Summary')
    print_results_table(results)

    # Save results as JSON for later analysis
    with open(os.path.join(RESULTS_DIR, 'phase1_results.json'), 'w') as f:
        json.dump(results, f, indent=2)
    print(f"  Results saved to {RESULTS_DIR}/phase1_results.json")

    # ── 6. Generate All Plots ─────────────────────────────────────────────────
    banner('Step 6/6 — Generating Plots')

    print("  [Plot 1] Wave signature templates...")
    plot_wave_signatures(templates_color, image_size=(32, 32),
                         mode='fft_color_log', results_dir=RESULTS_DIR)

    print("  [Plot 2] Accuracy comparison bar chart...")
    plot_accuracy_comparison(results, results_dir=RESULTS_DIR)

    print("  [Plot 3] Confusion matrix (best wave signature variant)...")
    best_wave_key = max([k for k in results if 'Wave Sig' in k], key=lambda k: results[k])
    print(f"    Best wave variant: '{best_wave_key}' ({results[best_wave_key]*100:.2f}%)")
    # Use the color predictions as the best (will re-check vs others)
    if best_wave_key == 'Wave Sig (Color, Log)':
        best_preds = preds_wave_color
    elif best_wave_key == 'Wave Sig (Gray, Log)':
        best_preds = preds_wave_gray
    elif best_wave_key == 'Wave Sig (Phase)':
        best_preds = preds_wave_phase
    else:
        best_preds = preds_wave_raw
    plot_confusion_matrix(test_labels, best_preds,
                          title=f'Wave Signature ({best_wave_key}) — Confusion Matrix',
                          results_dir=RESULTS_DIR)

    print("  [Plot 4] Per-class accuracy...")
    plot_per_class_accuracy(test_labels, best_preds, results_dir=RESULTS_DIR)

    print("  [Plot 5] Similarity distributions...")
    plot_similarity_distributions(sim_scores_color, test_labels,
                                   results_dir=RESULTS_DIR)

    # ── Done ──────────────────────────────────────────────────────────────────
    elapsed = time.time() - t0
    banner(f'Phase 1 Complete in {elapsed/60:.1f} minutes')

    print(f"  All plots saved to: {os.path.abspath(RESULTS_DIR)}/")
    print()

    # Print key insights
    wave_best      = max(v for k, v in results.items() if 'Wave Sig' in k)
    pixel_knn_acc  = results.get('Pixel KNN (k=5)', 0)
    cnn_acc        = results.get('Simple CNN', 0)
    print("  KEY FINDINGS:")
    print(f"    Best Wave Signature accuracy : {wave_best*100:.2f}%")
    print(f"    Pixel KNN accuracy           : {pixel_knn_acc*100:.2f}%")
    print(f"    Simple CNN accuracy          : {cnn_acc*100:.2f}%")
    print(f"    Wave Sig beats Pixel KNN?    : {'✓ YES' if wave_best > pixel_knn_acc else '✗ NO'}")
    print(f"    Wave Sig beats CNN?          : {'✓ YES' if wave_best > cnn_acc else '✗ NO (expected)'}")
    print()

    return results, test_labels, best_preds, sim_scores_color


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Phase 1: Wave Signature Baseline Validation')
    parser.add_argument('--fast', action='store_true',
                        help='Use a small subset (faster testing)')
    args = parser.parse_args()
    run_phase1(fast=args.fast)
