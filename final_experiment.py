# -*- coding: utf-8 -*-
import sys, io
_stderr_backup = sys.stderr
sys.stderr = io.StringIO()

"""
final_experiment.py
===================
The paper's main result: few-shot learning comparison.

Experiment 1 — Olivetti Faces (40-class, 10 images/class)
  Shot range: n = 1, 2, 3, 4, 5, 6, 7, 8 examples per class
  Methods: Wave Sig | 1-NN Pixels | 1-NN FFT | Simple CNN | ResNet18 pretrained

Experiment 2 — Synthetic Textures (10-class)
  Shot range: n = 5, 10, 20, 30, 50, 75, 100, 150, 200
  Same 5 methods — find exact CNN/ResNet18 crossover vs Wave Sig

Outputs:
  results/final_olivetti_fewshot.png
  results/final_texture_fewshot.png
  results/final_experiment_numbers.json
"""

import os, json, time
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import normalize
from sklearn.datasets import fetch_olivetti_faces
from PIL import Image

from feature_extraction import (
    build_wave_signatures_augmented, extract_features_batch
)
from classification import (
    WaveSignatureClassifier, SimpleCNNClassifier, ResNet18Classifier
)

import sys
sys.stderr = _stderr_backup   # restore

RESULTS_DIR = './results'
os.makedirs(RESULTS_DIR, exist_ok=True)

# ── Style ─────────────────────────────────────────────────────────────────────
DARK_BG    = '#0D1117'
TEXT_COLOR = '#E6EDF3'
GRID_COLOR = '#21262D'
ACCENT     = '#58A6FF'
C_WAVE  = '#58A6FF'   # blue
C_1NN_P = '#FFD93D'   # yellow
C_1NN_F = '#FF9A3C'   # orange
C_CNN   = '#FF6B6B'   # red
C_RES   = '#C77DFF'   # purple

plt.rcParams.update({
    'figure.facecolor': DARK_BG, 'axes.facecolor': DARK_BG,
    'axes.edgecolor': GRID_COLOR, 'axes.labelcolor': TEXT_COLOR,
    'axes.titlecolor': TEXT_COLOR, 'xtick.color': TEXT_COLOR,
    'ytick.color': TEXT_COLOR, 'text.color': TEXT_COLOR,
    'grid.color': GRID_COLOR, 'grid.linewidth': 0.5,
    'legend.facecolor': '#161B22', 'legend.edgecolor': GRID_COLOR,
    'font.size': 10, 'axes.titlesize': 11,
})

def banner(t): print(f'\n{"="*65}\n  {t}\n{"="*65}')
def save_fig(fig, fname):
    p = os.path.join(RESULTS_DIR, fname)
    fig.savefig(p, dpi=150, bbox_inches='tight', facecolor=DARK_BG)
    plt.close(fig)
    print(f'  Saved: {p}')


# =============================================================================
# DATA HELPERS
# =============================================================================

def load_olivetti():
    """Load Olivetti Faces: 400 images, 40 subjects × 10 images, 64×64 grayscale."""
    print('  Loading Olivetti Faces...')
    data = fetch_olivetti_faces(shuffle=False, random_state=42)
    imgs_64 = data.images            # (400, 64, 64) float32 in [0,1]
    labels  = data.target            # (400,) int 0..39

    # Resize 64→32, replicate to RGB (FFT works on any size but 32 matches existing code)
    resized = []
    for img in imgs_64:
        pil  = Image.fromarray((img * 255).astype(np.uint8), mode='L').resize((32, 32))
        rgb  = np.stack([np.array(pil)] * 3, axis=-1).astype(np.float32) / 255.0
        resized.append(rgb)

    images = np.stack(resized, axis=0)   # (400, 32, 32, 3)
    return images, labels, 40


def make_olivetti_split(images, labels, n_train, n_classes=40, seed=0):
    """
    Fixed test set of 2 per class (images 0,1 per subject).
    Train: deterministically pick n_train from remaining 8.
    """
    rng = np.random.default_rng(seed)
    train_idx, test_idx = [], []
    for cls in range(n_classes):
        cls_idx = np.where(labels == cls)[0]   # indices for this subject
        # First 2 always go to test
        test_idx.extend(cls_idx[:2].tolist())
        pool = cls_idx[2:]
        chosen = rng.choice(pool, size=min(n_train, len(pool)), replace=False)
        train_idx.extend(chosen.tolist())

    tr_i = np.array(train_idx)
    te_i = np.array(test_idx)
    return images[tr_i], labels[tr_i], images[te_i], labels[te_i]


TEXTURE_CLASSES = [
    'horizontal_stripes', 'vertical_stripes', 'checkerboard', 'dots',
    'diagonal_stripes', 'grid', 'random_noise',
    'smooth_gradient_h', 'smooth_gradient_v', 'crosshatch'
]

def _make_texture(name, size=32, seed=0):
    rng = np.random.default_rng(seed)
    img = np.zeros((size, size, 3), dtype=np.float32)
    if name == 'horizontal_stripes':
        freq = rng.integers(3, 7)
        for y in range(size): img[y,:] = 0.8 if (y//freq)%2==0 else 0.2
    elif name == 'vertical_stripes':
        freq = rng.integers(3, 7)
        for x in range(size): img[:,x] = 0.8 if (x//freq)%2==0 else 0.2
    elif name == 'checkerboard':
        freq = rng.integers(3, 6)
        for y in range(size):
            for x in range(size): img[y,x] = 0.9 if ((y//freq)+(x//freq))%2==0 else 0.1
    elif name == 'dots':
        spacing, rad = rng.integers(5,9), rng.integers(1,3)
        for cy in range(spacing//2, size, spacing):
            for cx in range(spacing//2, size, spacing):
                for dy in range(-rad, rad+1):
                    for dx in range(-rad, rad+1):
                        if dy*dy+dx*dx<=rad*rad:
                            ny,nx=cy+dy,cx+dx
                            if 0<=ny<size and 0<=nx<size: img[ny,nx]=0.9
    elif name == 'diagonal_stripes':
        freq = rng.integers(4, 8)
        for y in range(size):
            for x in range(size): img[y,x] = 0.85 if ((y+x)//freq)%2==0 else 0.15
    elif name == 'grid':
        gap = rng.integers(4, 8); img[:]=0.1
        for i in range(0,size,gap): img[i:i+1,:]=0.9; img[:,i:i+1]=0.9
    elif name == 'random_noise':
        img[:] = rng.random((size,size,3)).astype(np.float32)
    elif name == 'smooth_gradient_h':
        for x in range(size): img[:,x] = x/size
    elif name == 'smooth_gradient_v':
        for y in range(size): img[y,:] = y/size
    elif name == 'crosshatch':
        freq = rng.integers(4, 7)
        for y in range(size):
            for x in range(size):
                img[y,x] = 0.85 if ((y//freq)%2==0 or (x//freq)%2==0) else 0.15
    noise = rng.normal(0, 0.04, img.shape).astype(np.float32)
    tint  = rng.uniform(0.7, 1.0, 3).astype(np.float32)
    return np.clip((img + noise) * tint[None,None,:], 0, 1)


def generate_texture_dataset(n_per_class=200, size=32, seed=0):
    imgs, lbls = [], []
    for cid, name in enumerate(TEXTURE_CLASSES):
        for i in range(n_per_class):
            imgs.append(_make_texture(name, size, seed*10000 + cid*1000 + i))
            lbls.append(cid)
    imgs = np.stack(imgs, axis=0)
    lbls = np.array(lbls, dtype=np.int64)
    rng  = np.random.default_rng(seed)
    idx  = rng.permutation(len(imgs))
    return imgs[idx], lbls[idx]


# =============================================================================
# 5-METHOD EVALUATION ENGINE
# =============================================================================

def run_five_methods(train_imgs, train_lbls, test_imgs, test_lbls,
                     n_classes, cnn_epochs, res_epochs, fast=False):
    """
    Evaluate all 5 methods and return accuracy dict.
    Returns: {'wave', 'nn_pixel', 'nn_fft', 'cnn', 'resnet'}
    """
    results = {}

    # ── 1. Wave Signature (augmented templates) ────────────────────────────────
    by_class = {}
    for cls in np.unique(train_lbls):
        by_class[int(cls)] = train_imgs[train_lbls == cls]

    # Skip augmentation if <2 images per class (too few to augment)
    n_min = min(len(v) for v in by_class.values())
    if n_min >= 1:
        templates = build_wave_signatures_augmented(
            by_class, use_log=True, color=True,
            noise_sigmas=(0.05, 0.1), brightness_range=(0.85, 1.15))
    else:
        from feature_extraction import build_wave_signatures
        templates = build_wave_signatures(by_class, use_log=True, color=True)

    clf = WaveSignatureClassifier().fit(templates)
    X_test = extract_features_batch(test_imgs, mode='fft_color_log')
    results['wave'] = accuracy_score(test_lbls, clf.predict(X_test))

    # ── 2. 1-NN on raw pixels ─────────────────────────────────────────────────
    X_train_pix = train_imgs.reshape(len(train_imgs), -1).astype(np.float32)
    X_test_pix  = test_imgs.reshape(len(test_imgs), -1).astype(np.float32)
    X_train_pix = normalize(X_train_pix, norm='l2')
    X_test_pix  = normalize(X_test_pix,  norm='l2')
    nn_pix = KNeighborsClassifier(n_neighbors=1, metric='cosine',
                                  algorithm='brute', n_jobs=-1)
    nn_pix.fit(X_train_pix, train_lbls)
    results['nn_pixel'] = accuracy_score(test_lbls, nn_pix.predict(X_test_pix))

    # ── 3. 1-NN on FFT features ───────────────────────────────────────────────
    X_train_fft = extract_features_batch(train_imgs, mode='fft_color_log')
    nn_fft = KNeighborsClassifier(n_neighbors=1, metric='cosine',
                                  algorithm='brute', n_jobs=-1)
    nn_fft.fit(X_train_fft, train_lbls)
    results['nn_fft'] = accuracy_score(test_lbls, nn_fft.predict(X_test))

    # ── 4. Simple CNN ─────────────────────────────────────────────────────────
    cnn = SimpleCNNClassifier(n_classes=n_classes, epochs=cnn_epochs)
    cnn.fit(train_imgs, train_lbls, verbose=False)
    results['cnn'] = accuracy_score(test_lbls, cnn.predict(test_imgs))

    # ── 5. ResNet18 pretrained ────────────────────────────────────────────────
    res = ResNet18Classifier(n_classes=n_classes, epochs=res_epochs,
                             freeze_backbone=True, input_size=32)
    res.fit(train_imgs, train_lbls, verbose=False)
    results['resnet'] = accuracy_score(test_lbls, res.predict(test_imgs))

    return results


# =============================================================================
# PLOTTING
# =============================================================================

def plot_fewshot(n_list, all_results, chance_pct, title, fname,
                 xlabel='Training Examples per Class'):
    """
    all_results: list of dicts with keys wave/nn_pixel/nn_fft/cnn/resnet
    """
    wave_a   = [r['wave']*100    for r in all_results]
    nnp_a    = [r['nn_pixel']*100 for r in all_results]
    nnf_a    = [r['nn_fft']*100  for r in all_results]
    cnn_a    = [r['cnn']*100     for r in all_results]
    res_a    = [r['resnet']*100  for r in all_results]

    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(18, 7))
    fig.suptitle(title, fontsize=14, fontweight='bold', color=TEXT_COLOR)

    for ax_ in (ax, ax2):
        ax_.plot(n_list, wave_a,  'o-',  lw=2.5, ms=8,  color=C_WAVE,
                 label='Wave Signature (0 params, no training)')
        ax_.plot(n_list, nnp_a,   's--', lw=1.8, ms=7,  color=C_1NN_P,
                 label='1-NN Raw Pixels')
        ax_.plot(n_list, nnf_a,   '^--', lw=1.8, ms=7,  color=C_1NN_F,
                 label='1-NN FFT Features')
        ax_.plot(n_list, cnn_a,   's-',  lw=2.5, ms=8,  color=C_CNN,
                 label='Simple CNN (~200K params)')
        ax_.plot(n_list, res_a,   '^-',  lw=2.5, ms=8,  color=C_RES,
                 label='ResNet18 pretrained (frozen)')
        ax_.axhline(chance_pct, color='#30363D', ls=':', lw=1,
                    label=f'Random ({chance_pct:.1f}%)')
        ax_.set_xlabel(xlabel, fontsize=11)
        ax_.set_ylabel('Test Accuracy (%)', fontsize=11)
        ax_.legend(fontsize=9, loc='upper left')
        ax_.grid(alpha=0.3)

    # Left: linear scale
    ax.set_title('Linear Scale', fontsize=11, fontweight='bold')

    # Right: log scale (for wide ranges)
    ax2.set_xscale('log')
    ax2.set_title('Log Scale', fontsize=11, fontweight='bold')
    try:
        ax2.set_xticks(n_list)
        ax2.get_xaxis().set_major_formatter(plt.ScalarFormatter())
    except Exception:
        pass

    # Shade where Wave beats CNN
    w = np.array(wave_a); c = np.array(cnn_a)
    for ax_ in (ax, ax2):
        ax_.fill_between(n_list, w, c, where=(w>=c), alpha=0.12, color=C_WAVE,
                         label='_nolegend_')
        ax_.fill_between(n_list, w, c, where=(w<c),  alpha=0.10, color=C_CNN,
                         label='_nolegend_')

    # Annotate crossover: wave vs ResNet
    for i in range(len(n_list)-1):
        if (wave_a[i] >= res_a[i]) != (wave_a[i+1] >= res_a[i+1]):
            mid = (n_list[i] + n_list[i+1]) / 2
            for ax_ in (ax,):
                ax_.axvline(mid, color='#FFD93D', ls='--', lw=1.5, alpha=0.8)
                ax_.text(mid + 0.05*(n_list[-1]-n_list[0]),
                         ax_.get_ylim()[0] + 3,
                         'Wave/ResNet\ncrossover',
                         color='#FFD93D', fontsize=8)
            break

    plt.tight_layout()
    save_fig(fig, fname)


def print_table(n_list, all_results, methods=('wave','nn_pixel','nn_fft','cnn','resnet')):
    labels = {'wave':'Wave   ','nn_pixel':'1NN-Pix',
              'nn_fft':'1NN-FFT','cnn':'CNN    ','resnet':'ResNet '}
    print(f'  {"n":>5}  ' + '  '.join(f'{labels[m]:>9}' for m in methods))
    print('  ' + '-'*60)
    for n, r in zip(n_list, all_results):
        row = f'  {n:>5}  '
        for m in methods:
            row += f'{r[m]*100:>8.1f}%  '
        print(row)


# =============================================================================
# EXPERIMENT 1 — OLIVETTI FEW-SHOT
# =============================================================================

def experiment_olivetti(fast=False):
    banner('Experiment 1 — Olivetti Faces Few-Shot (1–8 shots, 40 classes)')

    images, labels, n_classes = load_olivetti()
    n_shots = list(range(1, 9))   # 1, 2, ... 8

    # Fixed test set: 2 images per class = 80 test images total
    # Using n_train=1 → train on 1/class (from pool of 8), test on 2/class = 80 images
    # Using n_train=8 → train on 8, test on 2

    cnn_epochs = 10 if fast else 30
    res_epochs = 8  if fast else 20

    all_results = []
    for n in n_shots:
        t0 = time.time()
        tr_i, tr_l, te_i, te_l = make_olivetti_split(images, labels, n_train=n, n_classes=n_classes)
        res = run_five_methods(tr_i, tr_l, te_i, te_l,
                               n_classes=n_classes,
                               cnn_epochs=cnn_epochs,
                               res_epochs=res_epochs,
                               fast=fast)
        all_results.append(res)
        elapsed = time.time() - t0
        print(f'  n={n}  Wave={res["wave"]*100:.1f}%  1NN-Pix={res["nn_pixel"]*100:.1f}%  '
              f'1NN-FFT={res["nn_fft"]*100:.1f}%  CNN={res["cnn"]*100:.1f}%  '
              f'ResNet={res["resnet"]*100:.1f}%  ({elapsed:.0f}s)')

    print('\n  Summary Table:')
    print_table(n_shots, all_results)

    # Find crossovers
    wave_a = [r['wave'] for r in all_results]
    res_a  = [r['resnet'] for r in all_results]
    cnn_a  = [r['cnn'] for r in all_results]
    for i in range(len(n_shots)-1):
        if wave_a[i] >= res_a[i] and wave_a[i+1] < res_a[i+1]:
            print(f'\n  ResNet18 catches Wave Sig between n={n_shots[i]} and n={n_shots[i+1]}')
        if wave_a[i] >= cnn_a[i] and wave_a[i+1] < cnn_a[i+1]:
            print(f'  CNN catches Wave Sig between n={n_shots[i]} and n={n_shots[i+1]}')
    if all(wa >= ra for wa, ra in zip(wave_a, res_a)):
        print('  Wave Sig beats ResNet18 at ALL tested shot counts!')

    plot_fewshot(n_shots, all_results,
                 chance_pct=100.0/n_classes,
                 title='Experiment 1: Olivetti Faces Few-Shot (40 classes)\n'
                       '5-method comparison — 1 to 8 training examples per subject',
                 fname='final_olivetti_fewshot.png',
                 xlabel='Training Shots per Class')

    return n_shots, all_results


# =============================================================================
# EXPERIMENT 2 — TEXTURE FEW-SHOT
# =============================================================================

def experiment_texture(fast=False):
    banner('Experiment 2 — Texture Dataset Few-Shot (10 classes)')

    n_sizes = [5, 10, 20, 30, 50] if fast else [5, 10, 20, 30, 50, 75, 100, 150, 200]
    cnn_epochs = 12 if fast else 20
    res_epochs = 8  if fast else 15

    max_n = n_sizes[-1]
    print(f'  Generating train pool ({max_n} per class) and test (100 per class)...')
    train_pool, train_pool_lbls = generate_texture_dataset(n_per_class=max_n, seed=1)
    test_imgs,  test_lbls       = generate_texture_dataset(n_per_class=100,   seed=99)
    print(f'  Train pool: {len(train_pool)} | Test: {len(test_imgs)}')

    all_results = []
    for n in n_sizes:
        # Take first n*10 matching the n_per_class structure
        tr_imgs, tr_lbls = [], []
        for cls in range(10):
            cls_idx = np.where(train_pool_lbls == cls)[0][:n]
            tr_imgs.append(train_pool[cls_idx])
            tr_lbls.append(train_pool_lbls[cls_idx])
        tr_imgs = np.concatenate(tr_imgs, axis=0)
        tr_lbls = np.concatenate(tr_lbls, axis=0)

        t0 = time.time()
        res = run_five_methods(tr_imgs, tr_lbls, test_imgs, test_lbls,
                               n_classes=10,
                               cnn_epochs=cnn_epochs,
                               res_epochs=res_epochs,
                               fast=fast)
        all_results.append(res)
        elapsed = time.time() - t0
        print(f'  n={n:3d}  Wave={res["wave"]*100:.1f}%  1NN-Pix={res["nn_pixel"]*100:.1f}%  '
              f'1NN-FFT={res["nn_fft"]*100:.1f}%  CNN={res["cnn"]*100:.1f}%  '
              f'ResNet={res["resnet"]*100:.1f}%  ({elapsed:.0f}s)')

    print('\n  Summary Table:')
    print_table(n_sizes, all_results)

    # Find crossovers
    wave_a = [r['wave'] for r in all_results]
    cnn_a  = [r['cnn']  for r in all_results]
    res_a  = [r['resnet'] for r in all_results]
    for i in range(len(n_sizes)-1):
        if wave_a[i] >= cnn_a[i] and wave_a[i+1] < cnn_a[i+1]:
            print(f'\n  CNN catches Wave Sig between n={n_sizes[i]} and n={n_sizes[i+1]}')
        if wave_a[i] >= res_a[i] and wave_a[i+1] < res_a[i+1]:
            print(f'  ResNet18 catches Wave Sig between n={n_sizes[i]} and n={n_sizes[i+1]}')

    plot_fewshot(n_sizes, all_results,
                 chance_pct=10.0,
                 title='Experiment 2: Texture Classification Few-Shot (10 classes)\n'
                       '5-method comparison — synthetic textures',
                 fname='final_texture_fewshot.png',
                 xlabel='Training Examples per Texture Class')

    return n_sizes, all_results


# =============================================================================
# MAIN
# =============================================================================

def main(fast=False):
    print(f'\n{"#"*65}')
    print('  FINAL EXPERIMENT — Few-Shot Learning Comparison')
    print(f'  Fast mode: {fast}')
    print(f'{"#"*65}')

    t0 = time.time()
    all_data = {}

    n_oli, res_oli = experiment_olivetti(fast=fast)
    all_data['olivetti'] = {
        'n_shots': n_oli,
        'results': res_oli
    }

    n_tex, res_tex = experiment_texture(fast=fast)
    all_data['texture'] = {
        'n_sizes': n_tex,
        'results': res_tex
    }

    # Save all numbers
    def to_ser(obj):
        if isinstance(obj, (np.float32, np.float64, float)): return float(obj)
        if isinstance(obj, (np.int32, np.int64, int)): return int(obj)
        if isinstance(obj, dict): return {k: to_ser(v) for k, v in obj.items()}
        if isinstance(obj, list): return [to_ser(v) for v in obj]
        return obj

    path = os.path.join(RESULTS_DIR, 'final_experiment_numbers.json')
    with open(path, 'w') as f:
        json.dump(to_ser(all_data), f, indent=2)
    print(f'\n  All numbers saved: {path}')

    elapsed = (time.time() - t0) / 60
    print(f'\n{"="*65}')
    print(f'  Final Experiment Complete in {elapsed:.1f} minutes')
    print(f'{"="*65}')
    print('\n  Output files:')
    for fname in ['final_olivetti_fewshot.png', 'final_texture_fewshot.png',
                  'final_experiment_numbers.json']:
        p = os.path.join(RESULTS_DIR, fname)
        status = 'OK' if os.path.exists(p) else 'MISSING'
        print(f'    [{status}] results/{fname}')


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--fast', action='store_true',
                        help='Fewer epochs and size points for quick validation')
    args = parser.parse_args()
    main(fast=args.fast)
