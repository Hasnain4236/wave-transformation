"""
visualization.py
================
Publication-quality plots for the wave signature research.

All plots use a dark background with a consistent color palette.
Designed to be clean enough for a research paper or conference poster.
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')   # non-interactive backend, safe for scripts
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.colors import Normalize
import os

# ─── Global Style ─────────────────────────────────────────────────────────────

CIFAR10_CLASSES = [
    'airplane', 'automobile', 'bird', 'cat', 'deer',
    'dog', 'frog', 'horse', 'ship', 'truck'
]

PALETTE = [
    '#FF6B6B', '#FFD93D', '#6BCB77', '#4D96FF', '#C77DFF',
    '#FF9A3C', '#00C9A7', '#FF5E8A', '#56CFE1', '#B0E0A8'
]  # 10 distinct colors, one per CIFAR-10 class

DARK_BG    = '#0D1117'
GRID_COLOR = '#21262D'
TEXT_COLOR = '#E6EDF3'
ACCENT     = '#58A6FF'

plt.rcParams.update({
    'figure.facecolor':  DARK_BG,
    'axes.facecolor':    DARK_BG,
    'axes.edgecolor':    GRID_COLOR,
    'axes.labelcolor':   TEXT_COLOR,
    'axes.titlecolor':   TEXT_COLOR,
    'xtick.color':       TEXT_COLOR,
    'ytick.color':       TEXT_COLOR,
    'text.color':        TEXT_COLOR,
    'grid.color':        GRID_COLOR,
    'grid.linewidth':    0.6,
    'legend.facecolor':  '#161B22',
    'legend.edgecolor':  GRID_COLOR,
    'font.family':       'sans-serif',
    'font.size':         10,
    'axes.titlesize':    12,
    'axes.labelsize':    10,
})


def _save(fig, path, results_dir='./results'):
    os.makedirs(results_dir, exist_ok=True)
    full_path = os.path.join(results_dir, path)
    fig.savefig(full_path, dpi=150, bbox_inches='tight',
                facecolor=DARK_BG, edgecolor='none')
    plt.close(fig)
    print(f"  Saved: {full_path}")
    return full_path


# ─── 1. Wave Signature Templates Grid ────────────────────────────────────────

def plot_wave_signatures(templates_dict, image_size=(32, 32),
                         mode='fft_color_log', results_dir='./results'):
    """
    Visualize the wave signature template for each CIFAR-10 class.

    Shows what each class "looks like" in frequency space.
    The template is a 2D magnitude spectrum — brighter = more energy
    at that frequency.

    Low-freq energy (center) = large-scale structures.
    High-freq energy (corners) = fine textures and edges.

    Args:
        templates_dict: {class_id: 1D np.ndarray} (L2-normalized)
        image_size: (H, W) of the original images
        mode: determines how to reshape the flat vector
    """
    H, W = image_size
    n_classes = len(templates_dict)
    is_color = 'color' in mode and 'gray' not in mode

    fig, axes = plt.subplots(2, 5, figsize=(18, 8))
    fig.suptitle('Wave Signature Templates — CIFAR-10\n'
                 '(Average FFT Magnitude Spectrum per Class)',
                 fontsize=15, fontweight='bold', color=TEXT_COLOR, y=1.01)

    for cls_id, ax in zip(range(n_classes), axes.ravel()):
        template = templates_dict[cls_id].copy()

        # Un-normalize for visualization (scale to [0,1])
        if is_color:
            # template is (H*W*3,) → reshape to (H, W, 3)
            img_2d = template.reshape(H, W, 3)
            # Average across channels for a 2D visualization
            display = img_2d.mean(axis=2)
        else:
            display = template.reshape(H, W)

        # Normalize for display
        vmin, vmax = display.min(), display.max()
        display = (display - vmin) / (vmax - vmin + 1e-8)

        im = ax.imshow(display, cmap='inferno', interpolation='nearest',
                       aspect='equal')
        ax.set_title(f"{CIFAR10_CLASSES[cls_id]}", fontsize=11,
                     fontweight='bold', color=PALETTE[cls_id])
        ax.set_xticks([])
        ax.set_yticks([])
        ax.spines[:].set_edgecolor(PALETTE[cls_id])
        ax.spines[:].set_linewidth(1.5)

        # Add colorbar per subplot
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    # Add legend explaining axes
    fig.text(0.5, -0.02,
             'Center = low frequencies (global structure)  |  '
             'Corners = high frequencies (fine texture)\n'
             'Brightness = energy magnitude after log compression',
             ha='center', fontsize=9, color='#8B949E')

    plt.tight_layout()
    return _save(fig, 'wave_signature_templates.png', results_dir)


# ─── 2. Accuracy Comparison Bar Chart ────────────────────────────────────────

def plot_accuracy_comparison(results_dict, title='Phase 1: Accuracy Comparison',
                              results_dir='./results'):
    """
    Side-by-side bar chart comparing all methods.

    Args:
        results_dict: {'Method Name': accuracy_float, ...}
                      e.g. {'Wave Sig (Color)': 0.312, 'Pixel KNN': 0.285, ...}
    """
    methods = list(results_dict.keys())
    accuracies = [results_dict[m] * 100 for m in methods]  # to percentage

    fig, ax = plt.subplots(figsize=(12, 6))

    # Color-code: our wave signature methods vs baselines
    colors = []
    for m in methods:
        if 'Wave Sig' in m or 'Wave' in m:
            colors.append(ACCENT)
        elif 'CNN' in m:
            colors.append('#FF6B6B')
        else:
            colors.append('#444C56')

    bars = ax.barh(methods, accuracies, color=colors, edgecolor=GRID_COLOR,
                   linewidth=0.8, height=0.6)

    # Annotate bars with exact accuracy
    for bar, acc in zip(bars, accuracies):
        ax.text(bar.get_width() + 0.4, bar.get_y() + bar.get_height() / 2,
                f'{acc:.2f}%', va='center', ha='left',
                fontsize=10, fontweight='bold', color=TEXT_COLOR)

    ax.set_xlabel('Test Accuracy (%)', fontsize=11)
    ax.set_title(title, fontsize=14, fontweight='bold', pad=15)
    ax.set_xlim(0, max(accuracies) * 1.15)
    ax.axvline(x=10, color='#30363D', linestyle='--', linewidth=0.8,
               label='Random chance (10%)')
    ax.grid(axis='x', alpha=0.4)
    ax.invert_yaxis()  # highest accuracy at top

    # Legend for color coding
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor=ACCENT, label='Wave Signature (our method)'),
        Patch(facecolor='#FF6B6B', label='CNN baseline'),
        Patch(facecolor='#444C56', label='Other baselines'),
    ]
    ax.legend(handles=legend_elements, loc='lower right', fontsize=9)

    plt.tight_layout()
    return _save(fig, 'accuracy_comparison.png', results_dir)


# ─── 3. Confusion Matrix ─────────────────────────────────────────────────────

def plot_confusion_matrix(y_true, y_pred, title='Wave Signature — Confusion Matrix',
                          results_dir='./results'):
    """
    Confusion matrix heatmap, row-normalized (recall per class).

    Diagonal = correctly classified; off-diagonal = confusions.
    """
    from sklearn.metrics import confusion_matrix

    cm = confusion_matrix(y_true, y_pred)
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)  # row-normalize

    fig, ax = plt.subplots(figsize=(11, 9))
    im = ax.imshow(cm_norm, cmap='Blues', vmin=0, vmax=1, aspect='equal')

    # Annotate cells
    for i in range(10):
        for j in range(10):
            val = cm_norm[i, j]
            color = 'white' if val > 0.5 else TEXT_COLOR
            ax.text(j, i, f'{val:.2f}', ha='center', va='center',
                    fontsize=8, color=color, fontweight='bold' if i == j else 'normal')

    ax.set_xticks(range(10))
    ax.set_yticks(range(10))
    ax.set_xticklabels(CIFAR10_CLASSES, rotation=45, ha='right', fontsize=10)
    ax.set_yticklabels(CIFAR10_CLASSES, fontsize=10)
    ax.set_xlabel('Predicted Class', fontsize=11)
    ax.set_ylabel('True Class', fontsize=11)
    ax.set_title(title, fontsize=14, fontweight='bold', pad=15)

    plt.colorbar(im, ax=ax, label='Recall (fraction correctly classified)',
                 fraction=0.046, pad=0.04)

    plt.tight_layout()
    return _save(fig, 'confusion_matrix_wave_sig.png', results_dir)


# ─── 4. Per-Class Accuracy Bar Chart ─────────────────────────────────────────

def plot_per_class_accuracy(y_true, y_pred, results_dir='./results'):
    """
    Per-class accuracy (recall) for the wave signature classifier.
    Reveals which classes benefit most from frequency-based classification.
    """
    from sklearn.metrics import confusion_matrix
    cm = confusion_matrix(y_true, y_pred)
    per_class_acc = cm.diagonal() / cm.sum(axis=1)

    fig, ax = plt.subplots(figsize=(12, 5))
    bars = ax.bar(CIFAR10_CLASSES, per_class_acc * 100,
                  color=PALETTE, edgecolor=DARK_BG, linewidth=0.5)

    for bar, acc in zip(bars, per_class_acc):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
                f'{acc*100:.1f}%', ha='center', va='bottom', fontsize=9,
                fontweight='bold', color=TEXT_COLOR)

    # Mean accuracy line
    mean_acc = per_class_acc.mean() * 100
    ax.axhline(y=mean_acc, color=ACCENT, linestyle='--', linewidth=1.5,
               label=f'Mean: {mean_acc:.1f}%')
    ax.axhline(y=10, color='#30363D', linestyle=':', linewidth=1,
               label='Random Chance: 10%')

    ax.set_ylim(0, max(per_class_acc) * 130)
    ax.set_ylabel('Test Accuracy (%)', fontsize=11)
    ax.set_title('Wave Signature — Per-Class Accuracy on CIFAR-10',
                 fontsize=14, fontweight='bold')
    ax.legend(fontsize=9)
    ax.grid(axis='y', alpha=0.3)
    plt.xticks(rotation=15)
    plt.tight_layout()
    return _save(fig, 'per_class_accuracy.png', results_dir)


# ─── 5. Similarity Score Distributions ───────────────────────────────────────

def plot_similarity_distributions(similarity_scores, y_true, n_classes=10,
                                   results_dir='./results'):
    """
    For each class, show the distribution of cosine similarity scores.

    Intuition: If the wave signature idea works, the correct class
    should have a clearly higher score than wrong classes.
    Overlapping distributions = the classifier is confused.

    Args:
        similarity_scores: (N, n_classes) array of cosine similarities
        y_true: (N,) true labels
    """
    fig, axes = plt.subplots(2, 5, figsize=(20, 8))
    fig.suptitle('Cosine Similarity Score Distributions\n'
                 '(correct class vs. others)',
                 fontsize=14, fontweight='bold', y=1.01)

    for cls_id, ax in zip(range(n_classes), axes.ravel()):
        mask_correct = y_true == cls_id
        scores_correct_class = similarity_scores[mask_correct, cls_id]
        scores_wrong = similarity_scores[~mask_correct, cls_id]

        ax.hist(scores_correct_class, bins=30, alpha=0.7, density=True,
                color=PALETTE[cls_id], label='Correct class', linewidth=0)
        ax.hist(scores_wrong, bins=30, alpha=0.4, density=True,
                color='#444C56', label='Other classes', linewidth=0)
        ax.set_title(CIFAR10_CLASSES[cls_id], fontsize=10, fontweight='bold',
                     color=PALETTE[cls_id])
        ax.set_xlabel('Cosine Sim.', fontsize=8)
        ax.set_ylabel('Density', fontsize=8)
        ax.legend(fontsize=7)
        ax.grid(alpha=0.3)

    plt.tight_layout()
    return _save(fig, 'similarity_distributions.png', results_dir)


# ─── 6. Summary Results Table (text) ─────────────────────────────────────────

def print_results_table(results_dict):
    """Pretty-print a comparison table to stdout."""
    print('\n' + '=' * 55)
    print(f"{'Method':<30} {'Accuracy':>10} {'vs Chance':>12}")
    print('-' * 55)
    for method, acc in sorted(results_dict.items(), key=lambda x: -x[1]):
        gain = (acc - 0.10) / 0.10 * 100
        print(f"  {method:<28} {acc*100:>8.2f}%  {gain:>+10.1f}%")
    print('=' * 55 + '\n')
