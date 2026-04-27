"""
data_loader.py
==============
Handles loading and preprocessing of CIFAR-10 dataset.

Intuition: We load raw pixel data and normalize it to [0, 1].
           For our wave signature approach, we do NOT augment or transform
           the data in complex ways — we want the raw frequency signature.
"""

import numpy as np
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, Subset
import torch

# CIFAR-10 class names in order
CIFAR10_CLASSES = [
    'airplane', 'automobile', 'bird', 'cat', 'deer',
    'dog', 'frog', 'horse', 'ship', 'truck'
]

def load_cifar10(data_dir='./data', train=True, as_numpy=True):
    """
    Load CIFAR-10 dataset.

    Args:
        data_dir: where to cache the dataset
        train: if True, load training split; else test split
        as_numpy: if True, return (images, labels) as numpy arrays;
                  images will be shape (N, 32, 32, 3) with values in [0, 1]

    Returns:
        images: np.ndarray of shape (N, 32, 32, 3), dtype float32, range [0,1]
        labels: np.ndarray of shape (N,), dtype int
    """
    # Minimal transform: just convert to tensor (C, H, W), values [0,1]
    transform = transforms.ToTensor()
    dataset = datasets.CIFAR10(root=data_dir, train=train, download=True,
                               transform=transform)

    if as_numpy:
        # Stack all images into a single numpy array (N, 3, 32, 32) → (N, 32, 32, 3)
        loader = DataLoader(dataset, batch_size=len(dataset), shuffle=False, num_workers=0)
        images, labels = next(iter(loader))
        images = images.numpy().transpose(0, 2, 3, 1)  # (N, H, W, C)
        labels = labels.numpy()
        return images, labels
    return dataset


def get_low_data_subset(images, labels, n_per_class=100, seed=42, n_classes=10):
    """
    Create a low-data subset: exactly n_per_class examples per class.

    Intuition: The wave signature hypothesis is that it learns efficient
               class representations from very few examples.
               This lets us compare sample efficiency vs CNNs.

    Args:
        images: (N, H, W, C) float32 numpy array
        labels: (N,) int numpy array
        n_per_class: number of training examples per class
        seed: random seed for reproducibility
        n_classes: number of classes

    Returns:
        sub_images, sub_labels: subsetted arrays
    """
    rng = np.random.default_rng(seed)
    indices = []
    for cls in range(n_classes):
        cls_idx = np.where(labels == cls)[0]
        chosen = rng.choice(cls_idx, size=min(n_per_class, len(cls_idx)), replace=False)
        indices.append(chosen)
    indices = np.concatenate(indices)
    rng.shuffle(indices)
    return images[indices], labels[indices]


def split_by_class(images, labels, n_classes=10):
    """
    Group images by their class label.

    Returns:
        dict: {class_id: np.ndarray of shape (n_k, H, W, C)}
    """
    grouped = {}
    for cls in range(n_classes):
        mask = labels == cls
        grouped[cls] = images[mask]
    return grouped


if __name__ == '__main__':
    print("Loading CIFAR-10 training set...")
    train_images, train_labels = load_cifar10(train=True)
    test_images, test_labels = load_cifar10(train=False)
    print(f"  Train: {train_images.shape}, labels: {train_labels.shape}")
    print(f"  Test:  {test_images.shape},  labels: {test_labels.shape}")
    print(f"  Pixel range: [{train_images.min():.3f}, {train_images.max():.3f}]")
    print("Done.")
