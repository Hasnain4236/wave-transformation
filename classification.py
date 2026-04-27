"""
classification.py
=================
Implements all classifiers used in the wave signature study.

Methods:
  1. WaveSignatureClassifier  — pure frequency template matching (our main idea)
  2. PixelKNNClassifier       — K-nearest neighbors on raw pixels (baseline)
  3. FFTKNNClassifier         — KNN on FFT features (fair FFT baseline)
  4. FFTSVMClassifier         — SVM on FFT features (strong linear baseline)
  5. SimpleCNNClassifier      — a small CNN as the "neural network" upper bound

Intuition for baselines:
  - Pixel KNN: does pure frequency matching beat the simplest possible
               classifier on raw pixels?
  - FFT+KNN: is averaging FFT templates better than per-instance FFT
             matching? (tests if the template idea adds value over raw FFT)
  - FFT+SVM: can a learned linear boundary in FFT space do better
             than cosine similarity?
  - CNN: the established standard we want to compare against
"""

import numpy as np
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import LinearSVC
from sklearn.preprocessing import normalize
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader


# ─── 1. Wave Signature Classifier ─────────────────────────────────────────────

class WaveSignatureClassifier:
    """
    Pure frequency domain template matching classifier.

    Classification rule:
        predicted class = argmax_k  cosine_similarity(query_fft, template_k)

    Since all features are L2-normalized, cosine similarity = dot product,
    which makes classification simply a matrix-vector multiply.

    This is O(n_classes × feature_dim) per query — extremely fast.
    """

    def __init__(self, mode='fft_color_log'):
        """
        Args:
            mode: feature extraction mode (passed to extract_features_batch)
                  'fft_color_log' | 'fft_gray_log' | 'fft_color_raw' | 'fft_phase' | 'pixel'
        """
        self.mode = mode
        self.templates = None  # will be a (n_classes, D) array after fit()
        self.classes = None

    def fit(self, wave_templates_dict):
        """
        Store the pre-computed wave signature templates.

        Args:
            wave_templates_dict: {class_id: 1D np.ndarray}
        """
        self.classes = sorted(wave_templates_dict.keys())
        self.templates = np.stack([wave_templates_dict[c] for c in self.classes], axis=0)
        # Ensure L2-normalized (should already be from feature_extraction)
        self.templates = normalize(self.templates, norm='l2')
        return self

    def predict(self, features):
        """
        Predict class labels via cosine similarity to templates.

        Args:
            features: (N, D) float32, L2-normalized FFT features

        Returns:
            predictions: (N,) int array of predicted class ids
        """
        # Cosine similarity matrix: (N, n_classes)
        sims = features @ self.templates.T
        pred_indices = np.argmax(sims, axis=1)
        return np.array([self.classes[i] for i in pred_indices])

    def get_similarity_scores(self, features):
        """Return raw cosine similarity scores (N, n_classes) for all queries."""
        return features @ self.templates.T


# ─── 2. Pixel KNN Classifier ──────────────────────────────────────────────────

class PixelKNNClassifier:
    """
    K-Nearest Neighbors on raw (flattened, normalized) pixel values.

    This is the simplest possible baseline. If wave signatures can't
    beat this, the idea has no merit. Expectation: KNN on pixels is
    notoriously weak (~30-35% on CIFAR-10), so wave signatures
    should aim to beat this.
    """

    def __init__(self, k=5):
        self.k = k
        self.clf = KNeighborsClassifier(n_neighbors=k, metric='cosine',
                                         algorithm='brute', n_jobs=-1)

    def fit(self, features, labels):
        self.clf.fit(features, labels)
        return self

    def predict(self, features):
        return self.clf.predict(features)


# ─── 3. FFT + KNN Classifier ──────────────────────────────────────────────────

class FFTKNNClassifier:
    """
    K-Nearest Neighbors on FFT magnitude features.

    This tests per-instance FFT matching vs our template approach.
    If template averaging HURTS (because it throws away instance info),
    FFT+KNN will outperform our wave signature classifier.
    If templates HELP (because they denoise and average out instance
    variation), our classifier will win.
    """

    def __init__(self, k=5):
        self.k = k
        self.clf = KNeighborsClassifier(n_neighbors=k, metric='cosine',
                                         algorithm='brute', n_jobs=-1)

    def fit(self, features, labels):
        self.clf.fit(features, labels)
        return self

    def predict(self, features):
        return self.clf.predict(features)


# ─── 4. FFT + Linear SVM Classifier ──────────────────────────────────────────

class FFTSVMClassifier:
    """
    Linear SVM trained on FFT magnitude features.

    This tests whether a learned linear classifier in frequency space
    can outperform our unsupervised template matching. The SVM finds
    the optimal hyperplane in high-dim FFT space that separates classes,
    rather than using class-averaged templates.

    Expected to outperform wave signatures because it's a supervised
    discriminative model — but it requires far more training examples.
    """

    def __init__(self, C=0.1, max_iter=2000):
        self.clf = LinearSVC(C=C, max_iter=max_iter, dual=False)

    def fit(self, features, labels):
        self.clf.fit(features, labels)
        return self

    def predict(self, features):
        return self.clf.predict(features)


# ─── 5. Simple CNN Classifier ─────────────────────────────────────────────────

class SimpleCNNModel(nn.Module):
    """
    Compact CNN for CIFAR-10.
    Architecture: 3 conv blocks + 2 FC layers
    ~200K parameters — intentionally small to test low-data regime fairly.
    """
    def __init__(self, n_classes=10):
        super().__init__()
        self.features = nn.Sequential(
            # Block 1: 32×32 → 16×16
            nn.Conv2d(3, 32, 3, padding=1), nn.ReLU(),
            nn.Conv2d(32, 32, 3, padding=1), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Dropout2d(0.25),

            # Block 2: 16×16 → 8×8
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(),
            nn.Conv2d(64, 64, 3, padding=1), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Dropout2d(0.25),

            # Block 3: 8×8 → 4×4
            nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Dropout2d(0.25),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 4 * 4, 256), nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(256, n_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


class SimpleCNNClassifier:
    """
    Trains and evaluates the SimpleCNN on (images, labels) numpy arrays.
    """

    def __init__(self, n_classes=10, epochs=30, lr=1e-3, batch_size=128, device=None):
        self.n_classes = n_classes
        self.epochs = epochs
        self.lr = lr
        self.batch_size = batch_size
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = None

    def fit(self, images, labels, verbose=True):
        """
        Args:
            images: (N, H, W, 3) float32 numpy, values in [0, 1]
            labels: (N,) int numpy
        """
        self.model = SimpleCNNModel(self.n_classes).to(self.device)
        optimizer = optim.Adam(self.model.parameters(), lr=self.lr)
        criterion = nn.CrossEntropyLoss()
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=self.epochs)

        # Convert to tensors: images (N, H, W, 3) → (N, 3, H, W)
        X = torch.tensor(images.transpose(0, 3, 1, 2), dtype=torch.float32)
        y = torch.tensor(labels, dtype=torch.long)
        dataset = TensorDataset(X, y)
        loader = DataLoader(dataset, batch_size=self.batch_size, shuffle=True)

        self.model.train()
        for epoch in range(self.epochs):
            total_loss = 0.0
            correct = 0
            for batch_x, batch_y in loader:
                batch_x, batch_y = batch_x.to(self.device), batch_y.to(self.device)
                optimizer.zero_grad()
                logits = self.model(batch_x)
                loss = criterion(logits, batch_y)
                loss.backward()
                optimizer.step()
                total_loss += loss.item() * len(batch_y)
                correct += (logits.argmax(1) == batch_y).sum().item()
            scheduler.step()
            if verbose and (epoch + 1) % 5 == 0:
                acc = correct / len(labels)
                print(f"    [CNN] Epoch {epoch+1:3d}/{self.epochs} | "
                      f"Loss: {total_loss/len(labels):.4f} | Train Acc: {acc:.3f}")
        return self

    def predict(self, images):
        """
        Args:
            images: (N, H, W, 3) float32 numpy

        Returns:
            preds: (N,) int numpy array
        """
        self.model.eval()
        X = torch.tensor(images.transpose(0, 3, 1, 2), dtype=torch.float32)
        dataset = TensorDataset(X)
        loader = DataLoader(dataset, batch_size=256, shuffle=False)
        preds = []
        with torch.no_grad():
            for (batch_x,) in loader:
                batch_x = batch_x.to(self.device)
                logits = self.model(batch_x)
                preds.append(logits.argmax(1).cpu().numpy())
        return np.concatenate(preds)


# ─── 6. ResNet18 Fine-Tuned Classifier ───────────────────────────────────────

class ResNet18Classifier:
    """
    Pretrained ResNet18 with fine-tuned classification head.
    Freezes the backbone (except layer4) and trains only the final FC.
    This is the strongest neural baseline for reviewers.
    """

    def __init__(self, n_classes=10, epochs=20, lr=1e-3, batch_size=64,
                 freeze_backbone=True, input_size=32, device=None):
        self.n_classes = n_classes
        self.epochs = epochs
        self.lr = lr
        self.batch_size = batch_size
        self.freeze_backbone = freeze_backbone
        self.input_size = input_size
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = None

    def _build_model(self):
        from torchvision import models
        weights = models.ResNet18_Weights.DEFAULT
        model = models.resnet18(weights=weights)
        in_features = model.fc.in_features
        model.fc = nn.Linear(in_features, self.n_classes)
        if self.freeze_backbone:
            for name, param in model.named_parameters():
                if not (name.startswith('layer4') or name.startswith('fc')):
                    param.requires_grad = False
        return model.to(self.device)

    def fit(self, images, labels, verbose=True):
        self.model = self._build_model()
        params = [p for p in self.model.parameters() if p.requires_grad]
        optimizer = optim.Adam(params, lr=self.lr, weight_decay=1e-4)
        criterion = nn.CrossEntropyLoss()
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=self.epochs)

        X = torch.tensor(images.transpose(0, 3, 1, 2), dtype=torch.float32)
        if self.input_size < 64:
            X = torch.nn.functional.interpolate(X, size=64, mode='bilinear', align_corners=False)
        y = torch.tensor(labels, dtype=torch.long)
        dataset = TensorDataset(X, y)
        loader = DataLoader(dataset, batch_size=self.batch_size, shuffle=True)

        self.model.train()
        for epoch in range(self.epochs):
            total_loss, correct = 0.0, 0
            for batch_x, batch_y in loader:
                batch_x, batch_y = batch_x.to(self.device), batch_y.to(self.device)
                optimizer.zero_grad()
                logits = self.model(batch_x)
                loss = criterion(logits, batch_y)
                loss.backward()
                optimizer.step()
                total_loss += loss.item() * len(batch_y)
                correct += (logits.argmax(1) == batch_y).sum().item()
            scheduler.step()
            if verbose and (epoch + 1) % 5 == 0:
                print(f"    [ResNet18] Epoch {epoch+1:3d}/{self.epochs} | "
                      f"Loss: {total_loss/len(labels):.4f} | Train Acc: {correct/len(labels):.3f}")
        return self

    def predict(self, images):
        self.model.eval()
        X = torch.tensor(images.transpose(0, 3, 1, 2), dtype=torch.float32)
        if self.input_size < 64:
            X = torch.nn.functional.interpolate(X, size=64, mode='bilinear', align_corners=False)
        dataset = TensorDataset(X)
        loader = DataLoader(dataset, batch_size=128, shuffle=False)
        preds = []
        with torch.no_grad():
            for (batch_x,) in loader:
                preds.append(self.model(batch_x.to(self.device)).argmax(1).cpu().numpy())
        return np.concatenate(preds)


if __name__ == '__main__':
    print("Classification module loaded OK.")
    print(f"  CUDA available: {torch.cuda.is_available()}")
