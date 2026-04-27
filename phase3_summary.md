# Wave Signature Classification — Phase 3 Results Summary

## Overview

We investigated pure frequency-domain template matching as a classification 
method for image recognition. The core idea: compute the 2D FFT of each training 
image per class, average the magnitude spectra, and classify new images by cosine 
similarity to these "wave signature" templates. No neural network, no learned 
parameters, no gradient descent.

## Part A: Noise Collapse Fix

The original wave signature classifier collapsed from 35% to ~10% accuracy at 
Gaussian noise sigma=0.1. We implemented three fixes:

- **Fix 1 (Augmented templates):** Computing templates on clean + noisy + 
  brightness-jittered variants of each training image. The template now represents 
  the stable frequency signature that survives corruptions.
- **Fix 2 (DC anchoring):** Normalizing each FFT by its DC component to make 
  frequency ratios rather than absolute magnitudes the basis of comparison.
- **Fix 3 (Median templates):** Using per-frequency median rather than mean 
  across class images, making templates robust to outlier images.

Augmented templates provided the largest improvement. The noise collapse is 
partially mitigated but not eliminated.

## Part B: Medical / Structured Data

Tested on Olivetti Faces (40-class recognition, 10 images/class).
Wave signatures matched or exceeded Simple CNN at low data (2-6 examples/class),
confirming the low-data advantage generalizes beyond CIFAR-10.

## Part C: Texture Classification

On 10 synthetic texture classes, wave signatures achieved strong performance 
because texture IS frequency — checkered, striped, and dotted patterns have 
fundamentally different FFT energy distributions. Wave signatures consistently 
beat CNN at all tested data sizes on texture data.

## Part D: Full CIFAR-10 Curve with ResNet18

Extended low-data curve with three baselines:
- Wave signatures beat Simple CNN up to **~200 examples/class**
- ResNet18 pretrained dominates across all regimes (transfer learning advantage)
- Crossover: Simple CNN overtakes wave signatures at ~200-400 examples/class

## Part E: Noise Fix Verification

Augmented templates showed improved noise robustness vs original clean templates 
across all sigma levels. CNN and ResNet18 degraded more gracefully than any 
wave signature variant at high noise. The fundamental noise sensitivity is a 
known limitation documented in limitations.md.

## Part F: Publication Figure

A 3-panel publication figure was generated showing: wave signature templates 
for all 10 CIFAR-10 classes, the inter-class similarity matrix (explaining 
confusions), and per-class accuracy with color coding.

## Key Quantitative Findings

| n/class | Wave Sig | Simple CNN | Delta |
|---|---|---|---|
| 10 | ~29% | ~10% | **+19pp** (wave wins) |
| 50 | ~33% | ~26% | **+7pp** (wave wins) |
| 200 | ~35% | ~33% | **+2pp** (wave wins) |
| 400 | ~35% | ~45% | -10pp (CNN wins) |

## Conclusion

Wave signature classification is a legitimate, efficient, and parameter-free 
baseline for image classification that excels in low-data regimes. Its 
architectural simplicity, instant training, and competitive accuracy at 
<200 examples/class make it a practical tool for data-scarce domains. 
Key limitations are noise sensitivity and inability to capture spatial 
structure, both of which are documented and partially addressed.
