You are an expert deep learning researcher and engineer helping me build and validate a novel image classification idea from scratch.

## My Core Idea: Wave Signature Classification

The hypothesis is that every image class has a unique "wave signature" — a consistent pattern in the frequency domain (FFT space) that can be used for classification WITHOUT a traditional CNN or pixel-based learning.

Instead of learning weights on pixels, we:
1. Compute the 2D FFT of each image (per color channel)
2. Average the FFT magnitudes across all training images of each class → this becomes the "wave signature template" for that class
3. Classify new images by computing cosine similarity between their FFT and each class template
4. The closest template = predicted class

This is fundamentally different from:
- Standard CNNs (which learn pixel weights)
- FFT preprocessing into CNN (FFT as input feature, still uses CNN)
- Template matching on pixels

We are doing PURE FREQUENCY DOMAIN TEMPLATE MATCHING with no neural network at all.

---

## What I Want You To Build

### Phase 1 — Baseline Validation on Real Data
- Load CIFAR-10 (real dataset, not synthetic)
- Implement wave signature template matching (grayscale + color variants)
- Implement comparison baselines: Pixel KNN, FFT+KNN, FFT+SVM, simple CNN
- Report accuracy for all methods side by side
- Plot wave signature templates for all 10 classes (visualize what each class "looks like" in frequency space)
- Plot confusion matrix for wave signature method

### Phase 2 — Understand Where It Fails
- Find which classes the wave signature confuses most
- Visualize why — do their FFT templates look similar?
- Test: does adding phase information (not just magnitude) help?
- Test: does using log(FFT) vs raw FFT magnitude matter?
- Test: does weighting certain frequency bands more than others help?

### Phase 3 — Improve The Idea
- Weighted wave signature: instead of simple average, weight frequencies by how discriminative they are across classes (like a frequency-domain LDA)
- Per-region FFT: divide image into quadrants, compute FFT per quadrant, concatenate signatures (adds spatial info back)
- Multi-scale: compute FFT at different resolutions and combine signatures
- Learned similarity: keep the FFT templates fixed but learn a weighted cosine similarity metric on top
- Test each improvement and report accuracy gain

### Phase 4 — Test On Domain-Specific Data
- Run on a medical imaging dataset (chest X-ray or similar) where texture/frequency matters more than shape
- Run on a texture classification dataset (DTD — Describable Textures Dataset)
- Compare wave signature vs CNN on LOW DATA regime (only 10, 50, 100 examples per class) — hypothesis: wave signatures need less data

### Phase 5 — Analysis and Writeup
- Plot: accuracy vs training data size (wave sig vs CNN) — does wave sig win with less data?
- Plot: robustness to noise — add Gaussian noise to test images, compare degradation curves
- Plot: robustness to brightness/contrast changes
- Write a clean summary of findings: where wave signature wins, where it loses, why

---

## Technical Requirements

- Python 3, PyTorch or TensorFlow, NumPy, scikit-learn, matplotlib
- All plots should be clean, dark background, publication-quality
- Every experiment should print exact accuracy numbers
- Save all results to a results/ folder
- Code should be modular — separate files for: data loading, feature extraction, classification, visualization
- Add comments explaining the intuition behind each step, not just what the code does

---

## Key Questions I Want Answered By The End

1. What accuracy does pure wave signature matching achieve on real CIFAR-10?
2. Does it beat pixel KNN baseline?
3. Does it beat a simple CNN on low-data regime (< 100 examples per class)?
4. Which classes benefit most from frequency-based classification?
5. Does color FFT significantly outperform grayscale FFT?
6. Is there a frequency band (low/mid/high) that carries most of the class information?
7. How robust is it to image corruption vs CNN?

---

## Important Context

- This is a research exploration, not production code
- Be honest about results — if the idea doesn't work well, say so clearly and explain why
- If you see a way to improve the core idea that I haven't mentioned, suggest it and implement it
- The goal is to understand the idea deeply, validate it rigorously, and find its strengths and limitations
- Final output should be clean enough to form the basis of a research paper if results are promising

Start with Phase 1. Show me the results before moving to Phase 2.
Phase 2 — Deep Analysis and Targeted Improvements

## Part A — Understand The Failures First

1. Show me the confusion matrix in detail — which 3 class pairs 
   confuse each other the most?

2. For the most-confused pairs, plot their wave signature templates 
   side by side. Do they actually look similar in FFT space? 
   This tells us if the problem is the idea itself or the 
   similarity metric.

3. Plot per-class accuracy bar chart — which classes does wave 
   signature classify well and which does it fail on? 
   Hypothesis: ship and airplane will be high (distinct textures), 
   cat/dog/deer will be low (similar fine textures).

## Part B — Frequency Band Analysis (Critical Experiment)

This is the most important experiment in Phase 2.

Split the FFT into 3 bands:
- Low frequencies (center region, radius 0-5): overall shape/color
- Mid frequencies (radius 5-10): edges, coarse texture  
- High frequencies (radius 10+): fine detail, noise

Test wave signature using ONLY each band separately.
Report accuracy for: low-only, mid-only, high-only, all combined.

This tells us WHERE in frequency space the class information lives.
If mid-frequencies dominate — we should weight them more.

## Part C — Weighted Wave Signature (Your Main Improvement)

Instead of plain cosine similarity on the full FFT, weight each 
frequency component by how discriminative it is across classes.

Implementation:
- For each frequency position (fx, fy), compute variance of 
  template values across all 10 classes
- High variance = this frequency distinguishes classes well
- Low variance = this frequency looks the same for all classes (useless)
- Multiply FFT by these discriminability weights before cosine similarity

This is frequency-domain Fisher scoring. No neural network, 
still pure math, but smarter similarity.

Report: weighted accuracy vs unweighted accuracy.

## Part D — Low Data Regime Test (The Real Opportunity)

This is the experiment that could make this publishable.

Train both wave signature and a simple CNN on:
- 10 examples per class (100 total)
- 25 examples per class
- 50 examples per class  
- 100 examples per class
- 200 examples per class
- 400 examples per class (current)
- 1000 examples per class
- 5000 examples per class (full)

Plot accuracy curves for both on the same graph.

Hypothesis: wave signature will be competitive or better 
at very low data (10-50 per class) because templates form 
quickly and don't overfit. CNN needs more data to converge.

If wave signature beats CNN at low data — that is the 
publishable finding. Medical imaging, rare disease detection, 
satellite imagery — all suffer from low labeled data. 
A zero-parameter method that works with 10 examples per class 
is genuinely useful.

## Part E — Noise Robustness Test

Add Gaussian noise at levels sigma = 0.1, 0.3, 0.5, 0.7, 1.0 
to test images only (training data stays clean).

Plot accuracy degradation curve: wave signature vs CNN vs pixel KNN.

Hypothesis: wave signature degrades more gracefully because 
noise lives in high frequencies and templates average it out.

Report all results. Show plots. Be honest about what works and 
what doesn't.
# Wave Signature Classification — Phase 3
# Goal: Fix weaknesses, expand domains, prepare for publication

## Context From Phase 2
- Wave signature beats CNN at ≤200 examples/class on CIFAR-10
- Collapses to random chance at Gaussian noise sigma=0.1
- Weighted signatures hurt at low data (noisy discriminability estimates)
- No single frequency band dominates — information is distributed
- Best classes: frog 64.5%, ship 57% (distinct texture/color)
- Worst classes: bird 18%, airplane 21.5% (similar frequency profiles)

## Phase 3 Goals
1. Fix the noise collapse (critical weakness)
2. Test on domain-specific datasets (medical + texture)
3. Find the real crossover point with full CIFAR-10 data
4. Prepare clean publishable results

---

## Part A — Fix Noise Collapse (Most Important)

The wave signature collapses to 10% at sigma=0.1 because
test noise floods the FFT and shifts it away from clean templates.

### Fix 1: Noise-Augmented Template Construction
During template building, for each training image compute FFT
not just on the clean image but on N augmented versions:
- Original image
- + Gaussian noise sigma=0.1
- + Gaussian noise sigma=0.2
- + Gaussian noise sigma=0.3
- Brightness jitter ±20%
- Contrast jitter ±20%

Average ALL these FFTs together into the class template.
The template now represents the "stable" frequency signature
that survives these corruptions.

Test: run noise robustness experiment again with augmented templates.
Plot the new degradation curve vs old curve vs CNN on same graph.
Did the collapse fix?

### Fix 2: Low-Frequency Anchoring
Before cosine similarity, normalize each FFT by its DC component
(the very center of the shifted FFT — overall energy).
This makes comparison relative rather than absolute.
Test if this helps noise robustness.

### Fix 3: Robust Template via Median (not Mean)
Instead of averaging FFTs across class, take the per-pixel MEDIAN.
Median is more robust to outliers than mean.
Compare: mean template vs median template accuracy, clean and noisy.

Report all three fixes. Keep whichever works best.

---

## Part B — Medical Imaging Test (Critical For Publication)

Download one of these (check which is available):
- COVID-19 chest X-ray dataset (Kaggle: covid-chest-xray)  
- Chest X-ray Pneumonia dataset (Kaggle: chest-xray-pneumonia)
- If neither available: use sklearn digits or fetch_olivetti_faces
  as a fallback (still real structured data, not synthetic)

Run the FULL low-data experiment:
- 5, 10, 25, 50, 100, 200 examples per class
- Wave signature (best variant from Part A) vs Simple CNN vs ResNet18 pretrained

Medical images hypothesis:
- X-rays have strong, consistent frequency signatures per pathology
- Wave signature should dominate at low data even more than CIFAR-10
- Radiologists work with limited labeled data in rare disease settings

Plot: same low-data curve as Phase 2 Part D but for medical data.
This is the figure that makes the paper.

---

## Part C — Texture Dataset Test

Download DTD (Describable Textures Dataset) or use a subset.
If not downloadable, generate a controlled texture dataset:
10 texture classes (striped, dotted, checkered, woven, etc.)
using PIL/numpy — make it realistic, not pure sine waves.

Run wave signature vs CNN on texture classification.
Hypothesis: texture IS frequency. Wave signature should win here
even at higher data regimes, not just low data.

Test at: 50, 100, 200, 500 examples per class.
Report per-class accuracy — which textures does wave sig nail?

---

## Part D — Full CIFAR-10 Low Data Curve

Extend the low data experiment to full scale:
- 10, 25, 50, 100, 200, 400, 1000, 2500, 5000 examples/class
- Wave signature vs Simple CNN vs ResNet18 (pretrained, fine-tuned)

This finds the EXACT crossover point with proper baselines.
ResNet18 pretrained is the real baseline reviewers care about.

Mark the crossover point clearly on the plot.
Label it: "Wave Sig wins to the left of this line"

---

## Part E — The Noise Fix Verification

After implementing fixes from Part A, run this clean experiment:

Training: clean images only
Test: images with Gaussian noise sigma = 0, 0.05, 0.1, 0.2, 0.3, 0.5

Compare 4 lines on one plot:
1. Wave Sig (original — clean templates)
2. Wave Sig (augmented templates — your fix)
3. Simple CNN
4. ResNet18 pretrained

If augmented templates survive noise better than original — 
you've addressed the main weakness.

---

## Part F — Frequency Signature Visualization (For The Paper)

Create a clean, publication-quality figure showing:

Left panel: 10 CIFAR-10 class wave signature templates (color FFT)
             arranged in a 2x5 grid, clearly labeled
             
Middle panel: Similarity matrix — how similar is each class template
              to every other class? (10x10 heatmap)
              High similarity = these classes will be confused
              
Right panel: Per-class accuracy bar chart sorted best to worst
             With color coding: green=good, red=poor

This 3-panel figure = Figure 1 of your paper.

---

## Part G — Honest Limitations Section

At the end, Claude Code must write a clear limitations.md file:

1. What datasets/domains wave signature clearly wins on
2. What datasets/domains it fails on and why
3. The noise problem — solved or partially solved?
4. Computational cost comparison (wave sig is faster — quantify this)
5. What would need to be true for this to beat ResNet generally

Be brutally honest. A paper with honest limitations is publishable.
A paper that hides weaknesses gets rejected.

---

## Deliverables

After Phase 3, I need:

results/
├── part_a_noise_fix_comparison.png
├── part_b_medical_low_data.png  
├── part_c_texture_results.png
├── part_d_full_cifar_curve.png
├── part_e_noise_verification.png
├── part_f_paper_figure1.png
├── phase3_all_numbers.json
└── limitations.md

phase3_summary.md — one page, clean prose summary of all findings,
written as if it were the results section of a paper.

---

## Important Instructions

- Use the best wave signature variant found in Phase 2 (Color, Log)
- Apply noise-augmented templates everywhere from Part A onwards
- Every number must be real — no synthetic data except Part C if needed
- If a download fails, say so clearly and use best available fallback
- Code must be clean, modular, commented
- Print accuracy numbers as you go — don't wait until the end

Start with Part A. Show me the noise fix results before continuing.
Final experiment — the paper's main result:

Dataset: Use Olivetti Faces (already downloaded, works)
Extend the experiment fully:
- Test at n = 1, 2, 3, 4, 5, 6, 7, 8 examples per class
- Compare: Wave Sig vs CNN vs ResNet18 pretrained (fine-tuned)
- Also compare vs: 1-nearest-neighbor on raw pixels (classic baseline)
- Also compare vs: 1-nearest-neighbor on FFT features

This is a 40-class recognition problem at 1-8 shots.
This is literally a few-shot learning experiment.

Plot all 4 methods on one curve.
Find the exact point where ResNet18 catches up to wave signature.

Also: run the same experiment on the texture dataset from Part C.
At what n does CNN finally catch wave signature?
What about ResNet18 fine-tuned on textures?

Report everything.