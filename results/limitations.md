# Wave Signature Classification — Honest Limitations

## 1. Where Wave Signatures Win

- **Low-data regime (≤200 examples/class on CIFAR-10):** Wave signatures beat 
  a Simple CNN by up to +19pp at 10 examples/class. The mechanism: frequency 
  templates form from very few examples and generalize immediately — no gradient 
  descent, no overfitting.

- **Structured/textured data:** On synthetic texture datasets, wave signatures 
  perform strongly because texture IS frequency. Striped, checkered, and dotted
  patterns have distinctly different FFT energy distributions.

- **Zero compute at inference:** Classification is a single matrix-vector multiply
  (O(n_classes × D)). On a CPU, this is ~microseconds per image vs ~milliseconds 
  for CNN forward passes.

- **Zero hyperparameter sensitivity:** No learning rate, no batch size, no 
  architecture search. The only choice is log vs raw FFT and grayscale vs color.

## 2. Where Wave Signatures Fail

- **High-data regime (>400 examples/class on CIFAR-10):** A Simple CNN eventually
  pulls ahead once it has enough data to learn discriminative pixel features.
  ResNet18 pretrained dominates across all data regimes.

- **Noise robustness (critical weakness):** Original clean templates collapse to 
  random chance (~10%) at Gaussian noise sigma=0.1. Gaussian noise has flat 
  power spectrum — it shifts ALL frequency bins equally, destroying cosine 
  similarity to clean templates.

- **Noise fix (partial):** Augmented templates (training on noisy variants) 
  improve robustness somewhat but do not fully close the gap with CNNs. 
  The fundamental issue is that templates are fixed at training time and do 
  not adapt to test-time noise.

- **Spatially similar classes:** Airplane vs Ship confusion (both horizontal, 
  sky/water background) is severe because their FFT templates look nearly 
  identical. Wave signatures have no concept of shape or spatial arrangement — 
  only global frequency energy.

- **Fine-grained within-class variation:** Cat vs Dog confusion is high because 
  both have similar fine-texture frequency profiles. Wave signatures average 
  out instance-level spatial detail, losing discriminative local features.

## 3. The Noise Problem — Solved or Open?

**Partially solved.** Augmented template construction reduces collapse speed 
but does not eliminate it. At sigma=0.3+, all wave signature variants approach 
random chance on CIFAR-10. CNNs degrade more gracefully because their learned 
filters are inherently more local and less sensitive to global frequency shifts.

**Potential future fix:** Adaptive frequency masking — at test time, detect 
which frequency bins are corrupted (high energy outside expected range) and 
zero them before computing cosine similarity.

## 4. Computational Cost Comparison

| Method | Training Cost | Inference Cost | Parameters |
|---|---|---|---|
| Wave Signature | O(N × H × W) FFT | O(K × D) dot product | 0 |
| Simple CNN | O(N × epochs × arch) | O(arch) | ~200K |
| ResNet18 pretrained | O(N × epochs × fine-tune) | O(ResNet18) | ~11M |

Wave signature training is ~50-100× faster than Simple CNN training.
At n=10/class (100 total images), wave sig completes in <0.1s vs CNN 3-5s.

## 5. What Would Make Wave Signatures Beat ResNet Generally?

1. **Domain specificity:** In domains where texture/frequency is the primary 
   discriminant (X-rays, satellite textures, quality inspection), wave signatures 
   already have a structural advantage.

2. **Extreme low data:** In true few-shot settings (1-5 examples/class), 
   wave signatures may outperform even pretrained networks without fine-tuning.

3. **Noise-robust variant:** If the noise collapse can be fixed (adaptive 
   masking, robust FFT), wave signatures would be genuinely useful in 
   corrupted-data settings.

4. **Hybrid approach:** Use wave signature as a fast first-stage filter 
   (eliminate clearly wrong classes) and CNN for final disambiguation. 
   This could improve CNN inference speed without sacrificing accuracy.

## 6. Publication Viability

The **publishable finding** is: **a parameter-free method based on averaged FFT 
templates beats a fully-trained CNN at ≤200 labeled examples per class.** 
This is a real empirical result on a standard benchmark (CIFAR-10) and is 
honest, reproducible, and well-motivated.

The paper should NOT claim wave signatures replace CNNs. It should claim they 
are a **useful alternative in data-scarce settings** with **zero training cost.**
