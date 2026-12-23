# Experiment log

## E1: Does the input defense cost accuracy? (2026-12-22)

**Question.** The randomized defense (resize, JPEG round trip, bit-depth reduction) is meant to resist adversarial inputs. How much detection accuracy does it cost on clean images?

**Setup (identical in both runs except the defense).**
- Code: commit `51a69a7`.
- Data: Kaggle dataset `xhlulu/140k-real-and-fake-faces` (real faces from FFHQ, fake faces from StyleGAN). 10,000 real and 10,000 fake images chosen by hash order (seed `v1`), one group per image.
- Splits: hash-based 70/15/15, seed `v1`. Train 13,965, val 3,077, test 2,958. No held-out source yet.
- Backbone: `facebook/dinov2-small` (frozen, CLS token, 384 dimensions, 224x224 input, model revision not pinned).
- Head: logistic regression (C=1.0, balanced class weights) on train-standardized embeddings. Platt calibration fitted on val. Threshold chosen on val so APCER is at most 5%.
- Defense draws seeded per image (seed 0).
- Libraries on Kaggle: torch 2.11.0+cu130, transformers 5.20.2, numpy 2.1.3, scikit-learn 1.6.1, Pillow 13.0.0.

**Results (test split, n = 2,958).**

| | defense on | defense off |
|---|---|---|
| AUC | 0.9875 | 0.9952 |
| EER | 5.8% | 3.1% |
| APCER at val threshold | 6.7% | 5.8% |
| BPCER at val threshold | 5.0% | 2.0% |
| bundle sha256 | `e7013b3c24e3ece3fb71d4a63918ca5f6e458de433462bae5e92841b72f96623` | `6be642f9d87520045d2c81f89f8d2f7acda260fe86216898450457b92f76fe9a` |

With about 1,500 images per class, a rate near 5% has a 95% margin of roughly +/-1.1 points and a rate near 2% roughly +/-0.7.

**Reading.**
- On this dataset the defense roughly doubles false blocks of real users (BPCER 2.0% to 5.0%) at a similar fake pass-through rate, and raises EER from 3.1% to 5.8%.
- Hypothesis, untested: part of the undefended model's advantage may come from processing or compression differences between the real and fake sources, which the defense destroys. A second source is needed to separate this from real loss of forensic signal.
- This experiment measures the cost of the defense only. Its benefit (robustness against adversarial inputs) has not been measured.

**Limitations.** One dataset, one generator, aligned face crops. Both models are in-distribution only. Validation figures are optimistic because the threshold was fitted on validation.

**Next.** (1) A second dataset as a held-out source. (2) An attack experiment to measure the defense's benefit. (3) Milder defense settings.