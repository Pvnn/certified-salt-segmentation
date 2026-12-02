# Framework tables (v2_mtl_long) generated from results/*.json by eval/e24_framework_tables.py

## F4. Shift detection: image-level AUROC, clean test vs perturbed

| Perturbation | Mahalanobis | Class-cond. Gaussian | kNN | Column amplitude | Edge head | Ensemble MI | Single-model entropy |
|---|---|---|---|---|---|---|---|
| Legacy band | 0.64 | 0.55 | 0.63 | 0.98 | 0.62 | 0.69 | 0.64 |
| Dead traces | 0.58 | 0.55 | 0.58 | 0.97 | 0.56 | 0.60 | 0.59 |
| Shadow zone | 0.66 | 0.56 | 0.64 | 0.91 | 0.67 | 0.67 | 0.63 |
| Footprint | 0.57 | 0.65 | 0.55 | 0.78 | 0.51 | 0.64 | 0.63 |
| Coherent noise | 0.20 | 0.78 | 0.21 | 0.21 | 0.15 | 0.18 | 0.18 |
| Random noise | 0.41 | 0.85 | 0.39 | 0.21 | 0.14 | 0.56 | 0.35 |
| Coherent A = 0.025, L = 5 px | 0.61 | 0.77 | 0.63 | 0.47 | 0.41 | 0.61 | 0.48 |
| Coherent A = 0.1, L = 5 px | 0.30 | 0.87 | 0.20 | 0.28 | 0.06 | 0.07 | 0.05 |
| Coherent A = 0.3, L = 5 px | 0.21 | 0.87 | 0.12 | 0.03 | 0.03 | 0.00 | 0.00 |
| Coherent A = 0.1, L = 10 px | 0.30 | 0.71 | 0.33 | 0.30 | 0.21 | 0.32 | 0.29 |
| Coherent A = 0.1, L = 20 px | 0.57 | 0.61 | 0.57 | 0.34 | 0.53 | 0.59 | 0.59 |
| Coherent A = 0.3, L = 20 px | 0.46 | 0.74 | 0.43 | 0.09 | 0.30 | 0.49 | 0.41 |

## F4. Gates (feature score or column amplitude above the validation 95th percentile) and the RCPS guarantee (ensemble, α = 0.1, threshold 0.161)

Flag: share of images flagged. Missed salt: mean missed-salt fraction over salt images, all vs those the gate accepts. Target: ≤ α.

| Condition | Missed salt, no gate | Mahalanobis: flag / missed | Class-cond. Gaussian: flag / missed | kNN: flag / missed |
|---|---|---|---|---|
| Clean test | 0.056 | 0.12 / 0.056 | 0.11 / 0.054 | 0.13 / 0.051 |
| Legacy band | 0.058 | 0.99 / – | 0.98 / – | 0.97 / – |
| Dead traces | 0.061 | 0.97 / – | 0.97 / – | 0.97 / – |
| Shadow zone | 0.055 | 0.56 / 0.039 | 0.46 / 0.054 | 0.52 / 0.056 |
| Footprint | 0.140 | 0.23 / 0.166 | 0.20 / 0.143 | 0.22 / 0.160 |
| Coherent noise | 0.985 | 0.00 / 0.985 | 0.00 / 0.985 | 0.00 / 0.985 |
| Random noise | 0.886 | 0.14 / 0.921 | 0.26 / 0.913 | 0.11 / 0.914 |
| Coherent A = 0.025, L = 5 px | 0.537 | 0.22 / 0.628 | 0.15 / 0.578 | 0.17 / 0.621 |
| Coherent A = 0.1, L = 5 px | 0.992 | 0.02 / 0.992 | 0.04 / 0.992 | 0.01 / 0.992 |
| Coherent A = 0.3, L = 5 px | 1.000 | 0.00 / 1.000 | 0.00 / 1.000 | 0.00 / 1.000 |
| Coherent A = 0.1, L = 10 px | 0.925 | 0.04 / 0.935 | 0.01 / 0.924 | 0.02 / 0.931 |
| Coherent A = 0.1, L = 20 px | 0.126 | 0.12 / 0.138 | 0.10 / 0.129 | 0.11 / 0.136 |
| Coherent A = 0.3, L = 20 px | 0.695 | 0.13 / 0.758 | 0.08 / 0.717 | 0.07 / 0.728 |

Edge head (F3), clean test: among 166 images with no predicted salt (35 contain salt), AUROC for missed salt: edge-head maximum 0.80, mask entropy 0.75.

## F6. Attribution on 229 test images (model mtl_long_seed0)

Enrichment: share of positive attribution in the region / share of pixels (1 = uniform), median. Gap: LeRF − MoRF deletion AUC, mean (median); > 0 means deleting the most-attributed pixels hurts the prediction most. Sanity: Spearman ρ between maps of the trained and the randomised model (low = the map depends on the weights).

| Method | Band enrichment | Salt enrichment | Gap, blurred baseline | Gap, median baseline | Sanity ρ, decoder + heads randomised | Sanity ρ, all randomised |
|---|---|---|---|---|---|---|
| Occlusion | 2.65 | 1.42 | +0.152 (+0.102) | +0.202 (+0.159) | 0.08 | 0.05 |
| RISE | 1.45 | 0.42 | +0.265 (+0.247) | +0.140 (+0.172) | 0.27 | -0.01 |
| Grad-CAM | 0.46 | 2.50 | -0.084 (-0.074) | +0.032 (-0.005) | 0.02 | -0.04 |
| HiResCAM | 0.47 | 2.63 | -0.084 (-0.066) | +0.034 (-0.003) | 0.02 | -0.05 |

## F7. Local temperature scaling vs global temperature scaling (test split)

Δ: minus global TS, paired image bootstrap 95% CI.

| Regime | Calibrator | ECE % | NLL | Band ECE % | Band NLL | Δ ECE [CI] | Δ band ECE [CI] |
|---|---|---|---|---|---|---|---|
| deterministic | Uncalibrated | 1.61 | 0.1270 | 7.04 | 0.550 | – | – |
| deterministic | Global TS | 1.61 | 0.1267 | 7.00 | 0.538 | – | – |
| deterministic | Local TS (logit input) | 1.61 | 0.1267 | 7.00 | 0.538 | +0.00 [-0.00, +0.01] | -0.00 [-0.00, +0.00] |
| deterministic | Local TS (logit + image) | 1.27 | 0.1257 | 6.37 | 0.524 | -0.33 [-0.59, +0.10] | -0.62 [-0.84, -0.51] |
| ensemble | Uncalibrated | 1.23 | 0.1107 | 6.68 | 0.505 | – | – |
| ensemble | Global TS | 1.26 | 0.1108 | 6.68 | 0.504 | – | – |
| ensemble | Local TS (logit input) | 1.26 | 0.1108 | 6.68 | 0.504 | -0.00 [-0.01, +0.00] | -0.00 [-0.00, +0.00] |
| ensemble | Local TS (logit + image) | 0.92 | 0.1100 | 6.25 | 0.505 | -0.34 [-0.88, +0.01] | -0.43 [-0.95, +0.41] |

- deterministic: global T 1.124; Local TS (logit input): epochs 1 (fold best [70, 1, 397, 1, 1]), mean T 1.124, in band 1.124, outside 1.124; Local TS (logit + image): epochs 47 (fold best [71, 1, 66, 47, 1]), mean T 1.224, in band 1.054, outside 1.236
- ensemble: global T 1.005; Local TS (logit input): epochs 1 (fold best [1, 1, 306, 1, 1]), mean T 1.005, in band 1.005, outside 1.005; Local TS (logit + image): epochs 107 (fold best [107, 1, 393, 288, 1]), mean T 0.914, in band 0.830, outside 0.920

## E7. Transfer to F3 (588 tiles, 392 with salt): segmentation and calibration

| Regime | Data | mAP | IoU (salt tiles) | Predicted / true salt share | ECE % | ECE % after TS | NLL |
|---|---|---|---|---|---|---|---|
| deterministic | TGS test | 0.786 | 0.748 | 0.246 / 0.265 | 1.60 | 1.61 | 0.127 |
| deterministic | F3 | 0.332 | 0.054 | 0.012 / 0.130 | 9.81 | 9.33 | 0.504 |
| ensemble | TGS test | 0.806 | 0.762 | 0.244 / 0.265 | 1.23 | 1.26 | 0.111 |
| ensemble | F3 | 0.337 | 0.024 | 0.008 / 0.130 | 10.28 | 10.26 | 0.481 |

## E7. Shift detection on F3 (AUROC, TGS test vs F3) and gate flag rates

| Score | AUROC |
|---|---|
| Mahalanobis | 0.54 |
| Class-cond. Gaussian | 0.70 |
| kNN | 0.59 |
| Column amplitude | 0.30 |
| Edge head | 0.33 |
| Ensemble MI | 0.49 |
| Single-model entropy | 0.41 |

| Gate | Flag rate F3 | Flag rate TGS test |
|---|---|---|
| Mahalanobis | 0.10 | 0.12 |
| Class-cond. Gaussian | 0.02 | 0.11 |
| kNN | 0.09 | 0.13 |

## E7. Missed-salt control on F3 salt tiles

| α | Method | TGS-calibrated threshold | Missed salt, F3 (eval volumes) | F3-recalibrated threshold | Missed salt, F3 eval volumes |
|---|---|---|---|---|---|
| 0.05 | CRC | 0.125 | 0.727 | 0.001 | 0.088 |
| 0.05 | RCPS | 0.038 | 0.445 | 0.000 | 0.000 |
| 0.1 | CRC | 0.293 | 0.901 | 0.005 | 0.206 |
| 0.1 | RCPS | 0.161 | 0.793 | 0.002 | 0.133 |
| 0.2 | CRC | 0.600 | 0.977 | 0.018 | 0.329 |
| 0.2 | RCPS | 0.469 | 0.960 | 0.010 | 0.265 |

Recalibration on 194 salt tiles of the F3 training volume, evaluated on 198 salt tiles of test1 + test2.

| Referral score | AURC | mAP at 50% coverage | mAP at 90% coverage |
|---|---|---|---|
| ens_mi | 0.349 | 0.599 | 0.368 |
| ens_entropy | 0.331 | 0.646 | 0.368 |
| random | 0.674 | 0.344 | 0.345 |

Pixel error detection by ensemble entropy, AUROC: F3 0.85, TGS test 0.94.

