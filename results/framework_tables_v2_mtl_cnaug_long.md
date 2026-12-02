# Framework tables (v2_mtl_cnaug_long) generated from results/*.json by eval/e24_framework_tables.py

## F4. Shift detection: image-level AUROC, clean test vs perturbed

| Perturbation | Mahalanobis | Class-cond. Gaussian | kNN | Column amplitude | Edge head | Ensemble MI | Single-model entropy |
|---|---|---|---|---|---|---|---|
| Legacy band | 0.65 | 0.66 | 0.62 | 0.98 | 0.64 | 0.69 | 0.68 |
| Dead traces | 0.60 | 0.60 | 0.56 | 0.97 | 0.57 | 0.62 | 0.61 |
| Shadow zone | 0.72 | 0.73 | 0.64 | 0.91 | 0.65 | 0.65 | 0.64 |
| Footprint | 0.63 | 0.63 | 0.57 | 0.78 | 0.53 | 0.69 | 0.62 |
| Coherent noise | 0.94 | 0.92 | 0.73 | 0.21 | 0.63 | 0.65 | 0.71 |
| Random noise | 0.49 | 0.44 | 0.35 | 0.21 | 0.36 | 0.78 | 0.53 |
| Coherent A = 0.025, L = 5 px | 0.65 | 0.64 | 0.55 | 0.47 | 0.56 | 0.62 | 0.62 |
| Coherent A = 0.1, L = 5 px | 0.95 | 0.95 | 0.77 | 0.28 | 0.65 | 0.69 | 0.75 |
| Coherent A = 0.3, L = 5 px | 1.00 | 1.00 | 0.93 | 0.03 | 0.74 | 0.78 | 0.94 |
| Coherent A = 0.1, L = 10 px | 0.83 | 0.79 | 0.64 | 0.30 | 0.57 | 0.59 | 0.63 |
| Coherent A = 0.1, L = 20 px | 0.50 | 0.51 | 0.49 | 0.34 | 0.51 | 0.51 | 0.53 |
| Coherent A = 0.3, L = 20 px | 0.79 | 0.75 | 0.61 | 0.09 | 0.60 | 0.72 | 0.70 |

## F4. Gates (feature score or column amplitude above the validation 95th percentile) and the RCPS guarantee (ensemble, α = 0.1, threshold 0.215)

Flag: share of images flagged. Missed salt: mean missed-salt fraction over salt images, all vs those the gate accepts. Target: ≤ α.

| Condition | Missed salt, no gate | Mahalanobis: flag / missed | Class-cond. Gaussian: flag / missed | kNN: flag / missed |
|---|---|---|---|---|
| Clean test | 0.077 | 0.10 / 0.083 | 0.10 / 0.084 | 0.11 / 0.087 |
| Legacy band | 0.078 | 1.00 / – | 1.00 / – | 1.00 / – |
| Dead traces | 0.067 | 0.97 / – | 0.97 / – | 0.97 / – |
| Shadow zone | 0.098 | 0.52 / 0.097 | 0.54 / 0.093 | 0.46 / 0.135 |
| Footprint | 0.111 | 0.17 / 0.125 | 0.20 / 0.123 | 0.17 / 0.146 |
| Coherent noise | 0.142 | 0.77 / 0.801 | 0.79 / 0.633 | 0.30 / 0.227 |
| Random noise | 0.517 | 0.07 / 0.550 | 0.11 / 0.588 | 0.03 / 0.536 |
| Coherent A = 0.025, L = 5 px | 0.144 | 0.29 / 0.229 | 0.33 / 0.233 | 0.20 / 0.197 |
| Coherent A = 0.1, L = 5 px | 0.109 | 0.82 / 0.462 | 0.86 / 0.437 | 0.34 / 0.183 |
| Coherent A = 0.3, L = 5 px | 0.276 | 1.00 / – | 1.00 / – | 0.55 / 0.307 |
| Coherent A = 0.1, L = 10 px | 0.152 | 0.58 / 0.414 | 0.58 / 0.386 | 0.23 / 0.225 |
| Coherent A = 0.1, L = 20 px | 0.094 | 0.05 / 0.098 | 0.04 / 0.098 | 0.05 / 0.094 |
| Coherent A = 0.3, L = 20 px | 0.156 | 0.38 / 0.284 | 0.42 / 0.290 | 0.16 / 0.200 |

Edge head (F3), clean test: among 166 images with no predicted salt (33 contain salt), AUROC for missed salt: edge-head maximum 0.80, mask entropy 0.75.

## F6. Attribution on 237 test images (model mtl_cnaug_long_seed0)

Enrichment: share of positive attribution in the region / share of pixels (1 = uniform), median. Gap: LeRF − MoRF deletion AUC, mean (median); > 0 means deleting the most-attributed pixels hurts the prediction most. Sanity: Spearman ρ between maps of the trained and the randomised model (low = the map depends on the weights).

| Method | Band enrichment | Salt enrichment | Gap, blurred baseline | Gap, median baseline | Sanity ρ, decoder + heads randomised | Sanity ρ, all randomised |
|---|---|---|---|---|---|---|
| Occlusion | 2.53 | 1.38 | +0.196 (+0.179) | +0.222 (+0.194) | 0.16 | 0.10 |
| RISE | 1.75 | 0.45 | +0.305 (+0.283) | +0.241 (+0.250) | 0.30 | 0.00 |
| Grad-CAM | 0.53 | 2.67 | -0.087 (-0.088) | -0.042 (-0.049) | 0.00 | -0.03 |
| HiResCAM | 0.56 | 2.68 | -0.085 (-0.088) | -0.040 (-0.045) | 0.00 | -0.05 |

## F7. Local temperature scaling vs global temperature scaling (test split)

Δ: minus global TS, paired image bootstrap 95% CI.

| Regime | Calibrator | ECE % | NLL | Band ECE % | Band NLL | Δ ECE [CI] | Δ band ECE [CI] |
|---|---|---|---|---|---|---|---|
| deterministic | Uncalibrated | 1.63 | 0.1443 | 5.94 | 0.575 | – | – |
| deterministic | Global TS | 1.81 | 0.1413 | 5.97 | 0.558 | – | – |
| deterministic | Local TS (logit input) | 1.81 | 0.1413 | 5.97 | 0.558 | +0.00 [-0.00, +0.00] | -0.00 [-0.01, +0.00] |
| deterministic | Local TS (logit + image) | 1.81 | 0.1413 | 5.97 | 0.558 | +0.00 [-0.00, +0.00] | -0.00 [-0.01, +0.00] |
| ensemble | Uncalibrated | 1.50 | 0.1217 | 6.47 | 0.513 | – | – |
| ensemble | Global TS | 1.79 | 0.1234 | 6.79 | 0.542 | – | – |
| ensemble | Local TS (logit input) | 1.49 | 0.1218 | 8.24 | 0.543 | -0.30 [-0.69, +0.16] | +1.45 [+0.29, +2.36] |
| ensemble | Local TS (logit + image) | 1.32 | 0.1250 | 8.41 | 0.557 | -0.47 [-0.87, -0.00] | +1.62 [+0.48, +2.53] |

- deterministic: global T 1.131; Local TS (logit input): epochs 1 (fold best [1, 1, 1, 1, 1]), mean T 1.130, in band 1.130, outside 1.130; Local TS (logit + image): epochs 1 (fold best [227, 1, 119, 1, 1]), mean T 1.130, in band 1.130, outside 1.130
- ensemble: global T 0.790; Local TS (logit input): epochs 97 (fold best [1, 376, 399, 97, 1]), mean T 0.741, in band 0.686, outside 0.744; Local TS (logit + image): epochs 130 (fold best [142, 1, 130, 145, 1]), mean T 0.786, in band 0.683, outside 0.793

## E7. Transfer to F3 (588 tiles, 392 with salt): segmentation and calibration

| Regime | Data | mAP | IoU (salt tiles) | Predicted / true salt share | ECE % | ECE % after TS | NLL |
|---|---|---|---|---|---|---|---|
| deterministic | TGS test | 0.790 | 0.760 | 0.249 / 0.265 | 1.63 | 1.81 | 0.144 |
| deterministic | F3 | 0.311 | 0.015 | 0.009 / 0.130 | 10.49 | 9.92 | 0.661 |
| ensemble | TGS test | 0.800 | 0.752 | 0.240 / 0.265 | 1.50 | 1.79 | 0.122 |
| ensemble | F3 | 0.324 | 0.010 | 0.006 / 0.130 | 8.99 | 10.21 | 0.495 |

## E7. Shift detection on F3 (AUROC, TGS test vs F3) and gate flag rates

| Score | AUROC |
|---|---|
| Mahalanobis | 0.65 |
| Class-cond. Gaussian | 0.60 |
| kNN | 0.48 |
| Column amplitude | 0.30 |
| Edge head | 0.32 |
| Ensemble MI | 0.59 |
| Single-model entropy | 0.46 |

| Gate | Flag rate F3 | Flag rate TGS test |
|---|---|---|
| Mahalanobis | 0.17 | 0.10 |
| Class-cond. Gaussian | 0.19 | 0.10 |
| kNN | 0.01 | 0.11 |

## E7. Missed-salt control on F3 salt tiles

| α | Method | TGS-calibrated threshold | Missed salt, F3 (eval volumes) | F3-recalibrated threshold | Missed salt, F3 eval volumes |
|---|---|---|---|---|---|
| 0.05 | CRC | 0.151 | 0.731 | 0.002 | 0.104 |
| 0.05 | RCPS | 0.080 | 0.546 | 0.001 | 0.048 |
| 0.1 | CRC | 0.312 | 0.907 | 0.005 | 0.195 |
| 0.1 | RCPS | 0.215 | 0.836 | 0.002 | 0.104 |
| 0.2 | CRC | 0.588 | 0.983 | 0.024 | 0.345 |
| 0.2 | RCPS | 0.506 | 0.977 | 0.012 | 0.274 |

Recalibration on 194 salt tiles of the F3 training volume, evaluated on 198 salt tiles of test1 + test2.

| Referral score | AURC | mAP at 50% coverage | mAP at 90% coverage |
|---|---|---|---|
| ens_mi | 0.396 | 0.548 | 0.355 |
| ens_entropy | 0.370 | 0.588 | 0.355 |
| random | 0.682 | 0.333 | 0.332 |

Pixel error detection by ensemble entropy, AUROC: F3 0.75, TGS test 0.92.

