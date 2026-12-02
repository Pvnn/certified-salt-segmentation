# Tables generated from results/*.json

Calibration protocol: fit on validation (360 images), report on test (400 images). Source commit 677c38c170 (dirty tree).

## Calibration on the test split

| Regime | Calibrator | ECE % [95% CI] | top-label ECE % | adaptive ECE % | boundary-band ECE % | NLL | Brier | refit ECE std % |
|---|---|---|---|---|---|---|---|---|
| Deterministic | uncalibrated | 1.63 [1.14, 3.05] | 1.47 | 0.67 | 5.94 | 0.1443 | 0.0390 |  |
| Deterministic | temperature | 1.81 [1.35, 3.13] | 1.57 | 1.00 | 5.97 | 0.1413 | 0.0391 | 0.167 |
| Deterministic | platt | 1.84 [1.39, 3.14] | 1.53 | 1.02 | 6.24 | 0.1413 | 0.0391 | 0.322 |
| Deterministic | vector | 1.74 [1.32, 3.06] | 1.37 | 0.95 | 6.48 | 0.1402 | 0.0391 | 0.262 |
| MC dropout (T=30) | uncalibrated | 2.11 [1.87, 3.54] | 1.90 | 1.61 | 6.66 | 0.1485 | 0.0399 |  |
| MC dropout (T=30) | temperature | 2.06 [1.44, 3.38] | 1.25 | 1.51 | 6.64 | 0.1478 | 0.0395 | 0.075 |
| MC dropout (T=30) | platt | 1.80 [1.26, 3.16] | 1.01 | 1.34 | 5.93 | 0.1459 | 0.0394 | 0.172 |
| MC dropout (T=30) | vector | 1.22 [0.91, 2.60] | 0.88 | 0.89 | 5.78 | 0.1417 | 0.0392 | 0.309 |
| Deep ensemble (N=3) | uncalibrated | 1.50 [1.37, 2.95] | 1.39 | 1.11 | 6.47 | 0.1217 | 0.0357 |  |
| Deep ensemble (N=3) | temperature | 1.79 [1.26, 3.24] | 1.32 | 0.99 | 6.79 | 0.1234 | 0.0356 | 0.105 |
| Deep ensemble (N=3) | platt | 1.60 [1.19, 3.19] | 1.55 | 1.08 | 6.15 | 0.1230 | 0.0356 | 0.259 |
| Deep ensemble (N=3) | vector | 1.70 [1.29, 3.28] | 1.65 | 1.17 | 6.05 | 0.1243 | 0.0358 | 0.169 |

## Fitted calibrator parameters (validation split)

| Regime | Calibrator | parameters | restarts converged | val NLL spread across restarts |
|---|---|---|---|---|
| Deterministic | temperature | [1.1308] | 5/5 | 2.83e-10 |
| Deterministic | platt | [0.8819, -0.0182] | 5/5 | 1.41e-10 |
| Deterministic | vector | [0.8227, -0.9641, -0.1611] | 5/5 | 1.16e-09 |
| MC dropout (T=30) | temperature | [0.8289] | 5/5 | 1.33e-10 |
| MC dropout (T=30) | platt | [1.2211, 0.2174] | 5/5 | 3.13e-10 |
| MC dropout (T=30) | vector | [0.8889, -1.7264, -0.5896] | 5/5 | 3.29e-10 |
| Deep ensemble (N=3) | temperature | [0.7896] | 5/5 | 1.40e-10 |
| Deep ensemble (N=3) | platt | [1.3158, 0.2072] | 5/5 | 7.97e-10 |
| Deep ensemble (N=3) | vector | [1.4526, -1.1322, 0.4889] | 5/5 | 5.28e-10 |

## Segmentation quality on the test split (threshold 0.5)

| Regime | Kaggle mAP (IoU 0.5-0.95) | IoU (non-empty GT) | Dice (non-empty GT) | HD95 px (both non-empty) | empty/non-empty mismatches |
|---|---|---|---|---|---|
| Deterministic | 0.7898 | 0.7599 | 0.8026 | 14.08 (n=237) | 33 |
| MC dropout (T=30) | 0.7883 | 0.7596 | 0.8024 | 13.99 (n=237) | 33 |
| Deep ensemble (N=3) | 0.8000 | 0.7522 | 0.7897 | 12.74 (n=232) | 35 |

## Measured throughput (batch 1, 128x128)

| Configuration | FPS fp32 | FPS AMP fp16 |
|---|---|---|
| deterministic | 56.3 | 40.0 |
| ensemble_3_sequential | 17.6 | 13.8 |
| mc_T2_sequential | 27.5 | 24.0 |
| mc_T2_batched | 48.9 | 41.1 |
| mc_T3_sequential | 18.6 | 16.0 |
| mc_T3_batched | 47.2 | 40.4 |
| mc_T5_sequential | 11.4 | 8.7 |
| mc_T5_batched | 38.5 | 34.6 |
| mc_T10_sequential | 5.6 | 4.1 |
| mc_T10_batched | 24.2 | 22.3 |
| mc_T20_sequential | 2.8 | 2.3 |
| mc_T20_batched | 14.1 | 14.3 |
| mc_T30_sequential | 2.1 | 1.6 |
| mc_T30_batched | 9.8 | 10.0 |

Parameters per model: 5,754,088 (22.0 MiB fp32)

## Peak GPU memory (MiB, fp32, batch 1)

| Tile | deterministic_1_model | ensemble_3_models_sequential | mc_T5_batched | mc_T5_sequential |
|---|---|---|---|---|
| tile_128 | 157 | 157 | 420 | 157 |
| tile_512 | 1420 | 1420 | 6616 | 1420 |
| tile_1024 | 5432 | 5432 | OOM |
