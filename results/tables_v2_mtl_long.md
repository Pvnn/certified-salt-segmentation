# Tables generated from results/*.json

Calibration protocol: fit on validation (360 images), report on test (400 images). Source commit 677c38c170 (dirty tree).

## Calibration on the test split

| Regime | Calibrator | ECE % [95% CI] | top-label ECE % | adaptive ECE % | boundary-band ECE % | NLL | Brier | refit ECE std % |
|---|---|---|---|---|---|---|---|---|
| Deterministic | uncalibrated | 1.61 [1.13, 2.89] | 1.15 | 1.33 | 7.04 | 0.1270 | 0.0372 |  |
| Deterministic | temperature | 1.61 [1.24, 2.74] | 1.18 | 1.45 | 7.00 | 0.1267 | 0.0373 | 0.238 |
| Deterministic | platt | 1.43 [1.20, 2.69] | 1.00 | 1.27 | 5.25 | 0.1263 | 0.0374 | 0.315 |
| Deterministic | vector | 1.25 [1.03, 2.40] | 1.16 | 1.08 | 5.96 | 0.1245 | 0.0370 | 0.415 |
| MC dropout (T=30) | uncalibrated | 2.38 [2.09, 3.57] | 1.93 | 2.09 | 7.56 | 0.1386 | 0.0382 |  |
| MC dropout (T=30) | temperature | 1.93 [1.44, 3.34] | 0.84 | 1.51 | 7.53 | 0.1344 | 0.0377 | 0.072 |
| MC dropout (T=30) | platt | 1.54 [1.27, 2.93] | 1.06 | 1.56 | 5.85 | 0.1315 | 0.0379 | 0.382 |
| MC dropout (T=30) | vector | 1.07 [0.93, 2.36] | 1.15 | 0.79 | 6.32 | 0.1292 | 0.0373 | 0.276 |
| Deep ensemble (N=3) | uncalibrated | 1.23 [1.19, 2.60] | 0.86 | 0.85 | 6.68 | 0.1107 | 0.0329 |  |
| Deep ensemble (N=3) | temperature | 1.26 [1.19, 2.62] | 0.89 | 0.85 | 6.68 | 0.1108 | 0.0329 | 0.206 |
| Deep ensemble (N=3) | platt | 1.29 [1.13, 2.57] | 0.86 | 0.58 | 4.34 | 0.1098 | 0.0329 | 0.348 |
| Deep ensemble (N=3) | vector | 1.32 [1.13, 2.58] | 0.83 | 0.61 | 4.32 | 0.1099 | 0.0329 | 0.404 |

## Fitted calibrator parameters (validation split)

| Regime | Calibrator | parameters | restarts converged | val NLL spread across restarts |
|---|---|---|---|---|
| Deterministic | temperature | [1.1242] | 5/5 | 1.99e-10 |
| Deterministic | platt | [0.9117, 0.1408] | 5/5 | 4.37e-10 |
| Deterministic | vector | [0.7073, -1.3267, -0.4597] | 5/5 | 4.85e-10 |
| MC dropout (T=30) | temperature | [0.834] | 5/5 | 4.78e-11 |
| MC dropout (T=30) | platt | [1.2401, 0.3873] | 5/5 | 7.31e-10 |
| MC dropout (T=30) | vector | [0.8357, -1.9808, -0.7172] | 5/5 | 1.82e-09 |
| Deep ensemble (N=3) | temperature | [1.0054] | 5/5 | 9.40e-11 |
| Deep ensemble (N=3) | platt | [1.0385, 0.2253] | 5/5 | 6.00e-11 |
| Deep ensemble (N=3) | vector | [1.0551, -1.0147, 0.265] | 5/5 | 1.61e-09 |

## Segmentation quality on the test split (threshold 0.5)

| Regime | Kaggle mAP (IoU 0.5-0.95) | IoU (non-empty GT) | Dice (non-empty GT) | HD95 px (both non-empty) | empty/non-empty mismatches |
|---|---|---|---|---|---|
| Deterministic | 0.7863 | 0.7475 | 0.7856 | 12.79 (n=229) | 42 |
| MC dropout (T=30) | 0.7908 | 0.7474 | 0.7856 | 12.73 (n=229) | 40 |
| Deep ensemble (N=3) | 0.8055 | 0.7622 | 0.7978 | 10.21 (n=230) | 39 |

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
