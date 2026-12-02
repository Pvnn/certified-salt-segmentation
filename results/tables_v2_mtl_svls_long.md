# Tables generated from results/*.json

Calibration protocol: fit on validation (360 images), report on test (400 images). Source commit 677c38c170 (dirty tree).

## Calibration on the test split

| Regime | Calibrator | ECE % [95% CI] | top-label ECE % | adaptive ECE % | boundary-band ECE % | NLL | Brier | refit ECE std % |
|---|---|---|---|---|---|---|---|---|
| Deterministic | uncalibrated | 1.98 [1.43, 3.70] | 1.57 | 2.01 | 5.81 | 0.1341 | 0.0422 |  |
| Deterministic | temperature | 2.29 [1.68, 3.70] | 1.65 | 1.98 | 5.40 | 0.1342 | 0.0419 | 0.397 |
| Deterministic | platt | 2.06 [1.58, 3.53] | 1.63 | 1.73 | 7.20 | 0.1332 | 0.0412 | 0.432 |
| Deterministic | vector | 1.98 [1.54, 3.46] | 1.54 | 1.68 | 7.38 | 0.1329 | 0.0411 | 0.555 |
| MC dropout (T=30) | uncalibrated | 3.32 [2.67, 4.76] | 2.25 | 3.03 | 6.00 | 0.1427 | 0.0426 |  |
| MC dropout (T=30) | temperature | 2.85 [2.05, 4.27] | 1.98 | 2.61 | 6.06 | 0.1399 | 0.0428 | 0.333 |
| MC dropout (T=30) | platt | 2.93 [2.14, 4.40] | 2.19 | 2.81 | 4.72 | 0.1407 | 0.0435 | 0.385 |
| MC dropout (T=30) | vector | 2.60 [1.89, 4.11] | 2.20 | 2.41 | 6.40 | 0.1386 | 0.0424 | 0.367 |
| Deep ensemble (N=3) | uncalibrated | 1.37 [1.22, 2.79] | 1.36 | 0.60 | 5.81 | 0.1163 | 0.0351 |  |
| Deep ensemble (N=3) | temperature | 1.38 [1.22, 2.82] | 1.32 | 0.61 | 5.79 | 0.1162 | 0.0351 | 0.147 |
| Deep ensemble (N=3) | platt | 1.52 [1.26, 2.90] | 1.45 | 0.63 | 4.15 | 0.1161 | 0.0352 | 0.311 |
| Deep ensemble (N=3) | vector | 1.52 [1.29, 2.96] | 1.42 | 0.76 | 4.13 | 0.1166 | 0.0353 | 0.425 |

## Fitted calibrator parameters (validation split)

| Regime | Calibrator | parameters | restarts converged | val NLL spread across restarts |
|---|---|---|---|---|
| Deterministic | temperature | [1.1918] | 5/5 | 3.21e-11 |
| Deterministic | platt | [0.8195, -0.1284] | 5/5 | 4.27e-10 |
| Deterministic | vector | [0.7934, -0.8591, -0.201] | 5/5 | 6.11e-10 |
| MC dropout (T=30) | temperature | [0.8896] | 5/5 | 8.98e-11 |
| MC dropout (T=30) | platt | [1.1384, 0.1219] | 5/5 | 1.04e-09 |
| MC dropout (T=30) | vector | [0.8675, -1.5675, -0.5998] | 5/5 | 5.80e-10 |
| Deep ensemble (N=3) | temperature | [1.013] | 5/5 | 1.81e-10 |
| Deep ensemble (N=3) | platt | [1.0122, 0.1335] | 5/5 | 1.39e-09 |
| Deep ensemble (N=3) | vector | [1.0756, -0.917, 0.2896] | 5/5 | 1.63e-09 |

## Segmentation quality on the test split (threshold 0.5)

| Regime | Kaggle mAP (IoU 0.5-0.95) | IoU (non-empty GT) | Dice (non-empty GT) | HD95 px (both non-empty) | empty/non-empty mismatches |
|---|---|---|---|---|---|
| Deterministic | 0.7735 | 0.7541 | 0.7944 | 13.12 (n=233) | 44 |
| MC dropout (T=30) | 0.7740 | 0.7544 | 0.7947 | 13.04 (n=233) | 44 |
| Deep ensemble (N=3) | 0.8020 | 0.7607 | 0.7987 | 11.89 (n=230) | 38 |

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
