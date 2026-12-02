# Tables generated from results/*.json

Calibration protocol: fit on validation (360 images), report on test (400 images). Source commit 677c38c170 (dirty tree).

## Calibration on the test split

| Regime | Calibrator | ECE % [95% CI] | top-label ECE % | adaptive ECE % | boundary-band ECE % | NLL | Brier | refit ECE std % |
|---|---|---|---|---|---|---|---|---|
| Deterministic | uncalibrated | 2.07 [1.69, 3.25] | 1.89 | 1.64 | 7.27 | 0.1331 | 0.0391 |  |
| Deterministic | temperature | 1.39 [1.29, 2.69] | 1.59 | 1.37 | 7.40 | 0.1315 | 0.0388 | 0.537 |
| Deterministic | platt | 1.72 [1.46, 2.97] | 1.43 | 1.13 | 9.67 | 0.1323 | 0.0388 | 0.478 |
| Deterministic | vector | 1.48 [1.25, 2.73] | 1.06 | 1.10 | 10.83 | 0.1305 | 0.0386 | 0.322 |
| MC dropout (T=30) | uncalibrated | 3.77 [3.17, 4.81] | 3.70 | 3.22 | 7.20 | 0.1452 | 0.0401 |  |
| MC dropout (T=30) | temperature | 1.98 [1.66, 3.22] | 1.59 | 1.62 | 7.95 | 0.1325 | 0.0386 | 0.284 |
| MC dropout (T=30) | platt | 1.98 [1.66, 3.24] | 1.58 | 1.58 | 8.19 | 0.1328 | 0.0386 | 0.403 |
| MC dropout (T=30) | vector | 2.04 [1.61, 3.26] | 1.76 | 1.55 | 9.27 | 0.1315 | 0.0384 | 0.291 |
| Deep ensemble (N=3) | uncalibrated | 2.43 [2.18, 3.55] | 2.63 | 2.22 | 7.58 | 0.1261 | 0.0360 |  |
| Deep ensemble (N=3) | temperature | 1.04 [1.02, 2.37] | 1.19 | 0.87 | 8.01 | 0.1186 | 0.0352 | 0.246 |
| Deep ensemble (N=3) | platt | 1.10 [1.03, 2.43] | 0.87 | 0.69 | 5.81 | 0.1179 | 0.0351 | 0.425 |
| Deep ensemble (N=3) | vector | 1.08 [1.05, 2.43] | 0.92 | 0.71 | 5.73 | 0.1179 | 0.0351 | 0.407 |

## Fitted calibrator parameters (validation split)

| Regime | Calibrator | parameters | restarts converged | val NLL spread across restarts |
|---|---|---|---|---|
| Deterministic | temperature | [0.9218] | 5/5 | 1.84e-10 |
| Deterministic | platt | [1.0606, -0.183] | 5/5 | 3.69e-10 |
| Deterministic | vector | [0.7107, -1.5445, -0.9809] | 5/5 | 7.36e-10 |
| MC dropout (T=30) | temperature | [0.7476] | 5/5 | 3.81e-11 |
| MC dropout (T=30) | platt | [1.3338, -0.0433] | 5/5 | 2.31e-10 |
| MC dropout (T=30) | vector | [0.8659, -1.9562, -1.0753] | 5/5 | 1.34e-10 |
| Deep ensemble (N=3) | temperature | [0.7694] | 5/5 | 8.17e-11 |
| Deep ensemble (N=3) | platt | [1.3552, 0.2023] | 5/5 | 2.50e-10 |
| Deep ensemble (N=3) | vector | [1.3858, -1.3107, 0.2681] | 5/5 | 1.30e-09 |

## Segmentation quality on the test split (threshold 0.5)

| Regime | Kaggle mAP (IoU 0.5-0.95) | IoU (non-empty GT) | Dice (non-empty GT) | HD95 px (both non-empty) | empty/non-empty mismatches |
|---|---|---|---|---|---|
| Deterministic | 0.7768 | 0.7448 | 0.7871 | 14.74 (n=235) | 37 |
| MC dropout (T=30) | 0.7763 | 0.7449 | 0.7871 | 14.69 (n=235) | 37 |
| Deep ensemble (N=3) | 0.7955 | 0.7488 | 0.7855 | 12.66 (n=226) | 42 |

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
