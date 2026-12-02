# Tables generated from results/*.json

Calibration protocol: fit on validation (360 images), report on test (400 images). Source commit 677c38c170 (dirty tree).

## Calibration on the test split

| Regime | Calibrator | ECE % [95% CI] | top-label ECE % | adaptive ECE % | boundary-band ECE % | NLL | Brier | refit ECE std % |
|---|---|---|---|---|---|---|---|---|
| Deterministic | uncalibrated | 1.91 [1.49, 3.41] | 1.67 | 1.52 | 9.44 | 0.1403 | 0.0401 |  |
| Deterministic | temperature | 1.78 [1.34, 3.40] | 1.78 | 1.47 | 9.53 | 0.1430 | 0.0401 | 0.217 |
| Deterministic | platt | 1.96 [1.39, 3.64] | 1.59 | 1.72 | 8.82 | 0.1428 | 0.0405 | 0.246 |
| Deterministic | vector | 1.72 [1.20, 3.36] | 1.69 | 1.40 | 9.03 | 0.1408 | 0.0402 | 0.322 |
| MC dropout (T=30) | uncalibrated | 3.10 [2.72, 4.43] | 2.83 | 2.73 | 8.80 | 0.1498 | 0.0406 |  |
| MC dropout (T=30) | temperature | 2.37 [1.52, 3.79] | 1.76 | 1.96 | 10.43 | 0.1446 | 0.0402 | 0.267 |
| MC dropout (T=30) | platt | 2.05 [1.39, 3.66] | 1.59 | 1.90 | 10.90 | 0.1437 | 0.0406 | 0.211 |
| MC dropout (T=30) | vector | 1.70 [1.13, 3.36] | 1.62 | 1.76 | 11.27 | 0.1420 | 0.0403 | 0.293 |
| Deep ensemble (N=3) | uncalibrated | 1.91 [1.55, 3.30] | 1.69 | 1.38 | 7.19 | 0.1241 | 0.0364 |  |
| Deep ensemble (N=3) | temperature | 1.55 [1.17, 3.17] | 1.28 | 1.03 | 7.61 | 0.1239 | 0.0364 | 0.193 |
| Deep ensemble (N=3) | platt | 1.72 [1.24, 3.20] | 1.41 | 1.21 | 6.99 | 0.1238 | 0.0365 | 0.303 |
| Deep ensemble (N=3) | vector | 1.88 [1.44, 3.49] | 1.59 | 1.57 | 6.90 | 0.1264 | 0.0368 | 0.264 |

## Fitted calibrator parameters (validation split)

| Regime | Calibrator | parameters | restarts converged | val NLL spread across restarts |
|---|---|---|---|---|
| Deterministic | temperature | [0.8273] | 5/5 | 8.67e-11 |
| Deterministic | platt | [1.2344, 0.1959] | 5/5 | 3.30e-10 |
| Deterministic | vector | [1.0237, -1.5546, -0.2903] | 5/5 | 2.52e-09 |
| MC dropout (T=30) | temperature | [0.66] | 5/5 | 2.08e-11 |
| MC dropout (T=30) | platt | [1.5399, 0.249] | 5/5 | 1.03e-09 |
| MC dropout (T=30) | vector | [1.1954, -2.0227, -0.4982] | 5/5 | 3.92e-09 |
| Deep ensemble (N=3) | temperature | [0.7585] | 5/5 | 1.30e-11 |
| Deep ensemble (N=3) | platt | [1.3443, 0.1201] | 5/5 | 3.38e-10 |
| Deep ensemble (N=3) | vector | [1.6505, -1.0114, 0.7151] | 5/5 | 3.75e-10 |

## Segmentation quality on the test split (threshold 0.5)

| Regime | Kaggle mAP (IoU 0.5-0.95) | IoU (non-empty GT) | Dice (non-empty GT) | HD95 px (both non-empty) | empty/non-empty mismatches |
|---|---|---|---|---|---|
| Deterministic | 0.7837 | 0.7331 | 0.7689 | 14.85 (n=228) | 42 |
| MC dropout (T=30) | 0.7843 | 0.7333 | 0.7689 | 14.69 (n=228) | 42 |
| Deep ensemble (N=3) | 0.7917 | 0.7467 | 0.7835 | 12.73 (n=230) | 39 |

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
