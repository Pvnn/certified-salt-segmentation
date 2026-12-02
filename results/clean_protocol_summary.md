# Clean evaluation protocol: v2_mtl_cnaug_long_clean

Split (seed in CLEAN_SPLIT): train/model-selection/test/calibration = [3000, 300, 400, 300]; coverage classes per part {'train': [1172, 432, 698, 698], 'model_selection': [117, 43, 70, 70], 'calibration': [117, 43, 70, 70], 'test': [156, 58, 93, 93]}. Members: mtl_cnaug_long_clean_seed0, mtl_cnaug_long_clean_seed1, mtl_cnaug_long_clean_seed2.

## Test accuracy and calibration (threshold 0.5)

| model | mAP | ECE % | band ECE % | HD95 px |
|---|---|---|---|---|
| ensemble | 0.8095 | 1.26 | 5.90 | 12.16 |
| per-seed mean (sd) | 0.7934 (0.0187) | 1.74 (0.25) | 5.99 (0.90) | 12.69 (1.80) |

## Missed-salt guarantee (fitted on calibration, 183 salt images; test 244 salt images)

| method | alpha | threshold | test missed salt [95% CI] | precision | mAP | empty-tile false salt |
|---|---|---|---|---|---|---|
| RCPS | 0.05 | 0.056 | 0.016 [0.003, 0.031] | 0.617 | 0.324 | 1.000 |
| RCPS | 0.1 | 0.107 | 0.032 [0.014, 0.054] | 0.721 | 0.571 | 0.455 |
| RCPS | 0.2 | 0.283 | 0.116 [0.081, 0.153] | 0.857 | 0.782 | 0.071 |
| CRC | 0.05 | 0.094 | 0.028 [0.011, 0.048] | 0.699 | 0.487 | 0.654 |
| CRC | 0.1 | 0.177 | 0.072 [0.046, 0.103] | 0.794 | 0.727 | 0.128 |
| CRC | 0.2 | 0.411 | 0.178 [0.136, 0.223] | 0.907 | 0.803 | 0.045 |

## Monitor (reference = calibration part, n = 50, KS 500 / MMD 200 batches, level 0.01) and missed salt at RCPS alpha = 0.10 (threshold 0.107)

Verdict: harmful if the lower 95% bound > 0.10; borderline if the interval contains 0.10; within otherwise. Clean-test alarm rates are false alarms; all others are power.

| condition | group | missed salt [95% CI] | verdict | KS alarm | MMD-7 alarm |
|---|---|---|---|---|---|
| clean test | clean | 0.032 [0.014, 0.054] | within | 0.002 | 0.000 |
| legacy_band | e07 perturbation | 0.043 [0.025, 0.065] | within | 1.000 | 1.000 |
| dead_traces | e07 perturbation | 0.040 [0.019, 0.064] | within | 1.000 | 1.000 |
| shadow_zone | e07 perturbation | 0.046 [0.027, 0.068] | within | 1.000 | 1.000 |
| footprint | e07 perturbation | 0.058 [0.033, 0.088] | within | 1.000 | 1.000 |
| coherent_noise | e07 perturbation | 0.042 [0.024, 0.064] | within | 1.000 | 1.000 |
| random_noise | e07 perturbation | 0.312 [0.258, 0.365] | harmful | 1.000 | 1.000 |
| coherent A=0.025 L=5 | e10 coherent sweep | 0.081 [0.052, 0.115] | borderline | 0.860 | 0.680 |
| coherent A=0.05 L=5 | e10 coherent sweep | 0.044 [0.023, 0.068] | within | 1.000 | 1.000 |
| coherent A=0.1 L=5 | e10 coherent sweep | 0.035 [0.018, 0.056] | within | 1.000 | 1.000 |
| coherent A=0.15 L=5 | e10 coherent sweep | 0.024 [0.010, 0.042] | within | 1.000 | 1.000 |
| coherent A=0.2 L=5 | e10 coherent sweep | 0.027 [0.013, 0.044] | within | 1.000 | 1.000 |
| coherent A=0.3 L=5 | e10 coherent sweep | 0.079 [0.052, 0.106] | borderline | 1.000 | 1.000 |
| coherent A=0.025 L=10 | e10 coherent sweep | 0.075 [0.048, 0.108] | borderline | 0.360 | 0.235 |
| coherent A=0.05 L=10 | e10 coherent sweep | 0.062 [0.036, 0.089] | within | 0.932 | 0.865 |
| coherent A=0.1 L=10 | e10 coherent sweep | 0.058 [0.033, 0.086] | within | 1.000 | 1.000 |
| coherent A=0.15 L=10 | e10 coherent sweep | 0.040 [0.021, 0.062] | within | 1.000 | 1.000 |
| coherent A=0.2 L=10 | e10 coherent sweep | 0.032 [0.016, 0.050] | within | 1.000 | 1.000 |
| coherent A=0.3 L=10 | e10 coherent sweep | 0.022 [0.009, 0.038] | within | 1.000 | 1.000 |
| coherent A=0.025 L=20 | e10 coherent sweep | 0.034 [0.014, 0.055] | within | 0.002 | 0.005 |
| coherent A=0.05 L=20 | e10 coherent sweep | 0.037 [0.018, 0.059] | within | 0.028 | 0.000 |
| coherent A=0.1 L=20 | e10 coherent sweep | 0.037 [0.017, 0.060] | within | 0.930 | 0.050 |
| coherent A=0.15 L=20 | e10 coherent sweep | 0.044 [0.023, 0.069] | within | 1.000 | 0.280 |
| coherent A=0.2 L=20 | e10 coherent sweep | 0.044 [0.023, 0.067] | within | 1.000 | 0.945 |
| coherent A=0.3 L=20 | e10 coherent sweep | 0.072 [0.046, 0.101] | borderline | 1.000 | 1.000 |
| held-out A=0.05 L=2 | held-out (outside augmentation range) | 0.037 [0.017, 0.058] | within | 0.096 | 0.015 |
| held-out A=0.1 L=2 | held-out (outside augmentation range) | 0.036 [0.017, 0.058] | within | 1.000 | 0.325 |
| held-out A=0.2 L=2 | held-out (outside augmentation range) | 0.049 [0.026, 0.076] | within | 1.000 | 1.000 |
| held-out A=0.05 L=3 | held-out (outside augmentation range) | 0.036 [0.016, 0.059] | within | 0.118 | 0.005 |
| held-out A=0.1 L=3 | held-out (outside augmentation range) | 0.035 [0.015, 0.056] | within | 1.000 | 0.700 |
| held-out A=0.2 L=3 | held-out (outside augmentation range) | 0.047 [0.025, 0.073] | within | 1.000 | 1.000 |
| held-out A=0.05 L=40 | held-out (outside augmentation range) | 0.042 [0.021, 0.067] | within | 0.024 | 0.015 |
| held-out A=0.1 L=40 | held-out (outside augmentation range) | 0.061 [0.036, 0.089] | within | 0.508 | 0.150 |
| held-out A=0.2 L=40 | held-out (outside augmentation range) | 0.076 [0.048, 0.108] | borderline | 1.000 | 0.825 |
| held-out A=0.05 L=60 | held-out (outside augmentation range) | 0.043 [0.022, 0.067] | within | 0.020 | 0.030 |
| held-out A=0.1 L=60 | held-out (outside augmentation range) | 0.057 [0.032, 0.084] | within | 0.764 | 0.225 |
| held-out A=0.2 L=60 | held-out (outside augmentation range) | 0.116 [0.080, 0.156] | borderline | 1.000 | 0.985 |
| held-out A=0.3 L=10 | held-out (outside augmentation range) | 0.007 [0.001, 0.016] | within | 1.000 | 1.000 |
