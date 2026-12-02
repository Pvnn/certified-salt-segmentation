# Fixed MMD monitor on the clean protocol

Reference: clean calibration part (300 tiles). Clean test false alarms: 3/1000 = 0.003 [0.001, 0.009].

| condition | group | missed @0.107 [95%] | verdict | missed @0.215 [95%] | verdict | alarm rate [Wilson 95%] |
|---|---|---|---|---|---|---|
| legacy_band | e07 perturbation | 0.043 [0.024, 0.065] | within | 0.097 [0.066, 0.131] | borderline | 1.000 [0.992, 1.000] |
| dead_traces | e07 perturbation | 0.040 [0.019, 0.065] | within | 0.080 [0.050, 0.112] | borderline | 1.000 [0.992, 1.000] |
| shadow_zone | e07 perturbation | 0.046 [0.028, 0.066] | within | 0.107 [0.076, 0.140] | borderline | 1.000 [0.992, 1.000] |
| footprint | e07 perturbation | 0.058 [0.033, 0.088] | within | 0.143 [0.105, 0.184] | harmful | 1.000 [0.992, 1.000] |
| coherent_noise | e07 perturbation | 0.042 [0.023, 0.064] | within | 0.162 [0.124, 0.207] | harmful | 1.000 [0.992, 1.000] |
| random_noise | e07 perturbation | 0.312 [0.256, 0.366] | harmful | 0.565 [0.500, 0.626] | harmful | 1.000 [0.992, 1.000] |
| coherent A=0.025 L=5 | e10 coherent sweep | 0.081 [0.054, 0.112] | borderline | 0.173 [0.131, 0.220] | harmful | 0.764 [0.725, 0.799] |
| coherent A=0.05 L=5 | e10 coherent sweep | 0.044 [0.023, 0.068] | within | 0.151 [0.110, 0.194] | harmful | 0.994 [0.983, 0.998] |
| coherent A=0.1 L=5 | e10 coherent sweep | 0.035 [0.017, 0.054] | within | 0.146 [0.107, 0.189] | harmful | 1.000 [0.992, 1.000] |
| coherent A=0.15 L=5 | e10 coherent sweep | 0.024 [0.010, 0.041] | within | 0.161 [0.120, 0.205] | harmful | 1.000 [0.992, 1.000] |
| coherent A=0.2 L=5 | e10 coherent sweep | 0.027 [0.012, 0.044] | within | 0.197 [0.152, 0.245] | harmful | 1.000 [0.992, 1.000] |
| coherent A=0.3 L=5 | e10 coherent sweep | 0.079 [0.053, 0.108] | borderline | 0.372 [0.315, 0.425] | harmful | 1.000 [0.992, 1.000] |
| coherent A=0.025 L=10 | e10 coherent sweep | 0.075 [0.046, 0.107] | borderline | 0.163 [0.122, 0.204] | harmful | 0.294 [0.256, 0.335] |
| coherent A=0.05 L=10 | e10 coherent sweep | 0.062 [0.038, 0.091] | within | 0.180 [0.136, 0.228] | harmful | 0.858 [0.825, 0.886] |
| coherent A=0.1 L=10 | e10 coherent sweep | 0.058 [0.035, 0.085] | within | 0.147 [0.107, 0.189] | harmful | 1.000 [0.992, 1.000] |
| coherent A=0.15 L=10 | e10 coherent sweep | 0.040 [0.021, 0.062] | within | 0.157 [0.119, 0.200] | harmful | 1.000 [0.992, 1.000] |
| coherent A=0.2 L=10 | e10 coherent sweep | 0.032 [0.016, 0.052] | within | 0.169 [0.127, 0.213] | harmful | 1.000 [0.992, 1.000] |
| coherent A=0.3 L=10 | e10 coherent sweep | 0.022 [0.009, 0.037] | within | 0.161 [0.119, 0.205] | harmful | 1.000 [0.992, 1.000] |
| coherent A=0.025 L=20 | e10 coherent sweep | 0.034 [0.015, 0.055] | within | 0.093 [0.062, 0.126] | borderline | 0.008 [0.003, 0.020] |
| coherent A=0.05 L=20 | e10 coherent sweep | 0.037 [0.018, 0.059] | within | 0.100 [0.066, 0.136] | borderline | 0.012 [0.006, 0.026] |
| coherent A=0.1 L=20 | e10 coherent sweep | 0.037 [0.017, 0.061] | within | 0.104 [0.069, 0.139] | borderline | 0.016 [0.008, 0.031] |
| coherent A=0.15 L=20 | e10 coherent sweep | 0.044 [0.023, 0.068] | within | 0.110 [0.075, 0.147] | borderline | 0.224 [0.190, 0.263] |
| coherent A=0.2 L=20 | e10 coherent sweep | 0.044 [0.023, 0.069] | within | 0.127 [0.090, 0.166] | borderline | 0.966 [0.946, 0.979] |
| coherent A=0.3 L=20 | e10 coherent sweep | 0.072 [0.044, 0.101] | borderline | 0.155 [0.114, 0.200] | harmful | 1.000 [0.992, 1.000] |
| held-out A=0.05 L=2 | held-out coherent (outside augmentation range) | 0.037 [0.017, 0.058] | within | 0.098 [0.065, 0.135] | borderline | 0.010 [0.004, 0.023] |
| held-out A=0.1 L=2 | held-out coherent (outside augmentation range) | 0.036 [0.017, 0.059] | within | 0.102 [0.069, 0.139] | borderline | 0.306 [0.267, 0.348] |
| held-out A=0.2 L=2 | held-out coherent (outside augmentation range) | 0.049 [0.025, 0.076] | within | 0.109 [0.075, 0.145] | borderline | 1.000 [0.992, 1.000] |
| held-out A=0.05 L=3 | held-out coherent (outside augmentation range) | 0.036 [0.017, 0.059] | within | 0.095 [0.062, 0.132] | borderline | 0.010 [0.004, 0.023] |
| held-out A=0.1 L=3 | held-out coherent (outside augmentation range) | 0.035 [0.017, 0.057] | within | 0.111 [0.078, 0.150] | borderline | 0.680 [0.638, 0.719] |
| held-out A=0.2 L=3 | held-out coherent (outside augmentation range) | 0.047 [0.025, 0.072] | within | 0.129 [0.091, 0.173] | borderline | 1.000 [0.992, 1.000] |
| held-out A=0.05 L=40 | held-out coherent (outside augmentation range) | 0.042 [0.020, 0.069] | within | 0.094 [0.061, 0.128] | borderline | 0.016 [0.008, 0.031] |
| held-out A=0.1 L=40 | held-out coherent (outside augmentation range) | 0.061 [0.036, 0.089] | within | 0.125 [0.089, 0.164] | borderline | 0.184 [0.152, 0.220] |
| held-out A=0.2 L=40 | held-out coherent (outside augmentation range) | 0.076 [0.048, 0.108] | borderline | 0.169 [0.128, 0.212] | harmful | 0.816 [0.780, 0.848] |
| held-out A=0.05 L=60 | held-out coherent (outside augmentation range) | 0.043 [0.022, 0.067] | within | 0.093 [0.061, 0.128] | borderline | 0.016 [0.008, 0.031] |
| held-out A=0.1 L=60 | held-out coherent (outside augmentation range) | 0.057 [0.033, 0.085] | within | 0.122 [0.086, 0.162] | borderline | 0.278 [0.241, 0.319] |
| held-out A=0.2 L=60 | held-out coherent (outside augmentation range) | 0.116 [0.081, 0.156] | borderline | 0.200 [0.155, 0.247] | harmful | 0.952 [0.930, 0.968] |
| held-out A=0.3 L=10 | held-out coherent (outside augmentation range) | 0.007 [0.001, 0.016] | within | 0.129 [0.093, 0.169] | borderline | 1.000 [0.992, 1.000] |
| band noise A=0.05 L=4 | band-limited noise (new) | 0.125 [0.088, 0.165] | borderline | 0.337 [0.281, 0.395] | harmful | 1.000 [0.992, 1.000] |
| band noise A=0.1 L=4 | band-limited noise (new) | 0.398 [0.341, 0.456] | harmful | 0.708 [0.653, 0.766] | harmful | 1.000 [0.992, 1.000] |
| band noise A=0.2 L=4 | band-limited noise (new) | 0.802 [0.757, 0.847] | harmful | 0.988 [0.974, 0.998] | harmful | 1.000 [0.992, 1.000] |
| band noise A=0.3 L=4 | band-limited noise (new) | 0.902 [0.870, 0.932] | harmful | 0.996 [0.989, 1.000] | harmful | 1.000 [0.992, 1.000] |
| band noise A=0.05 L=10 | band-limited noise (new) | 0.381 [0.328, 0.435] | harmful | 0.599 [0.543, 0.656] | harmful | 1.000 [0.992, 1.000] |
| band noise A=0.1 L=10 | band-limited noise (new) | 0.757 [0.709, 0.803] | harmful | 0.930 [0.900, 0.956] | harmful | 1.000 [0.992, 1.000] |
| band noise A=0.2 L=10 | band-limited noise (new) | 0.959 [0.938, 0.978] | harmful | 1.000 [1.000, 1.000] | harmful | 1.000 [0.992, 1.000] |
| band noise A=0.3 L=10 | band-limited noise (new) | 0.943 [0.920, 0.963] | harmful | 0.998 [0.995, 1.000] | harmful | 1.000 [0.992, 1.000] |
| band noise A=0.05 L=25 | band-limited noise (new) | 0.044 [0.023, 0.071] | within | 0.101 [0.067, 0.137] | borderline | 0.020 [0.011, 0.036] |
| band noise A=0.1 L=25 | band-limited noise (new) | 0.051 [0.028, 0.075] | within | 0.126 [0.088, 0.166] | borderline | 0.106 [0.082, 0.136] |
| band noise A=0.2 L=25 | band-limited noise (new) | 0.093 [0.065, 0.126] | borderline | 0.223 [0.179, 0.268] | harmful | 1.000 [0.992, 1.000] |
| band noise A=0.3 L=25 | band-limited noise (new) | 0.194 [0.157, 0.231] | harmful | 0.408 [0.362, 0.455] | harmful | 1.000 [0.992, 1.000] |

## Surveys

| m | rule | clean false alarm [Wilson 95%] |
|---|---|---|
| 10 | per_batch_0.01 | 0.027 [0.019, 0.039] |
| 10 | bonferroni_0.01/10 | 0.001 [0.000, 0.006] |
| 10 | two_consecutive_0.01 | 0.000 [0.000, 0.004] |
| 20 | per_batch_0.01 | 0.054 [0.037, 0.077] |
| 20 | bonferroni_0.01/20 | 0.002 [0.000, 0.011] |
| 20 | two_consecutive_0.01 | 0.000 [0.000, 0.008] |

| condition | m | per batch | Bonferroni | two consecutive (rate / mean delay) |
|---|---|---|---|---|
| legacy_band | 10 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 2.00 |
| legacy_band | 20 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 2.00 |
| dead_traces | 10 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 2.00 |
| dead_traces | 20 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 2.00 |
| shadow_zone | 10 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 2.00 |
| shadow_zone | 20 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 2.00 |
| footprint | 10 | 1.00 / 1.00 | 1.00 / 1.01 | 1.00 / 2.00 |
| footprint | 20 | 1.00 / 1.00 | 1.00 / 1.01 | 1.00 / 2.00 |
| coherent_noise | 10 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 2.00 |
| coherent_noise | 20 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 2.00 |
| random_noise | 10 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 2.00 |
| random_noise | 20 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 2.00 |
| coherent A=0.025 L=5 | 10 | 1.00 / 1.45 | 0.98 / 2.81 | 0.97 / 3.26 |
| coherent A=0.025 L=5 | 20 | 1.00 / 1.54 | 0.98 / 3.98 | 1.00 / 3.76 |
| coherent A=0.05 L=5 | 10 | 1.00 / 1.00 | 1.00 / 1.02 | 1.00 / 2.00 |
| coherent A=0.05 L=5 | 20 | 1.00 / 1.00 | 1.00 / 1.09 | 1.00 / 2.00 |
| coherent A=0.1 L=5 | 10 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 2.00 |
| coherent A=0.1 L=5 | 20 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 2.00 |
| coherent A=0.15 L=5 | 10 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 2.00 |
| coherent A=0.15 L=5 | 20 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 2.00 |
| coherent A=0.2 L=5 | 10 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 2.00 |
| coherent A=0.2 L=5 | 20 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 2.00 |
| coherent A=0.3 L=5 | 10 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 2.00 |
| coherent A=0.3 L=5 | 20 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 2.00 |
| coherent A=0.025 L=10 | 10 | 0.96 / 3.51 | 0.43 / 5.24 | 0.39 / 5.51 |
| coherent A=0.025 L=10 | 20 | 1.00 / 3.92 | 0.39 / 9.67 | 0.66 / 9.35 |
| coherent A=0.05 L=10 | 10 | 1.00 / 1.17 | 0.99 / 2.07 | 1.00 / 2.54 |
| coherent A=0.05 L=10 | 20 | 1.00 / 1.18 | 1.00 / 3.19 | 1.00 / 2.46 |
| coherent A=0.1 L=10 | 10 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 2.00 |
| coherent A=0.1 L=10 | 20 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 2.00 |
| coherent A=0.15 L=10 | 10 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 2.00 |
| coherent A=0.15 L=10 | 20 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 2.00 |
| coherent A=0.2 L=10 | 10 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 2.00 |
| coherent A=0.2 L=10 | 20 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 2.00 |
| coherent A=0.3 L=10 | 10 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 2.00 |
| coherent A=0.3 L=10 | 20 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 2.00 |
| coherent A=0.025 L=20 | 10 | 0.01 / 5.00 | 0.00 / - | 0.00 / - |
| coherent A=0.025 L=20 | 20 | 0.02 / 11.50 | 0.00 / - | 0.00 / - |
| coherent A=0.05 L=20 | 10 | 0.09 / 5.83 | 0.01 / 9.00 | 0.00 / - |
| coherent A=0.05 L=20 | 20 | 0.16 / 9.12 | 0.00 / - | 0.00 / - |
| coherent A=0.1 L=20 | 10 | 0.24 / 5.31 | 0.03 / 3.50 | 0.01 / 3.00 |
| coherent A=0.1 L=20 | 20 | 0.41 / 10.02 | 0.03 / 12.67 | 0.01 / 3.00 |
| coherent A=0.15 L=20 | 10 | 0.88 / 3.59 | 0.15 / 4.67 | 0.23 / 5.68 |
| coherent A=0.15 L=20 | 20 | 0.99 / 4.32 | 0.11 / 9.64 | 0.40 / 9.68 |
| coherent A=0.2 L=20 | 10 | 1.00 / 1.06 | 1.00 / 1.80 | 1.00 / 2.16 |
| coherent A=0.2 L=20 | 20 | 1.00 / 1.06 | 0.99 / 2.64 | 1.00 / 2.12 |
| coherent A=0.3 L=20 | 10 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 2.00 |
| coherent A=0.3 L=20 | 20 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 2.00 |
| held-out A=0.05 L=2 | 10 | 0.07 / 6.07 | 0.01 / 4.50 | 0.00 / - |
| held-out A=0.05 L=2 | 20 | 0.15 / 12.07 | 0.00 / - | 0.00 / - |
| held-out A=0.1 L=2 | 10 | 0.92 / 3.51 | 0.18 / 5.56 | 0.29 / 5.31 |
| held-out A=0.1 L=2 | 20 | 1.00 / 4.03 | 0.16 / 9.69 | 0.54 / 9.11 |
| held-out A=0.2 L=2 | 10 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 2.00 |
| held-out A=0.2 L=2 | 20 | 1.00 / 1.00 | 1.00 / 1.01 | 1.00 / 2.00 |
| held-out A=0.05 L=3 | 10 | 0.07 / 6.07 | 0.01 / 5.00 | 0.01 / 5.00 |
| held-out A=0.05 L=3 | 20 | 0.14 / 11.79 | 0.02 / 10.00 | 0.01 / 5.00 |
| held-out A=0.1 L=3 | 10 | 1.00 / 1.51 | 0.89 / 3.79 | 0.98 / 3.64 |
| held-out A=0.1 L=3 | 20 | 1.00 / 1.45 | 0.87 / 6.53 | 1.00 / 3.55 |
| held-out A=0.2 L=3 | 10 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 2.00 |
| held-out A=0.2 L=3 | 20 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 2.00 |
| held-out A=0.05 L=40 | 10 | 0.13 / 6.23 | 0.01 / 10.00 | 0.00 / - |
| held-out A=0.05 L=40 | 20 | 0.26 / 11.23 | 0.00 / - | 0.00 / - |
| held-out A=0.1 L=40 | 10 | 0.79 / 4.68 | 0.20 / 5.41 | 0.12 / 6.08 |
| held-out A=0.1 L=40 | 20 | 0.94 / 6.01 | 0.17 / 11.88 | 0.24 / 8.75 |
| held-out A=0.2 L=40 | 10 | 1.00 / 1.31 | 0.96 / 3.33 | 1.00 / 3.02 |
| held-out A=0.2 L=40 | 20 | 1.00 / 1.28 | 0.95 / 6.35 | 1.00 / 2.87 |
| held-out A=0.05 L=60 | 10 | 0.15 / 4.63 | 0.03 / 4.50 | 0.00 / - |
| held-out A=0.05 L=60 | 20 | 0.28 / 9.93 | 0.04 / 5.50 | 0.00 / - |
| held-out A=0.1 L=60 | 10 | 0.92 / 3.90 | 0.32 / 5.35 | 0.35 / 5.89 |
| held-out A=0.1 L=60 | 20 | 1.00 / 4.87 | 0.35 / 9.91 | 0.54 / 9.26 |
| held-out A=0.2 L=60 | 10 | 1.00 / 1.06 | 1.00 / 1.84 | 1.00 / 2.19 |
| held-out A=0.2 L=60 | 20 | 1.00 / 1.05 | 1.00 / 3.25 | 1.00 / 2.24 |
| held-out A=0.3 L=10 | 10 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 2.00 |
| held-out A=0.3 L=10 | 20 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 2.00 |
| band noise A=0.05 L=4 | 10 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 2.00 |
| band noise A=0.05 L=4 | 20 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 2.00 |
| band noise A=0.1 L=4 | 10 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 2.00 |
| band noise A=0.1 L=4 | 20 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 2.00 |
| band noise A=0.2 L=4 | 10 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 2.00 |
| band noise A=0.2 L=4 | 20 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 2.00 |
| band noise A=0.3 L=4 | 10 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 2.00 |
| band noise A=0.3 L=4 | 20 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 2.00 |
| band noise A=0.05 L=10 | 10 | 1.00 / 1.00 | 1.00 / 1.04 | 1.00 / 2.00 |
| band noise A=0.05 L=10 | 20 | 1.00 / 1.00 | 1.00 / 1.26 | 1.00 / 2.00 |
| band noise A=0.1 L=10 | 10 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 2.00 |
| band noise A=0.1 L=10 | 20 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 2.00 |
| band noise A=0.2 L=10 | 10 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 2.00 |
| band noise A=0.2 L=10 | 20 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 2.00 |
| band noise A=0.3 L=10 | 10 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 2.00 |
| band noise A=0.3 L=10 | 20 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 2.00 |
| band noise A=0.05 L=25 | 10 | 0.09 / 5.28 | 0.01 / 7.50 | 0.00 / - |
| band noise A=0.05 L=25 | 20 | 0.17 / 10.76 | 0.01 / 9.00 | 0.00 / - |
| band noise A=0.1 L=25 | 10 | 0.47 / 4.81 | 0.06 / 4.82 | 0.04 / 4.75 |
| band noise A=0.1 L=25 | 20 | 0.73 / 9.07 | 0.09 / 9.78 | 0.08 / 11.00 |
| band noise A=0.2 L=25 | 10 | 1.00 / 1.00 | 1.00 / 1.01 | 1.00 / 2.00 |
| band noise A=0.2 L=25 | 20 | 1.00 / 1.00 | 1.00 / 1.02 | 1.00 / 2.00 |
| band noise A=0.3 L=25 | 10 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 2.00 |
| band noise A=0.3 L=25 | 20 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 2.00 |

Held-out-half reference (200 halvings, reference 150 tiles): false alarms on the other half 0.006 [0.0027526315709082315, 0.013028344232445605], on clean test 0.001 [0.0001765418290572713, 0.0056427029601604705].

Runtime 28.4 min.
