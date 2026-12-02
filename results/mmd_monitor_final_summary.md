# Final survey monitor: MMD on seven standardized statistics

Model set `v2_mtl_cnaug_long`; n = 50; level 0.01; 200 permutations (refined to 2000 for the survey analysis); fresh seed 42.

## (1) Per-batch false alarms and power

Clean TGS test: 18/1000 = 0.018, Wilson 95% [0.011, 0.028]; pool bootstrap (200 pools x 200 batches) mean 0.024, 95% [0.000, 0.085].

| condition | e35 verdict | missed salt | MMD7 alarm rate (500 batches) | Wilson 95% |
|---|---|---|---|---|
| legacy_band | inconclusive | 0.078 | 1.000 | [0.992, 1.000] |
| dead_traces | holds | 0.067 | 1.000 | [0.992, 1.000] |
| shadow_zone | inconclusive | 0.098 | 1.000 | [0.992, 1.000] |
| footprint | inconclusive | 0.111 | 1.000 | [0.992, 1.000] |
| coherent_noise | broken | 0.142 | 1.000 | [0.992, 1.000] |
| random_noise | broken | 0.517 | 1.000 | [0.992, 1.000] |
| coherent A=0.025 L=5 | broken | 0.144 | 0.990 | [0.977, 0.996] |
| coherent A=0.05 L=5 | inconclusive | 0.127 | 1.000 | [0.992, 1.000] |
| coherent A=0.1 L=5 | inconclusive | 0.109 | 1.000 | [0.992, 1.000] |
| coherent A=0.15 L=5 | inconclusive | 0.104 | 1.000 | [0.992, 1.000] |
| coherent A=0.2 L=5 | inconclusive | 0.102 | 1.000 | [0.992, 1.000] |
| coherent A=0.3 L=5 | broken | 0.276 | 1.000 | [0.992, 1.000] |
| coherent A=0.025 L=10 | broken | 0.150 | 0.592 | [0.548, 0.634] |
| coherent A=0.05 L=10 | broken | 0.154 | 0.982 | [0.966, 0.991] |
| coherent A=0.1 L=10 | broken | 0.152 | 1.000 | [0.992, 1.000] |
| coherent A=0.15 L=10 | broken | 0.145 | 1.000 | [0.992, 1.000] |
| coherent A=0.2 L=10 | broken | 0.170 | 1.000 | [0.992, 1.000] |
| coherent A=0.3 L=10 | broken | 0.281 | 1.000 | [0.992, 1.000] |
| coherent A=0.025 L=20 | inconclusive | 0.083 | 0.000 | [0.000, 0.008] |
| coherent A=0.05 L=20 | inconclusive | 0.083 | 0.014 | [0.007, 0.029] |
| coherent A=0.1 L=20 | inconclusive | 0.094 | 0.058 | [0.041, 0.082] |
| coherent A=0.15 L=20 | inconclusive | 0.108 | 0.426 | [0.383, 0.470] |
| coherent A=0.2 L=20 | inconclusive | 0.103 | 0.986 | [0.971, 0.993] |
| coherent A=0.3 L=20 | broken | 0.156 | 1.000 | [0.992, 1.000] |

By verdict: broken: 11 conditions, mean alarm rate 0.960, min 0.592, detected (rate >= 0.9) 10; inconclusive: 12 conditions, mean alarm rate 0.707, min 0.000, detected (rate >= 0.9) 8; holds: 1 conditions, mean alarm rate 1.000, min 1.000, detected (rate >= 0.9) 1

## (2) Survey-level control

| m | rule | clean false alarm (Wilson 95%) | harmful: mean detection | harmful: min detection | harmful: mean delay (batches) |
|---|---|---|---|---|---|
| 10 | per_batch_0.01 | 0.095 [0.078, 0.115] | 1.000 | 1.000 | 1.07 |
| 10 | bonferroni_0.01/10 | 0.018 [0.011, 0.028] | 0.994 | 0.930 | 1.25 |
| 10 | two_consecutive_0.01 | 0.001 [0.000, 0.006] | 0.995 | 0.945 | 2.20 |
| 20 | per_batch_0.01 | 0.182 [0.151, 0.218] | 1.000 | 1.000 | 1.06 |
| 20 | bonferroni_0.01/20 | 0.020 [0.011, 0.036] | 0.998 | 0.980 | 1.56 |
| 20 | two_consecutive_0.01 | 0.002 [0.000, 0.011] | 1.000 | 1.000 | 2.23 |

Per harmful condition (m = 20): detection rate / mean delay in batches

| condition | per batch | Bonferroni | two consecutive |
|---|---|---|---|
| coherent_noise | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 2.00 |
| random_noise | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 2.00 |
| coherent A=0.025 L=5 | 1.00 / 1.00 | 1.00 / 1.26 | 1.00 / 2.08 |
| coherent A=0.3 L=5 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 2.00 |
| coherent A=0.025 L=10 | 1.00 / 1.63 | 0.98 / 6.51 | 1.00 / 4.36 |
| coherent A=0.05 L=10 | 1.00 / 1.00 | 1.00 / 1.36 | 1.00 / 2.08 |
| coherent A=0.1 L=10 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 2.00 |
| coherent A=0.15 L=10 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 2.00 |
| coherent A=0.2 L=10 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 2.00 |
| coherent A=0.3 L=10 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 2.00 |
| coherent A=0.3 L=20 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 2.00 |

## (3) F3, zero-shot: contiguous-section vs random batches

Random batches from all 588 tiles: alarm rate 1.000.

| volume / orientation | tiles | contiguous windows | contiguous alarm rate | random alarm rate |
|---|---|---|---|---|
| test1_inline | 101 | 52 | 1.000 | 1.000 |
| test1_crossline | 50 | 1 | 1.000 | 1.000 |
| test2_inline | 54 | 5 | 1.000 | 1.000 |
| test2_crossline | 79 | 30 | 1.000 | 1.000 |
| train_inline | 164 | 115 | 1.000 | 1.000 |
| train_crossline | 140 | 91 | 1.000 | 1.000 |

Runtime 18.8 min.
