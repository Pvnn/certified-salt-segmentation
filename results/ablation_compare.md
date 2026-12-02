# Loss ablation vs v2_mtl_long (test split)

Seed columns: mean ± std over 3 seeds (single models). Ensemble: mean probability of the seeds. Δ: ensemble minus reference ensemble, paired image bootstrap 95% CI (B = 2000). Raw probabilities.

| Model set | mAP seeds | HD95 seeds | band ECE % seeds | mAP ens | HD95 ens | ECE % ens | band ECE % ens | Δ mAP [CI] | Δ HD95 [CI] | Δ band ECE [CI] |
|---|---|---|---|---|---|---|---|---|---|---|
| CE | 0.757 ± 0.002 | 16.8 ± 0.8 | 10.2 ± 1.6 | 0.771 | 15.8 | 1.62 | 9.3 | -0.035 [-0.054, -0.017] | +4.07 [+2.42, +5.86] | +2.6 [+1.6, +3.6] |
| CE + Lovász | 0.785 ± 0.013 | 13.6 ± 1.0 | 7.8 ± 1.7 | 0.800 | 11.5 | 2.27 | 7.7 | -0.006 [-0.018, +0.006] | +0.79 [-0.24, +1.86] | +1.0 [+0.3, +1.7] |
| Multi-task, CE mask loss | 0.781 ± 0.019 | 14.1 ± 2.6 | 10.0 ± 1.5 | 0.798 | 12.9 | 1.72 | 9.1 | -0.008 [-0.023, +0.008] | +1.74 [+0.06, +3.71] | +2.4 [+1.6, +3.4] |
| Multi-task (main) | 0.794 ± 0.012 | 12.4 ± 0.4 | 6.7 ± 0.5 | 0.806 | 10.2 | 1.23 | 6.7 | reference | reference | reference |
| Multi-task + noise aug. | 0.785 ± 0.004 | 13.3 ± 0.8 | 6.6 ± 0.6 | 0.800 | 12.7 | 1.50 | 6.5 | -0.006 [-0.016, +0.005] | +1.62 [+0.34, +3.01] | -0.2 [-0.9, +0.5] |
