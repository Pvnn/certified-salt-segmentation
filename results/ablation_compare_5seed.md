# Loss ablation vs v2_mtl_long_5seed (test split)

Seed columns: mean ± std over 5 seeds (single models). Ensemble: mean probability of the seeds. Δ: ensemble minus reference ensemble, paired image bootstrap 95% CI (B = 2000). Raw probabilities.

| Model set | mAP seeds | HD95 seeds | band ECE % seeds | mAP ens | HD95 ens | ECE % ens | band ECE % ens | Δ mAP [CI] | Δ HD95 [CI] | Δ band ECE [CI] |
|---|---|---|---|---|---|---|---|---|---|---|
| v2_ce_lovasz_long_5seed | 0.790 ± 0.012 | 13.1 ± 1.1 | 7.6 ± 1.2 | 0.810 | 11.6 | 2.38 | 7.5 | +0.004 [-0.006, +0.014] | -0.49 [-1.29, +0.29] | +1.0 [+0.5, +1.5] |
| v2_mtl_long_5seed | 0.790 ± 0.012 | 12.8 ± 0.7 | 6.5 ± 0.7 | 0.806 | 10.7 | 1.43 | 6.5 | reference | reference | reference |
