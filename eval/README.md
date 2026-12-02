# Clean evaluation pipeline

Every number and figure in the paper comes from these scripts.
Each script writes `results/<name>.json` with provenance: git commit and dirty
flag, checkpoint SHA-256, seed, library versions and GPU.

Protocol:
- The checkpoint was selected on the validation split (360 images), so that
  split is used only to fit post-hoc calibrators.
- Every reported metric is computed on the untouched test split (400 images).
- P(salt) is the segmentation head's own probability. Legacy heads end in
  `Softmax(dim=1)`, so the logit is `log p1 - log p0`. v2 heads output raw
  logits, so the logit is `l1 - l0`. The legacy scripts applied a second
  softmax, which confines P(salt) to [0.269, 0.731].

Model sets (`--set`):
- `legacy`: the three original checkpoints (baseline, seed42, seed100). Results
  keep their plain names (`results/calibration.json`, ...).
- `v2_<variant>`: every finished `scripts/train.py` run of that variant, ordered by
  seed. Results are suffixed (`results/calibration_v2_mtl.json`, ...). The
  first member is the primary model (deterministic, MC-dropout and fusion
  analyses); all members form the ensemble.

Scripts (run from this folder; `scripts/run_eval_set.ps1 -Set <set>` in the repo root runs them in order):

| Script | Output |
|---|---|
| `e01_cache_predictions.py --set S` | per-pixel predictions in `results/cache[/S]/` |
| `e02_calibration.py --set S` | calibrators fit on val, metrics on test |
| `e03_throughput.py --set S` | measured FPS and peak VRAM: `throughput_S.json` |
| `e05_uncertainty.py --set S` | AUSE, error AUROC, paired bootstrap + TOST, T ablation |
| `e06_fusion.py --set S --dtm interior/signed` | distance-map fusion curves (alpha chosen on val) |
| `e07_ood.py --set S` | OOD stress test with realistic perturbations and baselines |
| `e10_coherent_noise.py --set S` | coherent-noise severity sweep: mAP, calibration, detection vs amplitude |
| `e11_attribution.py --set S` | Grad-CAM vs HiResCAM at decoder stride 1 and 4 and ViT stride 16 and 32: boundary and salt enrichment, MoRF-LeRF deletion faithfulness (CPU) |
| `e12_mc_mechanism.py --set S` | why MC-dropout MI fails: uncertainty and error vs distance to boundary, logit spread vs magnitude; `Fig_MC_Mechanism.png` (CPU, cache only) |
| `e13_boundary_calibration.py --set S` | calibrators that depend on the distance to the predicted boundary, vs global temperature, with paired bootstrap (CPU, cache only) |
| `e04_figures.py --set S` | calibration figures in `figures[/S]/`, tables in `results/tables[_S].md` |
| `e09_uq_figures.py --set S` | sparsification, T ablation, OOD and coherent-noise figures; `results/uq_tables[_S].md` |
| `e08_ablation.py` | loss-ablation table across all sets, mean ± std over seeds: `results/ablation_table.md` |
| `e14_conformal.py --set S` | conformal risk control and RCPS of the missed-salt fraction (threshold on val, risk on test, 1000 re-splits): `conformal_S.json` (CPU, cache only) |
| `e15_selective.py --set S` | image referral: risk-coverage curves, AURC, paired bootstrap: `selective_S.json` (CPU, cache only) |
| `e16_head_consistency.py --set S` | mask vs signed-distance head agreement as an error signal: `head_consistency_S.json` (CPU, cache only) |
| `e17_shift_gate.py --set S` | shift gate from encoder feature density (Mahalanobis, class-conditional Gaussian, kNN) plus column amplitude; RCPS under shift: `shift_gate_S.json` (GPU) |
| `e18_faithful_attribution.py --set S` | occlusion and RISE with a blurred baseline, deletion with two baselines, model-randomisation sanity checks: `faithful_attribution_S.json` |
| `e19_local_ts.py --set S` | local temperature scaling (small CNN, 5-fold cross-fitting on val) vs global TS: `local_ts_S.json` |
| `e20_f3_prepare.py` | 101 x 101 Zechstein (salt) tiles from the F3 facies benchmark: `data_external/f3_facies/tiles/` (CPU) |
| `e21_f3_zero_shot.py --set S` | zero-shot transfer to F3: segmentation, calibration, shift detection, conformal, referral: `f3_zero_shot_S.json` (GPU) |
| `e22_framework_figures.py --set S [--aug-set A] [--only conformal,selective,...]` | `Fig_Conformal`, `Fig_Selective`, `Fig_Fusion_Alpha`, `Fig_Coherent_Aug` (CPU) |
| `e24_framework_tables.py --set S` | paper tables for F4, F6, F7 and F3 transfer from whichever results exist: `framework_tables_S.md` (CPU) |
| `e25_pipeline_figure.py` | deployment framework diagram (F8): per-tile ensemble → RCPS → referral → output, plus survey monitor → adapt and re-certify: `figures/<set>/Fig_Pipeline.{png,pdf}`; `--conformal`, `--referral`, `--attribution`, `--calibration`, `--with-aug` (CPU) |
| `e27_survey_monitor.py --set S` | F9 survey-level shift monitor (KS tests on batches of tiles vs validation; two-sided per-tile gate): `survey_monitor_S.json` (GPU pass, then CPU) |
| `e28_f3_adapt.py --set S` | F10 few-label adaptation to F3 (K = 25–304 labelled tiles, fine-tune + recalibrate, 3 draws; zero-shot and recalibration-only baselines): `f3_adapt_S.json` (about 1 h GPU) |
| `e29_band_bias.py --set S` | boundary-band logit size and bias towards background; global temperature vs Platt with paired bootstrap: `band_bias_S.json` (CPU, cache only) |
| `e30_f3_recal_cost.py --set S` | precision, predicted salt share and mAP at the TGS-calibrated and F3-recalibrated thresholds on the F3 evaluation volumes: `f3_recal_cost_S.json` (CPU or GPU, a few minutes) |
| `e31_f3_exchangeable.py --set S` | F10b: re-certification after fine-tuning (as e28, K = 100, 304) with calibration tiles from the training volume vs from the evaluation volumes, 200 paired splits: `f3_exchangeable_S.json` (about 1 h GPU) |
| `e23_ablation_compare.py` | loss ablation vs the main model: seed mean ± std, 3-seed ensemble, paired image bootstrap; `ablation_compare.md`, `Fig_Loss_Ablation.png` (GPU once per new set, then CPU) |
| `e32_architecture_figure.py` | network diagram drawn from `src/nets/saltformer.py` and the v2 config: `figures/v2_mtl_long/Fig_Architecture.{png,pdf}` (CPU, no model) |
| `e33_qualitative_figures.py` | real-tile figures (GPU): `Fig_Qualitative_TGS.png` (deployed ensemble: probability, RCPS mask, entropy, occlusion on IoU-ranked test tiles) and `Fig_Qualitative_Shift.png` (clean / coherent noise / F3, analysis vs deployed); tiles chosen by fixed rules |
| `e34_f3_blocked.py --set S` | F3 adaptation and re-certification with spatially blocked, purged splits (protocols P and T); `--save-tiles` keeps per-tile outputs for e51 / e54: `f3_blocked_S.json` (GPU) |
| `e35_monitor_extended.py --set S` | survey monitor and guarantee, extended analyses (GPU feature pass, then CPU) |
| `e36_f3_random_split_control.py --set S` | control for e34 protocol T: the same labelled tiles split at random instead of by section (GPU) |
| `e37_deployed_checks.py --set S` | additional checks of the deployed model from cached outputs: `deployed_checks_S.json` (CPU) |
| `e38_f3_depth_baseline.py` | image-blind depth-only baseline for the F3 re-certification (CPU) |
| `e39_clean_protocol.py` | clean protocol: separate model-selection, calibration and test parts; accuracy, calibration, RCPS/CRC and monitors (GPU, then CPU) |
| `e40_cost_baselines.py` | cost of the missed-salt certificate against simple threshold and dilation rules (CPU, cache only) |
| `e41_f3_section_level.py` | F3 re-certification with the inline section as calibration unit and a contiguous hold-out (GPU) |
| `e42_mmd_monitor_final.py` | final survey monitor: MMD test on seven standardized per-tile statistics (CPU) |
| `e43_cpu_throughput.py` | CPU throughput of the deployed model |
| `e44_split_coverage.py` | salt-coverage distribution per part of the default and the clean split (CPU) |
| `e45_clean_conformal_file.py` | writes the clean-protocol conformal file in the layout e34 reads (CPU) |
| `e46_mmd_partial_shift.py` | partial shift (part of each batch shifted) with the final monitor (CPU) |
| `e47_tgs_shift_adapt.py` | adaptation and re-certification under the harmful synthetic shifts on TGS (GPU, about 2.5 h) |
| `e48_clean_monitor.py` | fixed MMD monitor on the clean protocol, including band-limited noise: `clean_monitor_<set>.json` (GPU, then CPU) |
| `e49_f3_zero_shot_variants.py` | zero-shot F3 under other vertical sampling and amplitude mappings (GPU inference) |
| `e50_clean_monitor_figure.py` | alarm rate against missed salt on the clean protocol: `figures/Fig_Clean_Monitor.png` (CPU) |
| `e51_cpu_checks.py <part>` | further analyses from cached outputs: `cpu_checks_<part>.json` (CPU) |
| `e52_calibrator_paired.py` | paired bootstrap differences between the post-hoc calibrators: `calibrator_paired_<set>.json` (CPU) |
| `e53_physical_shifts.py` | phase rotation, vertical band-pass and vertical resampling for the fixed monitor, clean protocol (GPU, then CPU) |
| `e54_cpu_checks2.py <part>` | further analyses from cached outputs: `cpu_checks2_<part>.json` (CPU) |
| `e55_cpu_checks3.py <part>` | further analyses from cached outputs: `cpu_checks3_<part>.json` (CPU) |

Retraining (corrected heads): `scripts/run_v2_sweep.ps1` in the repo root (about 1 h per run).
