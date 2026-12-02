# Certify, Monitor, Adapt, Re-Certify: Statistical Guarantees for Trustworthy Seismic Salt Segmentation

Code, results and figures for the paper of the same title.

A small ensemble of transformer segmentation networks (SegFormer-style, MiT-B0 encoder,
multi-task heads) is wrapped in a four-step framework:

1. **Certify.** A conformal threshold (RCPS or CRC) limits the average share of salt missed
   per salt-bearing image to a chosen target, with high probability, for images that
   resemble the calibration images.
2. **Monitor.** An MMD two-sample test on seven per-tile statistics checks each new survey,
   batch by batch, for a change in the input.
3. **Adapt.** After an alarm, about 100 labelled tiles from the new survey fine-tune the
   ensemble.
4. **Re-certify.** Labelled tiles held back from fine-tuning set a new threshold.

The guarantee covers missed salt, not false salt, so the framework is meant for screening.

## Repository layout

```
src/        model (nets/saltformer.py), training module (mt_module.py), data module and splits
scripts/    train.py and the PowerShell queues that run training and evaluation in order
eval/       e01 ... e55: every analysis in the paper; eval/README.md lists what each writes
results/    JSON and Markdown outputs of the eval scripts (with provenance), training run records
figures/    figures written by the eval scripts, one folder per model set
```

Large or re-creatable files are not in the repository: data, checkpoints, the per-pixel
prediction cache (`results/cache/`, rebuilt by `eval/e01_cache_predictions.py`) and logs.

## Environment

Tested on Windows with Python 3.13, PyTorch 2.6 (CUDA 12.4), PyTorch Lightning 2.4,
segmentation-models-pytorch 0.3.3 and one NVIDIA RTX 4050 Laptop GPU (6 GB).

```powershell
git clone https://github.com/Pvnn/certified-salt-segmentation.git
cd certified-salt-segmentation
python -m venv env
.\env\Scripts\pip install -r requirements.txt
```

All commands below are for PowerShell from the repository root.

## Data

**TGS Salt Identification Challenge** (2018). Download `train.zip`, `train.csv` and
`depths.csv` from the competition page and arrange them as

```
data/train.csv
data/depths.csv
data/train/images/<id>.png
data/train/masks/<id>.png
```

Only the 4000 labelled training images are used. Two splits are implemented in
`src/datasets/salt_data_module.py`:

- `default`: 3240 training, 360 validation, 400 test images (`random_state = 42`).
- `clean` (`SALT_SPLIT=clean`): four disjoint parts, 3000 training, 300 model selection,
  300 calibration and 400 test images, stratified by salt coverage. Model selection,
  calibration and test never share an image.

**Netherlands F3 facies benchmark** (Alaudah et al., 2019; Zenodo record 3755060, MIT
licence). Download `data.zip` to `data_external/f3_facies/raw/`, unpack it to
`data_external/f3_facies/extracted/`, then cut the tiles with
`python eval/e20_f3_prepare.py`.

## Training

```powershell
# every variant, 3 seeds each, long recipe, followed by the evaluation chain
powershell -ExecutionPolicy Bypass -File .\scripts\run_v2_pipeline.ps1 -Recipe long
# one run
.\env\Scripts\python scripts\train.py --variant mtl_cnaug --seed 0 --recipe long
```

| Variant | Model | Model set |
|---|---|---|
| `mtl_cnaug` | deployed model: cross-entropy + Lovász mask loss, deep supervision, edge and signed-distance heads, coherent-noise augmentation | `v2_mtl_cnaug_long` |
| `mtl` | the same without coherent-noise augmentation | `v2_mtl_long` |
| `mtl_svls` | `mtl` with spatially varying label smoothing | `v2_mtl_svls_long` |
| `ce`, `ce_lovasz`, `mtl_ce` | loss ablation | `v2_<variant>_long` |

The models of the clean protocol (`v2_mtl_cnaug_long_clean`, seeds 0, 1, 2) are trained and
evaluated by `scripts\run_clean_protocol.ps1`. Checkpoints are written to `checkpoints/v2/`.

## Evaluation

`scripts\run_eval_set.ps1 -Set <model set>` runs the core chain for one model set (cache,
calibration, uncertainty, fusion, perturbations, figures and tables). The framework
experiments have their own queues in `scripts/`, for example:

| Queue | What it runs |
|---|---|
| `run_clean_protocol.ps1` | clean split: training, certification, monitors (`e39`) |
| `run_clean_monitor.ps1` | fixed MMD monitor on the clean protocol (`e48`) |
| `run_physical_shifts.ps1` | phase rotation, band-pass and vertical resampling shifts (`e53`) |
| `run_tgs_shift_adapt.ps1` | adaptation and re-certification under synthetic shifts on TGS (`e47`) |
| `run_f3_zero_shot.ps1`, `run_f3_section_level.ps1`, `run_f3_clean.ps1` | F3 transfer and section-level re-certification (`e21`, `e41`, ...) |

Single scripts run from `eval/`, e.g. `..\env\Scripts\python e14_conformal.py --set v2_mtl_cnaug_long`.
CPU-only analyses read the prediction cache and do not need the GPU. `eval/README.md`
describes every script and its output file.

Each results JSON records the git commit, checkpoint SHA-256, seeds, library versions and
GPU. Seeds are fixed for training, MC-dropout passes, bootstraps and re-splits; cuDNN is
not forced to be deterministic, so retraining reproduces the numbers up to GPU run-to-run
variation.

## Citation

The citation will be added when the paper is published.

## License

MIT, see [LICENSE](LICENSE). The TGS and F3 data keep their own terms.
