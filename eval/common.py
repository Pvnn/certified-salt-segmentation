"""Shared utilities for the clean evaluation pipeline.

Protocol (fixed for every eval/ script):
  * the checkpoint was selected on the validation split (val_mAP), so the
    validation split is used ONLY to fit post-hoc calibrators;
  * every reported metric is computed on the untouched test split;
  * probabilities are the segmentation head's own softmax output. The head
    already ends in Softmax(dim=1), so the logit is z = log p1 - log p0.
    (The legacy scripts applied a second softmax, which confines P(salt)
    to [sigmoid(-1), sigmoid(1)] = [0.269, 0.731].)
"""
import hashlib
import json
import os
import platform
import subprocess
import sys
from datetime import datetime, timezone

import numpy as np
import torch
import yaml
from scipy.ndimage import distance_transform_edt
from skimage.segmentation import find_boundaries

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.datasets.salt_data_module import SaltDataModule  # noqa: E402
from src.mt_module import MultiTaskModule  # noqa: E402

RESULTS_DIR = os.path.join(ROOT, 'results')
CACHE_DIR = os.path.join(RESULTS_DIR, 'cache')

CHECKPOINTS = {
    'baseline': os.path.join(ROOT, 'checkpoints', 'mit_b0-baseline-epoch=43-val_mAP=0.8375.ckpt'),
    'seed42': os.path.join(ROOT, 'checkpoints', 'mit_b0-seed42-epoch=47-val_mAP=0.8308.ckpt'),
    'seed100': os.path.join(ROOT, 'checkpoints', 'mit_b0-seed100-epoch=48-val_mAP=0.8319.ckpt'),
}

EPS = 1e-7
N_BINS = 15
BOUNDARY_BAND_PX = 5


# ----------------------------------------------------------------- provenance
def git_state():
    def run(*args):
        return subprocess.run(['git', *args], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    return {'commit': run('rev-parse', 'HEAD'), 'dirty': bool(run('status', '--porcelain'))}


def file_sha256(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(chunk), b''):
            h.update(block)
    return h.hexdigest()


def provenance(script, seed, extra=None):
    info = {
        'script': os.path.relpath(script, ROOT),
        'timestamp_utc': datetime.now(timezone.utc).isoformat(timespec='seconds'),
        'git': git_state(),
        'seed': seed,
        'python': platform.python_version(),
        'torch': torch.__version__,
        'cuda': torch.version.cuda,
        'gpu': torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    }
    if extra:
        info.update(extra)
    return info


def write_json(obj, name):
    os.makedirs(RESULTS_DIR, exist_ok=True)
    path = os.path.join(RESULTS_DIR, name)
    with open(path, 'w') as f:
        json.dump(obj, f, indent=2, default=_json_default)
    print(f'Wrote {path}')
    return path


def _json_default(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))


def seed_everything(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ------------------------------------------------------------ model and data
def load_hparams():
    with open(os.path.join(ROOT, 'src', 'config', 'saltformer_mtl.yaml')) as f:
        hparams = yaml.safe_load(f)
    hparams['model_hparams']['encoder_name'] = 'mit_b0'
    hparams['loss_hparams']['use_tversky'] = False
    return hparams


def v2_checkpoints(variant=None):
    """Retrained (v2) checkpoints recorded by scripts/train.py, keyed '<variant>_seed<k>'."""
    runs_dir = os.path.join(RESULTS_DIR, 'train_runs')
    out = {}
    if os.path.isdir(runs_dir):
        for name in sorted(os.listdir(runs_dir)):
            with open(os.path.join(runs_dir, name)) as f:
                rec = json.load(f)
            if variant in (None, rec['variant']) and rec.get('best_checkpoint'):
                out[f"{rec['variant']}_seed{rec['seed']}"] = os.path.join(ROOT, rec['best_checkpoint'])
    return out


LEGACY_MEMBERS = ['baseline', 'seed42', 'seed100']


def model_set(set_name):
    """Ordered member names for a model set. The first member is the primary model
    (deterministic, MC-dropout and fusion analyses); all members form the ensemble.
      legacy         -> the three original checkpoints
      v2_<variant>         -> finished scripts/train.py runs of that variant, seeds 0-2
      v2_<variant>_5seed   -> every finished run of that variant (seeds 3-4 added for the
                              loss-ablation power check), so the 3-seed sets never change
    """
    if set_name == 'legacy':
        return list(LEGACY_MEMBERS)
    if set_name.startswith('v2_'):
        variant, all_seeds = set_name[3:], set_name.endswith('_5seed')
        if all_seeds:
            variant = variant[:-len('_5seed')]
        names = sorted((n for n in v2_checkpoints(variant) if all_seeds or int(n.rsplit('seed', 1)[1]) <= 2),
                       key=lambda n: int(n.rsplit('seed', 1)[1]))
        if not names:
            raise SystemExit(f'No finished runs for {set_name} in results/train_runs/')
        return names
    raise SystemExit(f'Unknown model set: {set_name}')


def checkpoint_path(name):
    return CHECKPOINTS[name] if name in CHECKPOINTS else v2_checkpoints()[name]


def cache_dir(set_name):
    return CACHE_DIR if set_name == 'legacy' else os.path.join(CACHE_DIR, set_name)


def cached_members(set_name):
    path = os.path.join(cache_dir(set_name), 'members.json')
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return list(LEGACY_MEMBERS)


def result_file(base, set_name):
    """Legacy results keep their original names; other sets get a suffix."""
    return f'{base}.json' if set_name == 'legacy' else f'{base}_{set_name}.json'


def load_model(name):
    """Legacy checkpoints use the original config; v2 checkpoints carry their own hparams."""
    if name in CHECKPOINTS:
        model = MultiTaskModule.load_from_checkpoint(CHECKPOINTS[name], **load_hparams())
    else:
        model = MultiTaskModule.load_from_checkpoint(v2_checkpoints()[name])
    return model.eval().cuda()


def head_outputs_probabilities(model):
    """True for legacy models whose segmentation head ends in Softmax."""
    return isinstance(model.model.segmentation_head[-1].activation, torch.nn.Softmax)


def enable_mc_dropout(model):
    """Same switch as the legacy scripts: only nn.Dropout* modules go to train mode.

    In this architecture the only dropout reaching the mask head is the in-place
    Dropout2d(p=0.5) of the deep-supervision branch logit_pixel1, which mutates
    the shared final decoder feature. Encoder DropPath stays inactive.
    """
    for m in model.modules():
        if m.__class__.__name__.startswith('Dropout'):
            m.train()


def data_module(batch_size=16, split=None):
    """split: None -> environment variable SALT_SPLIT, else 'default' (the legacy split used by
    every existing result); 'clean' -> the four-part clean protocol (val = model selection,
    test = test, dm.calib_dataloader() = calibration)."""
    dm = SaltDataModule(data_dir=os.path.join(ROOT, 'data'), batch_size=batch_size, split_protocol=split)
    dm.setup()
    dm.setup('test')
    return dm


def check_fit_split(fit_split):
    """'val' (original protocol) or 'calibration' (clean protocol). Under SALT_SPLIT=clean the
    validation loader is the model-selection part, which must not fit thresholds or references."""
    if fit_split not in ('val', 'calibration'):
        raise SystemExit(f'unknown fit split {fit_split!r}')
    if fit_split == 'val' and os.environ.get('SALT_SPLIT', 'default') == 'clean':
        raise SystemExit('SALT_SPLIT=clean: pass --fit-split calibration (val is the model-selection part)')
    return fit_split


def fit_loader(dm, fit_split):
    """Loader of the part that fits thresholds, gates and monitor references."""
    return dm.calib_dataloader() if check_fit_split(fit_split) == 'calibration' else dm.val_dataloader()


def head_logit(masks, probabilities=True):
    """Binary logit z = l1 - l0 from the 2-channel head output.

    Legacy heads end in Softmax, so the output is probabilities and z = log p1 - log p0.
    v2 heads output raw logits.
    """
    if not probabilities:
        return (masks[:, 1] - masks[:, 0]).float()
    return torch.log(masks[:, 1].clamp_min(EPS)) - torch.log(masks[:, 0].clamp_min(EPS))


def legacy_prob(p_salt):
    """P(salt) as computed by the legacy scripts (softmax applied twice)."""
    return 1.0 / (1.0 + np.exp(-(2.0 * p_salt - 1.0)))


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def logit(p):
    p = np.clip(p, EPS, 1 - EPS)
    return np.log(p) - np.log1p(-p)


# ------------------------------------------------------------------- metrics
def boundary_band(mask, width=BOUNDARY_BAND_PX):
    """Pixels within `width` px of the ground-truth salt boundary (empty if no salt)."""
    mask = mask.astype(bool)
    if not mask.any() or mask.all():
        return np.zeros_like(mask)
    edge = find_boundaries(mask, mode='inner')
    return distance_transform_edt(~edge) <= width


def bin_stats(p, y, n_bins=N_BINS):
    """Per-bin [count, sum_p, sum_y] for equal-width bins on P(salt)."""
    idx = np.minimum((p * n_bins).astype(np.int64), n_bins - 1)
    out = np.zeros((n_bins, 3))
    out[:, 0] = np.bincount(idx, minlength=n_bins)
    out[:, 1] = np.bincount(idx, weights=p, minlength=n_bins)
    out[:, 2] = np.bincount(idx, weights=y, minlength=n_bins)
    return out


def ece_from_stats(stats):
    n = stats[:, 0].sum()
    nz = stats[:, 0] > 0
    gap = np.abs(stats[nz, 1] - stats[nz, 2]) / stats[nz, 0]
    return float((stats[nz, 0] / n * gap).sum())


def adaptive_ece(p, y, n_bins=N_BINS):
    order = np.argsort(p, kind='stable')
    ece, n = 0.0, len(p)
    for chunk in np.array_split(order, n_bins):
        if len(chunk):
            ece += len(chunk) / n * abs(p[chunk].mean() - y[chunk].mean())
    return float(ece)


def top_label_ece(p, y, n_bins=N_BINS):
    """Standard ECE on confidence max(p, 1-p) against correctness (bins on [0.5, 1])."""
    conf = np.maximum(p, 1 - p)
    correct = ((p >= 0.5) == (y >= 0.5)).astype(np.float64)
    idx = np.minimum(((conf - 0.5) * 2 * n_bins).astype(np.int64), n_bins - 1)
    cnt = np.bincount(idx, minlength=n_bins)
    sc = np.bincount(idx, weights=conf, minlength=n_bins)
    sa = np.bincount(idx, weights=correct, minlength=n_bins)
    nz = cnt > 0
    return float((np.abs(sc[nz] - sa[nz]) / cnt[nz] * cnt[nz] / cnt.sum()).sum())


def nll(p, y):
    p = np.clip(p, EPS, 1 - EPS)
    return float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean())


def brier(p, y):
    return float(((p - y) ** 2).mean())


def calibration_metrics(p, y, band=None):
    p = p.astype(np.float64)
    y = y.astype(np.float64)
    out = {
        'ece_class1_pct': 100 * ece_from_stats(bin_stats(p, y)),
        'ece_toplabel_pct': 100 * top_label_ece(p, y),
        'adaptive_ece_pct': 100 * adaptive_ece(p, y),
        'nll': nll(p, y),
        'brier': brier(p, y),
        'n_pixels': int(len(p)),
        'bin_stats': bin_stats(p, y),
    }
    if band is not None and band.any():
        out['boundary_band_ece_pct'] = 100 * ece_from_stats(bin_stats(p[band], y[band]))
        out['boundary_band_nll'] = nll(p[band], y[band])
        out['boundary_band_n_pixels'] = int(band.sum())
    return out


def bootstrap_ece_ci(per_image_stats, n_boot=1000, seed=0, alpha=0.05):
    """Image-level bootstrap CI for class-1 ECE from per-image bin statistics."""
    rng = np.random.default_rng(seed)
    n = len(per_image_stats)
    vals = np.empty(n_boot)
    for b in range(n_boot):
        vals[b] = ece_from_stats(per_image_stats[rng.integers(0, n, n)].sum(0))
    lo, hi = np.percentile(vals, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return [100 * float(lo), 100 * float(hi)]
