"""Further CPU analyses (test-image overlap, per-image and per-body missed salt, F3 distance, ensemble size, native resolution, trace statistics). Cached outputs only.

Parts (python e55_cpu_checks3.py <part>; each writes results/cpu_checks3_<part>.json):
  overlap  replays the original split (train_test_split on train.csv order, seed 42: test 0.1,
           then validation 0.1 of the rest) and the clean split (CLEAN_SPLIT seed, coverage-
           stratified). Counts clean-test images that were in the original test or validation part
           (both informed design choices). Then, with the clean RCPS threshold refitted on the
           unchanged calibration part, missed salt, precision and mAP on the clean test part with
           and without those images, and the fixed MMD monitor's clean false-alarm rate on 1000
           batches of 50 drawn only from the non-overlapping clean-test tiles.
  tails    distribution of per-image missed salt over test images with salt, at the original
           (0.215, original test) and clean (0.107, clean test) RCPS thresholds: mean, median,
           75/90/95th percentiles, max, share above alpha.
  bodies   salt bodies = 8-connected components of the true mask (128 x 128 cache). A body is
           found if at least one of its pixels is predicted at the threshold, and covered if at
           least half are. Recall overall and by body size (pixels: < 100, 100-999, >= 1000),
           original (0.215) and clean (0.107) protocols, 95% percentile intervals from 2000
           resamples of images.
  f3dist   F3 held-out tiles of the six K = 80 / 100 draws (e34 re-run per-tile outputs).
           Distance of each held-out tile's inline section to the nearest labelled (fine-tune or
           calibration) section of the same volume, in inlines. Missed salt of held-out salt tiles
           at each draw's renewed RCPS threshold (alpha 0.10, delta 0.1), by distance bin.
           Three draws per K: descriptive only.
"""
import csv
import json
import os
import sys
import time

import numpy as np

from common import ROOT, cache_dir, cached_members, model_set, provenance, sigmoid, write_json

ALPHA = 0.10
THR_ORIG, THR_CLEAN = 0.215, 0.107


def ens(split, set_name):
    members = model_set(set_name) if set_name.endswith('clean') else cached_members(set_name)
    cd = cache_dir(set_name)
    y = np.load(os.path.join(cd, f'{split}_mask.npy')) > 0
    p = np.mean([sigmoid(np.load(os.path.join(cd, f'{split}_z_det_{m}.npy')).astype(np.float32)) for m in members], 0)
    return y, p


def per_image_missed(p, y, thr):
    salt = y.reshape(len(y), -1).any(1)
    return np.array([float((p[i][y[i]] < thr).mean()) for i in np.flatnonzero(salt)])


def boot_mean(v, rng, B=2000):
    m = rng.choice(v, (B, len(v))).mean(1)
    return [float(v.mean()), float(np.quantile(m, 0.025)), float(np.quantile(m, 0.975))]


# ------------------------------------------------------------------ overlap
def splits():
    from skimage import io
    from sklearn.model_selection import train_test_split
    sys.path.insert(0, ROOT)
    from src.datasets.salt_data_module import CLEAN_SPLIT
    data = os.path.join(ROOT, 'data')
    with open(os.path.join(data, 'train.csv')) as f:
        ids = [r[0] for r in csv.reader(f)][1:]
    cov = np.array([(io.imread(os.path.join(data, 'train', 'masks', f'{i}.png'), as_gray=True) > 0).mean() for i in ids])
    idx = np.arange(len(ids))
    rest, o_test = train_test_split(idx, test_size=0.1, random_state=42)
    o_train, o_val = train_test_split(rest, test_size=0.1, random_state=42)
    cls = np.where(cov == 0, 0, np.where(cov <= 0.1, 1, np.where(cov <= 0.5, 2, 3)))
    s, seed = CLEAN_SPLIT['sizes'], CLEAN_SPLIT['seed']
    rest, c_test = train_test_split(idx, test_size=s['test'], random_state=seed, stratify=cls)
    rest, c_cal = train_test_split(rest, test_size=s['calibration'], random_state=seed, stratify=cls[rest])
    c_train, c_sel = train_test_split(rest, test_size=s['model_selection'], random_state=seed, stratify=cls[rest])
    return {'orig_test': o_test, 'orig_val': o_val, 'clean_test': np.sort(c_test), 'clean_cal': np.sort(c_cal)}


def part_overlap():
    import e42_mmd_monitor_final as e42
    from e14_conformal import costs, loss_curves, rcps_lambda, GRID
    from e39_clean_protocol import load_stats
    sp = splits()
    ct = sp['clean_test']
    in_test, in_val = np.isin(ct, sp['orig_test']), np.isin(ct, sp['orig_val'])
    used = in_test | in_val
    out = {'clean_test_n': int(len(ct)), 'in_original_test': int(in_test.sum()),
           'in_original_validation': int(in_val.sum()), 'in_either': int(used.sum()),
           'clean_calibration_in_original_test': int(np.isin(sp['clean_cal'], sp['orig_test']).sum()),
           'clean_calibration_in_original_validation': int(np.isin(sp['clean_cal'], sp['orig_val']).sum())}
    print(out, flush=True)
    yc, pc = ens('calibration', 'v2_mtl_cnaug_long_clean')
    yt, pt = ens('test', 'v2_mtl_cnaug_long_clean')
    assert len(yt) == len(ct), (len(yt), len(ct))
    sc = yc.reshape(len(yc), -1).any(1)
    lam = rcps_lambda(loss_curves(pc[sc], yc[sc]), ALPHA)
    thr = float(1 - lam)
    out['clean_rcps_threshold_refit'] = thr
    rng = np.random.default_rng(55)
    res = {}
    for name, keep in (('all', np.ones(len(ct), bool)), ('without_original_test', ~in_test),
                       ('without_original_test_or_validation', ~used)):
        y, p = yt[keep], pt[keep]
        v = per_image_missed(p, y, thr)
        c = costs(p, y, thr)
        res[name] = {'n_images': int(keep.sum()), 'n_salt_images': int(len(v)), 'missed_salt': boot_mean(v, rng),
                     'share_images_above_alpha': float((v > ALPHA).mean()),
                     'precision': c['salt_precision'], 'map': c['kaggle_map'],
                     'empty_with_predicted_salt': c['empty_images_with_predicted_salt']}
        print(name, res[name], flush=True)
    out['rcps_clean_test'] = res
    # monitor false alarms on non-overlapping clean-test tiles (order of the cache = sorted clean-test index)
    conds, _ = load_stats(os.path.join(cache_dir('v2_mtl_cnaug_long_clean'), 'clean_monitor_r3_stats.npz'))
    mmd = e42.MMD7(e42.matrix(conds['reference (calibration)']))
    clean = conds['clean test']
    Kc = mmd.kernel(e42.matrix(clean))
    mon = {}
    for name, pool in (('all', np.arange(len(ct))), ('without_original_test', np.flatnonzero(~in_test)),
                       ('without_original_test_or_validation', np.flatnonzero(~used))):
        pv = e42.batch_pvalues(mmd, Kc, len(ct), 1000, rng, pool=pool)
        k = int((pv < e42.LEVEL).sum())
        mon[name] = {'pool_tiles': int(len(pool)), 'alarms': k, 'rate': k / 1000, 'wilson95': e42.wilson(k, 1000)}
        print('monitor', name, mon[name], flush=True)
    out['monitor_clean_false_alarms_n50'] = mon
    return out


# ------------------------------------------------------------------ tails
def part_tails():
    out = {}
    for name, split, sset, thr in (('original', 'test', 'v2_mtl_cnaug_long', THR_ORIG),
                                   ('clean', 'test', 'v2_mtl_cnaug_long_clean', THR_CLEAN)):
        y, p = ens(split, sset)
        v = per_image_missed(p, y, thr)
        out[name] = {'threshold': thr, 'n_salt_images': int(len(v)), 'mean': float(v.mean()),
                     'quantiles': {str(q): float(np.quantile(v, q)) for q in (0.5, 0.75, 0.9, 0.95)},
                     'max': float(v.max()), 'share_above_alpha': float((v > ALPHA).mean()),
                     'share_fully_missed': float((v >= 0.999).mean())}
        print(name, out[name], flush=True)
    return out


# ------------------------------------------------------------------ bodies
def part_bodies():
    from scipy import ndimage
    rng = np.random.default_rng(56)
    out = {}
    for name, sset, thr in (('original', 'v2_mtl_cnaug_long', THR_ORIG), ('clean', 'v2_mtl_cnaug_long_clean', THR_CLEAN)):
        y, p = ens('test', sset)
        rows = []          # (image, size, found, covered)
        for i in range(len(y)):
            lab, n = ndimage.label(y[i], structure=np.ones((3, 3)))
            if n == 0:
                continue
            pred = p[i] >= thr
            for b in range(1, n + 1):
                m = lab == b
                frac = float(pred[m].mean())
                rows.append((i, int(m.sum()), frac > 0, frac >= 0.5))
        a = np.array(rows)
        imgs = np.unique(a[:, 0])
        res = {'n_bodies': int(len(a)), 'n_images': int(len(imgs))}
        bins = {'all': np.ones(len(a), bool), '<100 px': a[:, 1] < 100,
                '100-999 px': (a[:, 1] >= 100) & (a[:, 1] < 1000), '>=1000 px': a[:, 1] >= 1000}
        for bname, sel in bins.items():
            r = {'n': int(sel.sum())}
            for col, key in ((2, 'found'), (3, 'covered_half')):
                # image-level bootstrap
                per = {int(i): (a[(a[:, 0] == i) & sel][:, col].sum(), ((a[:, 0] == i) & sel).sum()) for i in imgs}
                num = np.array([per[int(i)][0] for i in imgs], float); den = np.array([per[int(i)][1] for i in imgs], float)
                bs = rng.integers(0, len(imgs), (2000, len(imgs)))
                rec = num[bs].sum(1) / np.maximum(den[bs].sum(1), 1)
                r[key] = [float(num.sum() / max(den.sum(), 1)), float(np.quantile(rec, 0.025)), float(np.quantile(rec, 0.975))]
            res[bname] = r
        out[name] = {'threshold': thr, **res}
        print(name, json.dumps(out[name]), flush=True)
    return out


# ------------------------------------------------------------------ F3 distance
def part_f3dist():
    from e14_conformal import loss_curves, rcps_lambda, GRID
    from e21_f3_zero_shot import TILES
    tdir = os.environ.get('F3_TILE_DIR', os.path.join(cache_dir('v2_mtl_cnaug_long'), 'f3_blocked_tiles'))
    t = np.load(TILES)
    vol, ori, sec = t['volume'], t['orientation'], t['section']
    z0 = np.load(os.path.join(tdir, 'zero_shot.npz'))
    y = z0['y'].astype(bool)
    y = y[:, 0] if y.ndim == 4 else y
    salt = y.reshape(len(y), -1).any(1)
    edges = [0, 15, 25, 45, 85, 10 ** 6]
    labels = ['10', '20', '30-40', '50-80', '>=90']
    out = {'distance_unit': 'inlines', 'bins': labels, 'draws': {}}
    pooled = {k: {lb: [] for lb in labels} for k in (80, 100)}
    for K in (80, 100):
        for r in range(int(os.environ.get('F3_N_DRAWS', 3))):
            d = np.load(os.path.join(tdir, f'P_K{K}_draw{r}.npz'))
            p = d['p'].astype(np.float32)
            ft, cal, held = d['ft'], d['cal'], d['held']
            labd = np.r_[ft, cal]
            cs = cal[salt[cal]]
            lam = rcps_lambda(loss_curves(p[cs], y[cs]), ALPHA)
            thr = float(1 - lam)
            dist = np.array([np.min(np.abs(sec[labd][vol[labd] == vol[h]].astype(int) - int(sec[h])))
                             if (vol[labd] == vol[h]).any() else 10 ** 6 for h in held])
            hs = salt[held]
            miss = np.array([float((p[h][y[h]] < thr).mean()) if salt[h] else np.nan for h in held])
            row = {'threshold': thr, 'heldout_salt_tiles': int(hs.sum()), 'by_distance': {}}
            for lo, hi, lb in zip(edges[:-1], edges[1:], labels):
                sel = hs & (dist >= lo) & (dist < hi)
                row['by_distance'][lb] = {'salt_tiles': int(sel.sum()),
                                          'sections': int(len(np.unique(sec[held][sel]))),
                                          'missed_salt': float(np.mean(miss[sel])) if sel.any() else None}
                pooled[K][lb] += list(miss[sel])
            row['distance_values'] = sorted({int(x) for x in dist})
            out['draws'][f'K{K}_draw{r}'] = row
            print(K, r, json.dumps(row), flush=True)
    out['pooled_over_draws'] = {f'K{K}': {lb: {'salt_tiles': len(v), 'missed_salt': float(np.mean(v)) if v else None}
                                          for lb, v in pooled[K].items()} for K in (80, 100)}
    print(json.dumps(out['pooled_over_draws']), flush=True)
    return out


# ------------------------------------------------------------------ ensemble size
def part_ensize():
    """Analysis model (mtl_long), five seeds from the ablation cache. Same pixel subsample, tie-break
    and definitions as e05 (seed 0). For N = 1..5, every subset of N seeds: AUSE and error AUROC of
    total entropy, and of mutual information for N >= 2. Check: N = 3 subset {0, 1, 2} reproduces e05."""
    from itertools import combinations
    from sklearn.metrics import roc_auc_score
    from common import seed_everything
    from e05_uncertainty import PIXELS_PER_IMAGE, ause, decompose, entropy_bits
    seed_everything(0)
    rng = np.random.default_rng(0)
    mask = np.load(os.path.join(cache_dir('v2_mtl_long'), 'test_mask.npy'))
    n_img, h, w = mask.shape
    pix = np.stack([rng.choice(h * w, PIXELS_PER_IMAGE, replace=False) for _ in range(n_img)])
    take = lambda a: np.take_along_axis(a.reshape(n_img, -1), pix, 1)
    y = take(mask).astype(np.float64)
    adir = os.path.join(cache_dir('ablation'))
    P = np.stack([sigmoid(take(np.load(os.path.join(adir, f'mtl_long_seed{s}_test_z.npy')).astype(np.float32)))
                  for s in range(5)])
    # z_mc is not used here, but e05 draws the tie-break after loading it; rng state is unaffected by loads
    tiebreak = rng.random((n_img, PIXELS_PER_IMAGE)).ravel()
    ref = np.load(os.path.join(cache_dir('v2_mtl_long'), 'test_z_det_mtl_long_seed0.npy'))
    same_seed0 = bool(np.allclose(take(ref.astype(np.float32)), take(np.load(os.path.join(adir, 'mtl_long_seed0_test_z.npy')).astype(np.float32)), atol=1e-3))
    out = {'same_seed0_as_v2_mtl_long_cache': same_seed0, 'by_N': {}}
    for N in range(1, 6):
        rows = []
        for sub in combinations(range(5), N):
            m = P[list(sub)]
            pbar, total, alea, mi = decompose(m)
            err = ((pbar >= 0.5) != (y >= 0.5)).astype(np.float64).ravel()
            r = {'seeds': list(sub), 'pixel_error_rate': float(err.mean()),
                 'ause_total_entropy': ause(total.ravel(), err, tiebreak),
                 'auroc_total_entropy': float(roc_auc_score(err, total.ravel()))}
            if N >= 2:
                r['ause_mi'] = ause(mi.ravel(), err, tiebreak)
                r['auroc_mi'] = float(roc_auc_score(err, mi.ravel()))
            rows.append(r)
        summ = {}
        for k in ('pixel_error_rate', 'ause_total_entropy', 'auroc_total_entropy', 'ause_mi', 'auroc_mi'):
            v = [r[k] for r in rows if k in r]
            if v:
                summ[k] = {'mean': float(np.mean(v)), 'min': float(np.min(v)), 'max': float(np.max(v))}
        out['by_N'][str(N)] = {'subsets': rows, 'summary': summ}
        print(N, json.dumps(summ), flush=True)
    return out


# ------------------------------------------------------------------ native resolution
def part_native():
    """Ensemble probabilities resized from 128 x 128 back to the native 101 x 101 (cv2 bilinear, the
    inverse of the input resize) and compared with the native PNG masks. RCPS/CRC refitted at 101 on
    the same calibration images (original: validation; clean: calibration part), evaluated on test.
    Alignment check: the 128 cached masks resized to 101 (nearest) against the PNG masks."""
    import cv2
    from skimage import io
    from e14_conformal import costs, crc_lambda, loss_curves, rcps_lambda
    sp = splits()
    data = os.path.join(ROOT, 'data')
    with open(os.path.join(data, 'train.csv')) as f:
        ids = [r[0] for r in csv.reader(f)][1:]
    png = lambda idx: np.stack([io.imread(os.path.join(data, 'train', 'masks', f'{ids[i]}.png'), as_gray=True) > 0 for i in idx])
    down = lambda a: np.stack([cv2.resize(x.astype(np.float32), (101, 101), interpolation=cv2.INTER_LINEAR) for x in a])
    rng = np.random.default_rng(58)
    out = {}
    for name, sset, (cs, cidx), (ts, tidx) in (
            ('original', 'v2_mtl_cnaug_long', ('val', sp['orig_val']), ('test', sp['orig_test'])),
            ('clean', 'v2_mtl_cnaug_long_clean', ('calibration', sp['clean_cal']), ('test', sp['clean_test']))):
        res = {}
        for res_name in ('128', '101'):
            yc, pc = ens(cs, sset); yt, pt = ens(ts, sset)
            if res_name == '101':
                chk = {}
                for lab, y128, idx in (('calibration', yc, cidx), ('test', yt, tidx)):
                    y101 = png(idx)
                    yr = np.stack([cv2.resize(m.astype(np.uint8), (101, 101), interpolation=cv2.INTER_NEAREST) for m in y128]) > 0
                    chk[lab] = float((yr == y101).mean())
                    if lab == 'calibration':
                        yc = y101
                    else:
                        yt = y101
                res['alignment_pixel_agreement'] = chk
                pc, pt = down(pc), down(pt)
            sc = yc.reshape(len(yc), -1).any(1); st = yt.reshape(len(yt), -1).any(1)
            Lc = loss_curves(pc[sc], yc[sc])
            r = {}
            for rule, lam in (('rcps', rcps_lambda(Lc, ALPHA)), ('crc', crc_lambda(Lc, ALPHA))):
                thr = float(1 - lam)
                v = per_image_missed(pt, yt, thr)
                c = costs(pt, yt, thr)
                r[rule] = {'threshold': thr, 'missed_salt': boot_mean(v, rng), 'share_above_alpha': float((v > ALPHA).mean()),
                           'precision': c['salt_precision'], 'map': c['kaggle_map'],
                           'empty_with_predicted_salt': c['empty_images_with_predicted_salt']}
            res[res_name] = r
            print(name, res_name, json.dumps(r), flush=True)
        out[name] = res
    return out


# ------------------------------------------------------------------ spectral trace statistics
def trace_stats(imgs):
    """Model-free per-tile trace statistics on the [0, 1] image (columns = traces, rows = depth/time):
    spectral centroid and bandwidth (cycles/px) of the mean power spectrum of the mean-removed traces,
    and autocorrelation length (first lag where the mean normalised trace autocorrelation drops below 0.5)."""
    from e07_ood import MEAN, STD
    r = (imgs * STD[None] + MEAN[None])[:, 0].astype(np.float64)          # (n, H, W)
    x = r - r.mean(1, keepdims=True)
    n = x.shape[1]
    F = np.abs(np.fft.rfft(x, axis=1)) ** 2                               # (n, f, W)
    P = F.mean(2)                                                         # mean over traces
    f = np.fft.rfftfreq(n)
    P = P / np.maximum(P.sum(1, keepdims=True), 1e-12)
    cen = (P * f).sum(1)
    bw = np.sqrt((P * (f[None] - cen[:, None]) ** 2).sum(1))
    ac = np.fft.irfft(F, n=2 * n, axis=1)[:, :n].mean(2)                  # autocorrelation via Wiener-Khinchin
    ac = ac / np.maximum(ac[:, :1], 1e-12)
    below = ac < 0.5
    alen = np.where(below.any(1), below.argmax(1), n).astype(np.float64)
    return np.stack([cen, bw, alen], 1)


def part_spectral(smoke=False):
    """Exploratory monitor extension (the monitor of the paper is unchanged). Clean protocol. Regenerates every
    condition of e48 (clean test, e07 perturbations, coherent sweep, held-out coherent, band-limited noise)
    and e53 (phase rotation, band-pass, vertical resampling) with the same generators and seeds, checks
    tile alignment against the cached 'amplitude' statistic, and adds three model-free trace statistics.
    Three monitors, same MMD test (n = 50, p < 0.01, 200 permutations), reference = clean calibration part:
      frozen7  the paper's monitor (cached seven statistics)
      plus3    the seven statistics + centroid, bandwidth, autocorrelation length
      trace3   the three trace statistics alone (model-free)
    Alarm rate on 500 random batches per condition and 1000 clean-test batches; missed salt at the clean
    (0.107) and original (0.215) thresholds from the cached per-tile loss curves, verdict as e39."""
    import e42_mmd_monitor_final as e42
    import e48_clean_monitor as e48
    import e53_physical_shifts as e53
    from common import data_module
    from e07_ood import PERTURBATIONS, perturb
    from e10_coherent_noise import AMPLITUDES, WAVELENGTHS, add_coherent_noise
    from e14_conformal import GRID
    from e17_shift_gate import amplitude_score
    from e39_clean_protocol import HELD_OUT, load_stats, verdict
    rng = np.random.default_rng(59)
    cd = cache_dir('v2_mtl_cnaug_long_clean')
    c48, g48 = load_stats(os.path.join(cd, 'clean_monitor_r3_stats.npz'))
    c53, g53 = load_stats(os.path.join(cd, 'clean_monitor_physical_stats.npz'))
    dm = data_module(batch_size=16, split='clean')

    def images(loader):
        xs, ys = [], []
        for b in loader:
            xs.append(b['input'].numpy()); ys.append(np.asarray(b['mask']) > 0)
        y = np.concatenate(ys)
        return np.concatenate(xs).astype(np.float32), (y[:, 0] if y.ndim == 4 else y)
    cal, _ = images(dm.calib_dataloader())
    test, y = images(dm.test_dataloader())
    todo = [('clean test', lambda: test)]
    for kind in PERTURBATIONS:
        def gen(kind=kind):
            prng = np.random.default_rng([0, PERTURBATIONS.index(kind)])
            return np.stack([perturb(test[i], kind, prng)[0] for i in range(len(test))]).astype(np.float32)
        todo.append((kind, gen))
    for wl in WAVELENGTHS:
        for amp in AMPLITUDES[1:]:
            todo.append((f'coherent A={amp} L={wl}', lambda amp=amp, wl=wl: add_coherent_noise(
                test, amp, wl, np.random.default_rng([0, int(amp * 1000), wl])).astype(np.float32)))
    for amp, wl in HELD_OUT:
        todo.append((f'held-out A={amp} L={wl}', lambda amp=amp, wl=wl: add_coherent_noise(
            test, amp, wl, np.random.default_rng([1, int(amp * 1000), wl])).astype(np.float32)))
    for wl in e48.BAND_L:
        for amp in e48.BAND_A:
            todo.append((f'band noise A={amp} L={wl}', lambda amp=amp, wl=wl: e48.band_noise(
                test, amp, wl, np.random.default_rng([2, int(amp * 1000), wl]))))
    for name, group, spec in e53.CONDS:
        if spec[0] == 'phase':
            todo.append((name, lambda d=spec[1]: e53.phase_rotate(test, d)))
        elif spec[0] == 'band':
            todo.append((name, lambda lo=spec[1], hi=spec[2]: e53.bandpass(test, lo, hi)))
        else:
            todo.append((name, lambda s=spec[1]: e53.resample(test, y, s)[0]))
    if smoke:
        todo = [t for t in todo if t[0] in ('clean test', 'random_noise', 'low-pass 0.12 cycles/px', 'vertical stretch s=1.33')]
    cached = {**c48, **c53}
    groups = {**g48, **g53}
    ref7 = e42.matrix(c48['reference (calibration)'])
    ref3 = trace_stats(cal)
    mons = {'frozen7': e42.MMD7(ref7), 'plus3': e42.MMD7(np.c_[ref7, ref3]), 'trace3': e42.MMD7(ref3)}
    col = lambda thr: int(round((1 - thr) * (len(GRID) - 1)))

    def harm(loss, thr):
        v = loss[:, col(thr)].astype(np.float64)
        m = rng.choice(v, (2000, len(v))).mean(1)
        lo, hi = float(np.quantile(m, 0.025)), float(np.quantile(m, 0.975))
        return {'missed': float(v.mean()), 'ci95': [lo, hi], 'verdict': verdict(lo, hi, ALPHA)}

    out = {'monitors': list(mons), 'conditions': {}, 'alignment_max_abs_amplitude_diff': {}}
    for name, gen in todo:
        t1 = time.time()
        imgs = gen()
        c = cached[name]
        diff = float(np.max(np.abs(amplitude_score(imgs) - c['amplitude'])))
        out['alignment_max_abs_amplitude_diff'][name] = diff
        X7, X3 = e42.matrix(c), trace_stats(imgs)
        del imgs
        nb = 1000 if name == 'clean test' else 500
        row = {'group': groups.get(name, 'clean'), 'trace_stats_mean': X3.mean(0).tolist(),
               'harm_clean_thr': harm(c['loss'], THR_CLEAN), 'harm_orig_thr': harm(c['loss'], THR_ORIG)}
        for mname, X in (('frozen7', X7), ('plus3', np.c_[X7, X3]), ('trace3', X3)):
            m = mons[mname]
            K = m.kernel(X)
            pv = e42.batch_pvalues(m, K, len(X), nb, rng)
            k = int((pv < e42.LEVEL).sum())
            row[mname] = {'alarm_rate': k / nb, 'wilson95': e42.wilson(k, nb)}
        out['conditions'][name] = row
        print(f"{name:32s} align {diff:.2e} | {row['harm_clean_thr']['verdict']:>10s}/{row['harm_orig_thr']['verdict']:>10s} | "
              f"frozen7 {row['frozen7']['alarm_rate']:.3f} plus3 {row['plus3']['alarm_rate']:.3f} trace3 {row['trace3']['alarm_rate']:.3f}"
              f" | {time.time() - t1:.0f}s", flush=True)
    return out


if __name__ == '__main__':
    part = sys.argv[1]
    if part in ('spectral', 'spectral_smoke'):
        t0 = time.time()
        res = part_spectral(smoke=part == 'spectral_smoke')
        res['definitions'] = part_spectral.__doc__
        res['runtime_min'] = round((time.time() - t0) / 60, 2)
        res['provenance'] = provenance(__file__, 59)
        write_json(res, f'cpu_checks3_{part}' + os.environ.get('F3_OUT_SUFFIX', '') + '.json')
        print(f'done {part} in {res["runtime_min"]} min', flush=True)
        sys.exit(0)
    t0 = time.time()
    res = {'overlap': part_overlap, 'tails': part_tails, 'bodies': part_bodies, 'f3dist': part_f3dist,
           'ensize': part_ensize, 'native': part_native}[part]()
    res['definitions'] = __doc__
    res['runtime_min'] = round((time.time() - t0) / 60, 2)
    res['provenance'] = provenance(__file__, 55)
    write_json(res, f'cpu_checks3_{part}' + os.environ.get('F3_OUT_SUFFIX', '') + '.json')
    print(f'done {part} in {res["runtime_min"]} min', flush=True)
