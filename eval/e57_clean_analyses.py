"""Clean-protocol analyses for the restructured results (CPU; cached outputs only).

Models: set v2_mtl_cnaug_long_clean (three seeds). Fitting part = the 300 clean calibration images,
evaluation part = the 400 clean test images (128 x 128). Ensemble probability = mean of the member
sigmoids; single model = first member; MC dropout = mean of the 30 cached MC passes of the first
member (only if e01 has cached z_mc for both parts). Missed salt = Eq. 2 of the paper: per-image
missed-salt fraction, averaged over images that contain salt. Definitions below were fixed before
any of these results were computed.

Parts (python e57_clean_analyses.py <part>; each writes results/clean_<part>.json):
  rcps     the RCPS table on the clean protocol. Per regime (ensemble, single model, MC dropout) and
           alpha in (0.05, 0.10, 0.20): RCPS (Hoeffding-Bentkus, delta 0.1) and CRC thresholds fitted
           on the calibration salt images (e14 code); on test: missed salt with a 95% percentile
           interval from 2000 resamples of the test salt images, share of test salt images above
           alpha, 90th / 95th percentile of the per-image missed fraction, salt precision, Kaggle
           mAP, share of salt-free tiles with any predicted salt; and over 1000 random re-splits of
           the 700 calibration + test images into 300 + 400 (seed 57) the share of re-splits whose
           test missed salt exceeds alpha (Wilson 95% interval).
  policy   which tiles an interpreter must open, at matched missed salt (TGS). Screening model: a
           policy flags tiles; a flagged tile is opened and its salt delineated by the interpreter;
           salt on a tile that is not flagged is missed. Missed salt of a policy is therefore the
           share of salt tiles it does not flag (Eq. 2 with the whole tile kept or dropped), and its
           saving is the share of all tiles (salt and salt-free) it does not flag. Policies:
             certified    flag a tile when any pixel has ensemble probability >= t
             referral     flag a tile when any pixel has probability >= 0.5, or when its mean
                          ensemble entropy (bits) is >= e (the 0.5 mask plus uncertainty referral)
             depth prior  flag a tile when the calibration salt-presence rate of its depth decile
                          is >= c (image-blind)
             random       flag a random share r of the tiles (expected missed 1 - r)
             review all   flag every tile
           For a target m in (0.02, 0.05, 0.10) each knob (t, e, c) is set on the calibration part
           to the setting that flags the fewest calibration tiles while its calibration missed salt
           is <= m (plug-in, no guarantee). The certified policy is also run at the RCPS threshold
           for alpha = m; since a salt tile with no predicted salt has loss 1, the RCPS bound on Eq.
           2 also bounds the share of salt tiles left unflagged, so this row carries the guarantee.
           On test: missed salt (share of salt tiles unflagged) and saving (share of tiles not
           flagged), each with a 95% percentile interval from 2000 image resamples. The full
           test curves (saving against missed salt) are stored for a figure.
  ltt      Learn then Test (Angelopoulos et al.): missed salt and false salt controlled jointly.
           False salt of an image = false-salt pixels / predicted-salt pixels at threshold t
           (0 if no pixel is predicted), averaged over all images, salt-free ones included (a
           salt-free tile with any predicted salt has false salt 1). Missed salt as Eq. 2 over salt
           images. Targets: missed <= 0.10 and false salt <= 0.20 (also missed <= 0.05). Grid of 99
           thresholds 0.01 ... 0.99; for each, Hoeffding-Bentkus p-values for H0: missed >= alpha_m
           (n = calibration salt images) and H0: false salt >= alpha_f (n = all calibration images);
           a threshold is certified when the larger p-value is <= delta / 99 (Bonferroni, delta
           0.1). Selected threshold: the largest certified one (fewest flagged pixels). If no
           threshold is certified the result is reported as infeasible. Descriptive only: the
           smallest alpha_f in 0.05 ... 0.60 (step 0.05) for which a threshold is certified, and
           the test risks at the selected threshold.
           Added after the Bonferroni version was found infeasible (secondary, labelled as such):
           fixed-sequence LTT with a data-split order. The calibration images are split at random
           (seed 57) into halves A and B; thresholds are ordered by the larger of the two
           p-values on A (ascending) and tested in that order on B at level delta, stopping at the
           first threshold not certified. Valid for the same family-wise error, with half the data
           for the test.
"""
import json
import os
import sys

import numpy as np

from common import RESULTS_DIR, cache_dir, cached_members, provenance, sigmoid, write_json
from e14_conformal import crc_lambda, hb_pvalue, loss_curves, rcps_lambda
from e15_selective import entropy_bits

SET = 'v2_mtl_cnaug_long_clean'
ALPHAS = (0.05, 0.10, 0.20)
DELTA, N_BOOT, N_RESPLIT, SEED = 0.1, 2000, 1000, 57
idx = lambda lam: int(round(lam * 1000))


def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [float(max(c - h, 0)), float(min(c + h, 1))]


def q95(v):
    return [float(np.quantile(v, 0.025)), float(np.quantile(v, 0.975))]


def load(part, regime='ensemble'):
    d = cache_dir(SET)
    y = np.load(os.path.join(d, f'{part}_mask.npy')) > 0
    members = cached_members(SET)
    if regime == 'ensemble':
        p = np.mean([sigmoid(np.load(os.path.join(d, f'{part}_z_det_{m}.npy')).astype(np.float32)) for m in members], 0)
    elif regime == 'single':
        p = sigmoid(np.load(os.path.join(d, f'{part}_z_det_{members[0]}.npy')).astype(np.float32))
    else:
        z = np.load(os.path.join(d, f'{part}_z_mc.npy'), mmap_mode='r')
        p = np.empty((len(z),) + z.shape[2:], np.float32)
        for a in range(0, len(z), 50):
            p[a:a + 50] = sigmoid(np.asarray(z[a:a + 50], np.float32)).mean(1)
    return y, p


def kaggle_map(y, pred):
    from src.utils.metric import indiv_scores
    return float(indiv_scores(y.astype(np.uint8), pred.astype(np.uint8)).mean())


# ---------------------------------------------------------------------------------------- rcps
def part_rcps():
    rng = np.random.default_rng(SEED)
    regimes = ['ensemble', 'single']
    if all(os.path.exists(os.path.join(cache_dir(SET), f'{s}_z_mc.npy')) for s in ('calibration', 'test')):
        regimes.append('mc_dropout')
    out = {'set': SET, 'delta': DELTA, 'n_boot': N_BOOT, 'n_resplits': N_RESPLIT, 'regimes': {}}
    for reg in regimes:
        yc, pc = load('calibration', reg)
        yt, pt = load('test', reg)
        sc, st = yc.reshape(len(yc), -1).any(1), yt.reshape(len(yt), -1).any(1)
        Lc, Lt = loss_curves(pc[sc], yc[sc]), loss_curves(pt[st], yt[st])
        y_all, s_all = np.concatenate([yc, yt]), np.concatenate([sc, st])
        L_all = np.full((len(y_all), 1001), np.nan)
        L_all[s_all] = np.concatenate([Lc, Lt])
        R = {'n_cal_salt': int(sc.sum()), 'n_test_salt': int(st.sum()), 'default_0.5': {}}
        pred = pt >= 0.5
        R['default_0.5'] = {'missed_salt': float(Lt[:, 500].mean()), 'salt_precision': float((pred & yt).sum() / max(pred.sum(), 1)),
                            'kaggle_map': kaggle_map(yt, pred)}
        for method, chooser in (('rcps', lambda L, a: rcps_lambda(L, a, DELTA)), ('crc', crc_lambda)):
            R[method] = {}
            for a in ALPHAS:
                lam = chooser(Lc, a)
                miss = Lt[:, idx(lam)]
                pred = pt >= 1 - lam
                boot = [miss[rng.integers(0, len(miss), len(miss))].mean() for _ in range(N_BOOT)]
                k = 0
                rs = np.random.default_rng([SEED, int(a * 100)])
                for _ in range(N_RESPLIT):
                    perm = rs.permutation(len(y_all))
                    c, t = perm[:len(yc)], perm[len(yc):]
                    c, t = c[s_all[c]], t[s_all[t]]
                    k += L_all[t, idx(chooser(L_all[c], a))].mean() > a
                R[method][str(a)] = {
                    'threshold': float(1 - lam), 'missed_salt': float(miss.mean()), 'missed_ci95': q95(boot),
                    'share_salt_images_above_alpha': float((miss > a).mean()),
                    'per_image_missed_p90': float(np.quantile(miss, 0.9)), 'per_image_missed_p95': float(np.quantile(miss, 0.95)),
                    'salt_precision': float((pred & yt).sum() / max(pred.sum(), 1)), 'kaggle_map': kaggle_map(yt, pred),
                    'salt_free_tiles_with_predicted_salt': float(pred[~st].reshape((~st).sum(), -1).any(1).mean()),
                    'resplits_above_alpha': k / N_RESPLIT, 'resplits_wilson95': wilson(k, N_RESPLIT)}
                r = R[method][str(a)]
                print(f"{reg:10s} {method} a={a:.2f} thr {r['threshold']:.3f} missed {r['missed_salt']:.3f} "
                      f"[{r['missed_ci95'][0]:.3f}, {r['missed_ci95'][1]:.3f}] resplits>a {r['resplits_above_alpha']:.3f} "
                      f"prec {r['salt_precision']:.2f} mAP {r['kaggle_map']:.3f}", flush=True)
        out['regimes'][reg] = R
    return out


# -------------------------------------------------------------------------------------- policy
def tile_stats(p):
    return {'pmax': p.reshape(len(p), -1).max(1), 'ent': entropy_bits(p).mean((1, 2)),
            'any05': p.reshape(len(p), -1).max(1) >= 0.5}


def part_policy():
    from e40_cost_baselines import N_DEPTH_BINS, split_depths
    rng = np.random.default_rng(SEED)
    yc, pc = load('calibration')
    yt, pt = load('test')
    sc, st = yc.reshape(len(yc), -1).any(1), yt.reshape(len(yt), -1).any(1)
    zc, zt, check = split_depths(yc, yt, 'calibration')
    edges = np.quantile(zc, np.linspace(0, 1, N_DEPTH_BINS + 1))[1:-1]
    bc, bt = np.digitize(zc, edges), np.digitize(zt, edges)
    presence = np.array([sc[bc == b].mean() for b in range(N_DEPTH_BINS)])
    Tc, Tt = tile_stats(pc), tile_stats(pt)
    Lc = loss_curves(pc[sc], yc[sc])

    # flag(knob) for each policy, on calibration (c) and test (t)
    pol = {
        'certified': (lambda S, k: S['pmax'] >= k, np.r_[np.linspace(0.001, 0.999, 999)]),
        'referral': (lambda S, k: S['any05'] | (S['ent'] >= k), np.unique(np.r_[Tc['ent'], np.inf])),
    }
    depth_flag = {'c': lambda k: presence[bc] >= k, 't': lambda k: presence[bt] >= k}
    cuts = np.r_[np.sort(np.unique(presence))[::-1], 0.0]

    def score(flag, s):
        return float((~flag[s]).mean()), float((~flag).mean())     # missed (salt tiles unflagged), saving

    def boot(flag):
        b_m, b_s = [], []
        n = len(flag)
        for _ in range(N_BOOT):
            i = rng.integers(0, n, n)
            f, s = flag[i], st[i]
            b_m.append((~f[s]).mean()); b_s.append((~f).mean())
        return q95(b_m), q95(b_s)

    out = {'set': SET, 'n_calibration': int(len(yc)), 'n_test': int(len(yt)), 'n_test_salt': int(st.sum()),
           'depth_split_check': check, 'targets': {}, 'curves_test': {}}
    for m in (0.02, 0.05, 0.10):
        rows = {}
        for name, (f, knobs) in pol.items():
            best = None
            for k in knobs:                                   # fewest calibration tiles flagged with missed <= m
                fc = f(Tc, k)
                if (~fc[sc]).mean() <= m and (best is None or fc.sum() < best[1]):
                    best = (k, fc.sum())
            ft = f(Tt, best[0])
            mi, sv = score(ft, st)
            ci_m, ci_s = boot(ft)
            rows[name] = {'knob': float(best[0]), 'test_missed': mi, 'test_missed_ci95': ci_m, 'test_saving': sv,
                          'test_saving_ci95': ci_s, 'calibration_flagged_share': float(best[1] / len(yc))}
        k = next(c for c in cuts if (~depth_flag['c'](c)[sc]).mean() <= m)
        ft = depth_flag['t'](k)
        mi, sv = score(ft, st)
        ci_m, ci_s = boot(ft)
        rows['depth_prior'] = {'knob': float(k), 'test_missed': mi, 'test_missed_ci95': ci_m, 'test_saving': sv,
                               'test_saving_ci95': ci_s}
        lam = rcps_lambda(Lc, m, DELTA)
        ft = Tt['pmax'] >= 1 - lam
        mi, sv = score(ft, st)
        ci_m, ci_s = boot(ft)
        rows['certified_rcps'] = {'threshold': float(1 - lam), 'test_missed': mi, 'test_missed_ci95': ci_m,
                                  'test_saving': sv, 'test_saving_ci95': ci_s,
                                  'pixel_missed_salt_eq2': float(loss_curves(pt[st], yt[st])[:, idx(lam)].mean())}
        rows['random'] = {'test_missed': m, 'test_saving': m}
        rows['review_all'] = {'test_missed': 0.0, 'test_saving': 0.0}
        out['targets'][str(m)] = rows
        print(f'm={m}: ' + ' | '.join(f"{k}: miss {v['test_missed']:.3f} save {v['test_saving']:.3f}" for k, v in rows.items()),
              flush=True)
    for name, (f, knobs) in pol.items():
        pts = sorted({score(f(Tt, k), st) for k in knobs})
        out['curves_test'][name] = [[a, b] for a, b in pts]
    out['curves_test']['depth_prior'] = sorted({score(depth_flag['t'](c), st) for c in cuts})
    return out


# ----------------------------------------------------------------------------------------- ltt
def risk_curves(p, y, thr):
    """per-image missed (salt images, NaN elsewhere) and false-salt fraction at each threshold."""
    n = len(p)
    miss = np.full((n, len(thr)), np.nan)
    fds = np.zeros((n, len(thr)))
    for i in range(n):
        pi, yi = p[i], y[i]
        a = np.sort(pi[yi]); b = np.sort(pi[~yi])
        tp = len(a) - np.searchsorted(a, thr, side='left')
        fp = len(b) - np.searchsorted(b, thr, side='left')
        if len(a):
            miss[i] = 1 - tp / len(a)
        fds[i] = np.where(tp + fp > 0, fp / np.maximum(tp + fp, 1), 0.0)
    return miss, fds


def part_ltt():
    thr = np.round(np.arange(1, 100) / 100, 2)
    yc, pc = load('calibration')
    yt, pt = load('test')
    mc, fc = risk_curves(pc, yc, thr)
    mt, ft = risk_curves(pt, yt, thr)
    sc, st = ~np.isnan(mc[:, 0]), ~np.isnan(mt[:, 0])
    rm_c, rf_c = mc[sc].mean(0), fc.mean(0)
    out = {'set': SET, 'delta': DELTA, 'grid': thr.tolist(), 'n_cal': int(len(yc)), 'n_cal_salt': int(sc.sum()),
           'calibration_missed': rm_c.tolist(), 'calibration_false_salt': rf_c.tolist(),
           'test_missed': mt[st].mean(0).tolist(), 'test_false_salt': ft.mean(0).tolist(), 'runs': {}, 'frontier': {}}

    def certified(am, af):
        pm = hb_pvalue(rm_c, int(sc.sum()), am)
        pf = hb_pvalue(rf_c, len(yc), af)
        return np.maximum(pm, pf) <= DELTA / len(thr)

    for am, af in ((0.10, 0.20), (0.05, 0.20)):
        ok = certified(am, af)
        key = f'missed_{am}_false_{af}'
        if not ok.any():
            out['runs'][key] = {'feasible': False}
            print(key, 'infeasible', flush=True)
            continue
        j = np.flatnonzero(ok)[-1]
        t = thr[j]
        pred = pt >= t
        out['runs'][key] = {'feasible': True, 'certified_thresholds': thr[ok].tolist(), 'selected_threshold': float(t),
                            'test_missed': float(mt[st, j].mean()), 'test_false_salt': float(ft[:, j].mean()),
                            'test_salt_precision': float((pred & yt).sum() / max(pred.sum(), 1)),
                            'test_kaggle_map': kaggle_map(yt, pred),
                            'test_salt_free_tiles_with_predicted_salt': float(pred[~st].reshape((~st).sum(), -1).any(1).mean())}
        print(key, json.dumps(out['runs'][key], default=float)[:400], flush=True)
    for am in (0.05, 0.10):
        feas = [round(af, 2) for af in np.arange(0.05, 0.601, 0.05) if certified(am, af).any()]
        out['frontier'][str(am)] = {'smallest_false_salt_target_certified': feas[0] if feas else None}
    print('frontier', out['frontier'])

    # secondary: fixed-sequence LTT, order learned on half A, tested on half B
    perm = np.random.default_rng(SEED).permutation(len(yc))
    A, B = np.sort(perm[:len(yc) // 2]), np.sort(perm[len(yc) // 2:])

    def pvals(I, am, af):
        s = I[sc[I]]
        return np.maximum(hb_pvalue(mc[s].mean(0), len(s), am), hb_pvalue(fc[I].mean(0), len(I), af))

    def fixed_sequence(am, af):
        order = np.argsort(pvals(A, am, af), kind='stable')
        pb = pvals(B, am, af)
        cert = []
        for j in order:
            if pb[j] > DELTA:
                break
            cert.append(int(j))
        return sorted(cert)

    out['split_fixed_sequence'] = {'n_A': int(len(A)), 'n_B': int(len(B)), 'runs': {}, 'frontier': {}}
    for am, af in ((0.10, 0.20), (0.05, 0.20)):
        cert = fixed_sequence(am, af)
        key = f'missed_{am}_false_{af}'
        if not cert:
            out['split_fixed_sequence']['runs'][key] = {'feasible': False}
            print('split', key, 'infeasible', flush=True)
            continue
        j = cert[-1]
        t = thr[j]
        pred = pt >= t
        out['split_fixed_sequence']['runs'][key] = {
            'feasible': True, 'certified_thresholds': thr[cert].tolist(), 'selected_threshold': float(t),
            'test_missed': float(mt[st, j].mean()), 'test_false_salt': float(ft[:, j].mean()),
            'test_salt_precision': float((pred & yt).sum() / max(pred.sum(), 1)), 'test_kaggle_map': kaggle_map(yt, pred),
            'test_salt_free_tiles_with_predicted_salt': float(pred[~st].reshape((~st).sum(), -1).any(1).mean())}
        print('split', key, json.dumps(out['split_fixed_sequence']['runs'][key], default=float)[:400], flush=True)
    for am in (0.05, 0.10):
        feas = [round(af, 2) for af in np.arange(0.05, 0.601, 0.05) if fixed_sequence(am, af)]
        out['split_fixed_sequence']['frontier'][str(am)] = {'smallest_false_salt_target_certified': feas[0] if feas else None}
    print('split frontier', out['split_fixed_sequence']['frontier'])
    return out


# ------------------------------------------------------------------------------------- partial
def part_partial():
    """Partial shift on the clean protocol (as e46 on the original protocol), from e48's cache. For every
    condition that e48 found harmful at the clean RCPS threshold (0.107) and share f in (0.1, 0.2, 0.3,
    0.5): batches of 50 distinct clean test tiles of which round(50 f) are replaced by their perturbed
    version; MMD monitor of e42 / e48 (reference = clean calibration part, 200 permutations, level
    0.01), 500 batches. Missed salt of a survey in which a random share f of the 400 test tiles is
    perturbed: mean over 2000 draws (assignment and image resample together), 95% percentile interval,
    verdict as e39 (harmful if the lower bound exceeds 0.10)."""
    import e42_mmd_monitor_final as e42
    from e39_clean_protocol import load_stats, verdict
    rng = np.random.default_rng(SEED)
    conds, _ = load_stats(os.path.join(cache_dir(SET), 'clean_monitor_r3_stats.npz'))
    ref = conds.pop('reference (calibration)')
    clean = conds['clean test']
    e48 = {r['label']: r for r in json.load(open(os.path.join(RESULTS_DIR, f'clean_monitor_{SET}.json')))['conditions']}
    col = int(round((1 - 0.107) * 1000))
    salt = (np.load(os.path.join(cache_dir(SET), 'test_mask.npy')) > 0).reshape(400, -1).any(1)
    pos = np.cumsum(salt) - 1                      # tile index -> row of the salt-image loss arrays
    mmd = e42.MMD7(e42.matrix(ref))
    Xc = e42.matrix(clean)
    lc = clean['loss'][:, col].astype(np.float64)
    out = {'set': SET, 'threshold': 0.107, 'n': e42.N, 'level': e42.LEVEL, 'batches': 500,
           'fractions': [0.1, 0.2, 0.3, 0.5], 'conditions': []}
    for name, c in conds.items():
        if name == 'clean test' or e48.get(name, {}).get('harm_clean_thr', {}).get('verdict') != 'harmful':
            continue
        Kfull = mmd.kernel(np.r_[e42.matrix(c), Xc])       # rows 0..399 perturbed, 400..799 clean (same tiles)
        lp = c['loss'][:, col].astype(np.float64)
        row = {'label': name, 'full_share_missed': float(lp.mean()), 'full_share_alarm': e48[name]['alarm_rate'], 'mixed': {}}
        for f in out['fractions']:
            m, hits = int(round(f * e42.N)), 0
            for _ in range(500):
                i = rng.choice(400, e42.N, replace=False)
                hits += mmd.pvalue(Kfull, np.r_[i[:m], 400 + i[m:]], rng)[0] < e42.LEVEL
            draws = np.empty(2000)
            for b in range(2000):
                pert = np.zeros(400, bool)
                pert[rng.choice(400, int(round(f * 400)), replace=False)] = True
                v = np.where(pert[salt], lp, lc)
                draws[b] = v[rng.integers(0, len(v), len(v))].mean()
            lo, hi = float(np.quantile(draws, 0.025)), float(np.quantile(draws, 0.975))
            row['mixed'][str(f)] = {'alarm_rate': hits / 500, 'alarm_wilson95': wilson(hits, 500),
                                    'missed_salt': float(draws.mean()), 'missed_ci95': [lo, hi], 'verdict': verdict(lo, hi, 0.10)}
        out['conditions'].append(row)
        print(f"{name:26s} " + ' '.join(f"f{f}: alarm {v['alarm_rate']:.2f} miss {v['missed_salt']:.3f} {v['verdict'][0]}"
                                         for f, v in row['mixed'].items()), flush=True)
        del Kfull
    return out


# -------------------------------------------------------------------------------------- f3corr
def part_f3corr():
    """Lateral correlation length of the F3 benchmark volumes (data only, no model). Arrays are
    (inline, crossline, depth sample). For lags k in LAGS along the inline axis (the distance between
    two inline sections, the axis of the buffer of Section S10) and along the crossline axis: Pearson
    correlation of the value at (i, j, d) and at the point k sections away, over all positions of one
    volume (every second depth sample); for the amplitude and for the salt label (class 5, phi
    coefficient), the label the certificate is about. Computed on all depth samples and on the
    samples where the volume has any salt (the salt interval). Correlation length = smallest lag in
    LAGS at which the correlation falls below 1/e, 0.5 and 0.2 (a coarse grid: the length lies
    between that lag and the previous one)."""
    from e20_f3_prepare import SALT_CLASS, SRC, VOLUMES
    lags = [1, 2, 3, 5, 7, 10, 15, 20, 25, 30, 40, 50, 60, 80, 100, 125, 150, 200]
    out = {'lags': lags, 'volumes': {}}

    def corr(x, k, axis):
        if k >= x.shape[axis] - 1:
            return None
        p = x[:-k] if axis == 0 else x[:, :-k]
        q = x[k:] if axis == 0 else x[:, k:]
        mp, mq = float(p.mean(dtype=np.float64)), float(q.mean(dtype=np.float64))
        cov = float(np.einsum('ijk,ijk->', p, q, dtype=np.float64)) / p.size - mp * mq
        sp = np.sqrt(float(np.einsum('ijk,ijk->', p, p, dtype=np.float64)) / p.size - mp * mp)
        sq = np.sqrt(float(np.einsum('ijk,ijk->', q, q, dtype=np.float64)) / q.size - mq * mq)
        return cov / (sp * sq) if sp > 0 and sq > 0 else None

    for v, path in VOLUMES.items():
        a = np.ascontiguousarray(np.load(os.path.join(SRC, f'{path}_seismic.npy'), mmap_mode='r')[:, :, ::2], np.float32)
        s = np.ascontiguousarray(np.load(os.path.join(SRC, f'{path}_labels.npy'), mmap_mode='r')[:, :, ::2] == SALT_CLASS,
                                 np.float32)
        zs = np.flatnonzero(s.any((0, 1)))
        res = {'shape': list(a.shape), 'depth_step': 2, 'salt_depth_samples': [int(2 * zs.min()), int(2 * zs.max())]}
        for axis, axname in ((0, 'inline'), (1, 'crossline')):
            for field, arr in (('amplitude', a), ('salt', s)):
                for zname, sl in (('all_depths', slice(None)), ('salt_interval', slice(int(zs.min()), int(zs.max()) + 1))):
                    x = arr[:, :, sl]
                    c = [corr(x, k, axis) for k in lags]
                    cc = np.array([np.nan if t is None else t for t in c])
                    length = {name: (lags[int(np.flatnonzero(cc < lv)[0])] if (cc < lv).any() else None)
                              for name, lv in (('1/e', 1 / np.e), ('0.5', 0.5), ('0.2', 0.2))}
                    res[f'{axname}|{field}|{zname}'] = {'corr': c, 'length': length}
                    print(v, axname, field, zname, length, [None if t is None else round(t, 2) for t in c[:12]], flush=True)
        out['volumes'][v] = res
        del a, s
    return out


PARTS = {'rcps': part_rcps, 'policy': part_policy, 'ltt': part_ltt, 'partial': part_partial, 'f3corr': part_f3corr}

if __name__ == '__main__':
    part = sys.argv[1]
    res = PARTS[part]()
    res['definitions'] = __doc__
    res['provenance'] = provenance(__file__, SEED, {'part': part})
    write_json(res, f'clean_{part}.json')
