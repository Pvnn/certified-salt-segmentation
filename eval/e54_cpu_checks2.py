"""Further CPU analyses (monitor partitions, F3 after adaptation, boundary misses, AUROC intervals, near-duplicates, interpreter effort). Cached outputs only.

Parts (python e54_cpu_checks2.py <part>; each writes results/cpu_checks2_<part>.json):
  partitions clean-protocol monitor over 100 random partitions of the 700 clean calibration + test tiles
         into a 300-tile reference and a 400-tile pool (statistics from e48's cache, unshifted):
         per partition the false-alarm rate on 500 batches of 50 and the two-in-a-row alarm rate on
         200 surveys of 20 batches; spread over partitions (2.5 / 50 / 97.5 percentiles)
  f3     from the e34 re-run per-tile outputs (K = 100, three draws):
           model vs image-blind depth prior (e38 construction) at each one's RCPS alpha 0.10
               threshold on held-out tiles: precision and predicted-over-true area, difference with a
               95% percentile interval from 2000 bootstrap resamples of held-out sections
           held-out sections with at least one tile carrying predicted salt at the renewed threshold
               (sections an interpreter opens) vs all held-out sections (no model), and the share of
               salt-bearing sections among them
           monitor after adaptation (four statistics, KS, Bonferroni, 0.01, as e34) with the
               calibration half as reference vs all labelled tiles (fine-tune + calibration) as
               reference: false alarms on 500 random held-out batches (n = 10, 25) and alarm rate on
               500 batches of TGS test tiles (n = 25, 50)
  boundary missed salt at the certified threshold split into boundary band (salt pixels within 5 px of
         the true boundary) and interior, original (0.215) and clean (0.107) protocols
  auroc_ci error-detection AUROC with a 95% percentile interval over 1000 image-bootstrap resamples, same
         seeded pixel subsample as e05 (analysis model v2_mtl_long), for every row of Table 3
  duplicates nearest-neighbour similarity of each TGS test image to the training images (Pearson correlation
         of the 101 x 101 grey images): share of test images with r >= 0.95 / 0.99 to some training image
  effort interpreter effort model and monitor break-even (pure arithmetic from stated counts)
"""
import json
import os
import sys

import numpy as np

from common import ROOT, cache_dir, cached_members, sigmoid, write_json

TILE_DIR = os.environ.get('F3_TILE_DIR', os.path.join(cache_dir('v2_mtl_cnaug_long'), 'f3_blocked_tiles'))
ALPHA = 0.10


def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [float(max(c - h, 0)), float(min(c + h, 1))]


def q(v):
    return [float(np.quantile(v, 0.025)), float(np.median(v)), float(np.quantile(v, 0.975))]


def part_partitions():
    import e42_mmd_monitor_final as e42
    from e39_clean_protocol import load_stats
    c, _ = load_stats(os.path.join(cache_dir('v2_mtl_cnaug_long_clean'), 'clean_monitor_r3_stats.npz'))
    X = np.r_[e42.matrix(c['reference (calibration)']), e42.matrix(c['clean test'])]
    del c
    rng = np.random.default_rng(54)
    fa, sv = [], []
    for it in range(100):
        perm = rng.permutation(len(X))
        mmd = e42.MMD7(X[perm[:300]])
        K = mmd.kernel(X[perm[300:]])
        p = e42.batch_pvalues(mmd, K, 400, 500, rng)
        fa.append(float((p < e42.LEVEL).mean()))
        ps = e42.batch_pvalues(mmd, K, 400, 200 * 20, rng, refine=True)
        sv.append(e42.summarise_rules(ps, True)['20']['two_consecutive_0.01']['rate'])
        if it % 10 == 0:
            print(it, fa[-1], sv[-1], flush=True)
    out = {'n_partitions': 100, 'batch_false_alarm': {'quantiles': q(fa), 'mean': float(np.mean(fa)),
                                                      'max': float(np.max(fa))},
           'survey_two_in_a_row_false_alarm': {'quantiles': q(sv), 'mean': float(np.mean(sv)), 'max': float(np.max(sv)),
                                               'share_partitions_zero': float(np.mean(np.array(sv) == 0))}}
    print(out)
    return out


def part_f3():
    import e34_f3_blocked as e34
    from e14_conformal import costs, loss_curves, rcps_lambda
    from e21_f3_zero_shot import TILES
    from e38_f3_depth_baseline import prior_probs
    from scipy.stats import ks_2samp
    t = np.load(TILES)
    vol, sec, dep = t['volume'], t['section'], t['depth']
    masks101 = t['masks'] > 0
    z0 = np.load(os.path.join(TILE_DIR, 'zero_shot.npz'))
    y = z0['y'].astype(bool); y = y[:, 0] if y.ndim == 4 else y
    salt = y.reshape(len(y), -1).any(1)
    rows128 = np.minimum((np.arange(128) * 101 / 128).astype(int), 100)
    stats = ('amplitude', 'ens_mi', 'ens_entropy', 'pred_share')
    rng = np.random.default_rng(541)

    def ks_rate(ref, cond, pool, n, B=500):
        a = 0
        for _ in range(B):
            i = rng.choice(pool, n, replace=False) if pool is not None else rng.choice(len(cond[stats[0]]), n, replace=False)
            pv = np.array([ks_2samp(ref[k], cond[k][i], method='asymp').pvalue for k in stats])
            a += int((pv * len(stats) < 0.01).any())
        return a / B

    out = {}
    for r in range(int(os.environ.get('F3_N_DRAWS', 3))):
        d = np.load(os.path.join(TILE_DIR, f'P_K100_draw{r}.npz'))
        p = d['p'].astype(np.float32); ft, cal, held = d['ft'], d['cal'], d['held']
        cs = cal[salt[cal]]
        lam_m = rcps_lambda(loss_curves(p[cs], y[cs]), ALPHA)
        P = prior_probs(ft, dep, masks101, np.r_[cal, held])
        pp = {i: P[i][rows128][:, rows128] for i in np.r_[cal, held]}
        lam_p = rcps_lambda(loss_curves(np.stack([pp[i] for i in cs]), y[cs]), ALPHA)
        thr_m, thr_p = 1 - lam_m, 1 - lam_p
        Pm = p[held] >= thr_m
        Pp = np.stack([pp[i] for i in held]) >= thr_p
        Y = y[held]
        keys = [f'{v}:{s}' for v, s in zip(vol[held], sec[held])]
        secs = sorted(set(keys))
        bysec = {s: np.array([k == s for k in keys]) for s in secs}
        per = lambda pred, m: ((pred[m] & Y[m]).sum(), pred[m].sum(), Y[m].sum(), pred[m][salt[held][m]].sum())

        def metr(idx_secs):
            acc = {'m': np.zeros(4), 'p': np.zeros(4)}
            for s in idx_secs:
                acc['m'] += per(Pm, bysec[s]); acc['p'] += per(Pp, bysec[s])
            f = lambda a: (a[0] / max(a[1], 1), a[3] / max(a[2], 1))
            (pm, am), (pq, aq) = f(acc['m']), f(acc['p'])
            return pm, am, pq, aq
        pm, am, pq, aq = metr(secs)
        bs = np.array([metr(list(rng.choice(secs, len(secs), replace=True))) for _ in range(2000)])
        dprec, darea = bs[:, 0] - bs[:, 2], bs[:, 1] - bs[:, 3]
        # sections opened
        opened = [s for s in secs if Pm[bysec[s]].reshape(bysec[s].sum(), -1).any(1).any()]
        salt_secs = [s for s in secs if salt[held][bysec[s]].any()]
        # larger reference
        st = {k: d[f'stat_{k}'] for k in stats}
        tg = {k: d[f'tgsstat_{k}'] for k in stats}
        small = {k: st[k][cal] for k in stats}
        lab = np.r_[ft, cal]
        large = {k: st[k][lab] for k in stats}
        mon = {}
        for name, ref in (('calibration_half', small), ('all_labelled', large)):
            mon[name] = {'n_reference': int(len(ref[stats[0]])),
                         'false_alarm_heldout': {str(n): ks_rate(ref, st, held, n) for n in (10, 25)},
                         'alarm_tgs': {str(n): ks_rate(ref, tg, None, n) for n in (25, 50)}}
        out[f'draw{r}'] = {
            'thresholds': {'model': float(thr_m), 'prior': float(thr_p)},
            'precision': {'model': float(pm), 'prior': float(pq), 'difference': float(pm - pq),
                          'difference_ci95': [float(np.quantile(dprec, 0.025)), float(np.quantile(dprec, 0.975))]},
            'area_ratio': {'model': float(am), 'prior': float(aq), 'difference': float(am - aq),
                           'difference_ci95': [float(np.quantile(darea, 0.025)), float(np.quantile(darea, 0.975))]},
            'sections': {'heldout': len(secs), 'opened_with_model': len(opened), 'with_salt': len(salt_secs),
                         'opened_without_salt': len([s for s in opened if s not in salt_secs]),
                         'salt_sections_not_opened': len([s for s in salt_secs if s not in opened])},
            'monitor': mon}
        print(r, json.dumps(out[f'draw{r}'])[:900], flush=True)
    return out


def ens(split, set_name):
    from common import model_set
    members = model_set(set_name) if set_name.endswith('clean') else cached_members(set_name)
    cd = cache_dir(set_name)
    y = np.load(os.path.join(cd, f'{split}_mask.npy')) > 0
    p = np.mean([sigmoid(np.load(os.path.join(cd, f'{split}_z_det_{m}.npy')).astype(np.float32)) for m in members], 0)
    return y, p


def part_boundary():
    from common import boundary_band
    rng = np.random.default_rng(57)
    out = {}
    for name, sset, thr in (('original', 'v2_mtl_cnaug_long', 0.215), ('clean', 'v2_mtl_cnaug_long_clean', 0.107)):
        y, p = ens('test', sset)
        salt = y.reshape(len(y), -1).any(1)
        rows = []
        for i in np.flatnonzero(salt):
            band = boundary_band(y[i]) & y[i]
            inner = y[i] & ~band
            miss = lambda m: float((p[i][m] < thr).mean()) if m.any() else np.nan
            rows.append((miss(y[i]), miss(band), miss(inner)))
        a = np.array(rows)
        res = {}
        for j, k in enumerate(('all_salt', 'boundary_band', 'interior')):
            v = a[:, j][~np.isnan(a[:, j])]
            m = rng.choice(v, (2000, len(v))).mean(1)
            res[k] = [float(v.mean()), float(np.quantile(m, 0.025)), float(np.quantile(m, 0.975))]
        out[name] = {'threshold': thr, 'missed_salt': res}
        print(name, res, flush=True)
    return out


def part_auroc_ci():
    from sklearn.metrics import roc_auc_score
    from common import seed_everything
    import e05_uncertainty as e05
    seed_everything(0)
    rng = np.random.default_rng(0)
    cd = cache_dir('v2_mtl_long')
    members = cached_members('v2_mtl_long')
    mask = np.load(os.path.join(cd, 'test_mask.npy'))
    n, h, w = mask.shape
    pix = np.stack([rng.choice(h * w, e05.PIXELS_PER_IMAGE, replace=False) for _ in range(n)])
    take = lambda a: np.take_along_axis(a.reshape(n, -1), pix, 1)
    y = take(mask).astype(np.float64)
    z_mc = np.load(os.path.join(cd, 'test_z_mc.npy'), mmap_mode='r')
    p_mc = np.stack([sigmoid(np.take_along_axis(np.asarray(z_mc[i], np.float32).reshape(z_mc.shape[1], -1), pix[i][None], 1))
                     for i in range(n)]).transpose(1, 0, 2)
    p_ens = np.stack([sigmoid(take(np.load(os.path.join(cd, f'test_z_det_{k}.npy')).astype(np.float32))) for k in members])

    def meas(mem):
        pbar, total, alea, mi = e05.decompose(mem)
        return ((pbar >= 0.5) != (y >= 0.5)).astype(float), total, mi
    rows = {}
    pd_ = p_ens[0]
    rows['single model, entropy'] = (((pd_ >= 0.5) != (y >= 0.5)).astype(float), e05.entropy_bits(pd_))
    e, t_, m_ = meas(p_ens)
    rows['ensemble, entropy'], rows['ensemble, MI'] = (e, t_), (e, m_)
    for T in (5, 30):
        e, t_, m_ = meas(p_mc[:T])
        rows[f'MC T={T}, entropy'], rows[f'MC T={T}, MI'] = (e, t_), (e, m_)
    brng = np.random.default_rng(13)
    idx = brng.integers(0, n, (1000, n))
    out = {}
    for k, (e, u) in rows.items():
        pt = float(roc_auc_score(e.ravel(), u.ravel()))
        bs = [roc_auc_score(e[i].ravel(), u[i].ravel()) for i in idx]
        out[k] = [pt, float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))]
        print(k, [round(x, 3) for x in out[k]], flush=True)
    return out


def part_duplicates():
    from common import data_module
    dm = data_module(batch_size=16)
    g = lambda ds: np.stack([np.asarray(it['input'])[..., 0].astype(np.float32).ravel() for it in ds])
    tr, te = g(dm.datasets[0]), g(dm.datasets[-1])
    z = lambda a: (a - a.mean(1, keepdims=True)) / (a.std(1, keepdims=True) + 1e-6)
    tr, te = z(tr), z(te)
    best = np.concatenate([(te[s:s + 50] @ tr.T / tr.shape[1]).max(1) for s in range(0, len(te), 50)])
    out = {'n_test': int(len(te)), 'n_train': int(len(tr)), 'max_corr_quantiles': q(best),
           'share_ge_0.95': float((best >= 0.95).mean()), 'share_ge_0.99': float((best >= 0.99).mean())}
    print(out)
    return out


def part_effort():
    w = json.load(open(os.path.join(ROOT, 'results', 'cpu_checks_workload.json')))
    o = w['original']
    out = {'assumptions': 'minutes to check a referred tile in {0.5, 1, 2}; minutes to check a flagged accepted tile in {0.1, 0.25, 0.5}',
           'per_1000_tiles': {}}
    flagged_acc = o['accepted']['flagged_per_1000_accepted'] * 0.9
    for mr in (0.5, 1, 2):
        for mf in (0.1, 0.25, 0.5):
            out['per_1000_tiles'][f'ref{mr}_flag{mf}'] = round(100 * mr + flagged_acc * mf, 1)
    out['flagged_accepted_per_1000'] = flagged_acc
    v = list(out['per_1000_tiles'].values())
    out['range_minutes_per_1000'] = [min(v), max(v)]
    # break-even: gating saves K labels per unshifted survey without alarm; costs nothing extra otherwise
    out['break_even'] = {'labels_saved_per_survey': 'K * u * (1 - a0)',
                         'note': 'u = share of unshifted surveys, a0 = survey false-alarm rate (0 independent, 0.25 neighbouring); monitor never costs labels relative to always-adapt, so it pays whenever u * (1 - a0) > 0 and its own cost (running the test) is negligible',
                         'curve': {f'u={u:.1f}': {'a0=0': round(100 * u, 1), 'a0=0.25': round(100 * u * 0.75, 1)}
                                   for u in np.linspace(0, 1, 11)}}
    print(out)
    return out


if __name__ == '__main__':
    part = sys.argv[1]
    res = {'partitions': part_partitions, 'f3': part_f3, 'boundary': part_boundary, 'auroc_ci': part_auroc_ci, 'duplicates': part_duplicates,
           'effort': part_effort}[part]()
    res['definitions'] = __doc__
    write_json(res, f'cpu_checks2_{part}' + os.environ.get('F3_OUT_SUFFIX', '') + '.json')
