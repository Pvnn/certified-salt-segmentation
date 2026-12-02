"""Final survey monitor: MMD test on the seven standardized per-tile statistics. CPU only.

Uses the per-tile statistics cached by e35 (results/cache/<set>/monitor_extended_stats.npz;
no GPU pass). The monitor of record is the kernel two-sample test of e37 (mmd7):
  statistics  maha, gda, knn, amplitude (column score), ens_mi, ens_entropy, pred_share,
              standardized by the mean and sd of the 360 reference (TGS validation) tiles
  kernel      Gaussian, bandwidth by the median heuristic on the reference
  test        batch of n = 50 tiles against the 360 reference tiles; permutation p-value
              p = (1 + #{perm MMD >= observed}) / (1 + perms), 200 permutations; alarm if p < 0.01
All draws are FRESH (seed 42, not the seeds of e35 / e37).
  (1) per batch   clean TGS test: 1000 batches of n = 50 (without replacement); false-alarm
                  rate with a Wilson 95% interval, and a pool-resampling bootstrap (B_POOL pools
                  of 400 tiles drawn with replacement from the 400 test tiles, B_PER_POOL batches
                  each; percentile 95% interval of the per-pool false-alarm rate). Every
                  perturbation condition of e35: 500 batches; conditions grouped by the e35
                  verdict on missed salt at the clean RCPS threshold (alpha 0.10): 'broken' =
                  harmful, 'inconclusive' = borderline, 'holds' = benign
  (2) survey      a survey is scanned as m = 10 or 20 consecutive batches of 50 (each batch drawn
                  independently from the condition's tiles, so batches of one survey can share
                  tiles when m x 50 > 400). Rules: (i) per batch p < 0.01, alarm at the first
                  rejecting batch; (ii) Bonferroni alpha spending, p < 0.01 / m per batch;
                  (iii) sequential, alarm when two consecutive batches have p < 0.01.
                  Survey-level false-alarm rate on clean TGS test (Wilson 95%), detection rate
                  and delay (index of the alarming batch, 1-based) on each harmful condition.
                  Bonferroni needs p-values below 0.0005, so batches whose 200-permutation count
                  is <= 1 are refined to 2000 permutations (sequential Monte Carlo p-value;
                  the min attainable p is then 1/2001 < 0.01/20)
  (3) F3          zero-shot model, cached F3 tiles (all 588, e20 order). Contiguous batches: per
                  volume and orientation, tiles sorted by section (inline or crossline number),
                  then lateral position and depth; every window of 50 consecutive tiles. Random
                  batches: 500 random batches of 50 from the same volume / orientation pool and
                  from all 588 tiles. Alarm rate at p < 0.01.
"""
import argparse
import os
import time

import numpy as np

from common import cache_dir, provenance, result_file, seed_everything, write_json
from e21_f3_zero_shot import TILES

STATS = ('maha', 'gda', 'knn', 'amplitude', 'ens_mi', 'ens_entropy', 'pred_share')
N, LEVEL, PERM, PERM_FINE = 50, 0.01, 200, 2000
B_CLEAN, B_COND, B_POOL, B_PER_POOL = 1000, 500, 200, 200
SURVEY_M = (10, 20)
N_SURVEYS_CLEAN, N_SURVEYS_HARM = 500, 100           # of length max(SURVEY_M); halves give the m = 10 surveys
SEED = 42


def load(cache):
    d = np.load(cache)
    conds = {}
    for key in d.files:
        c, k = key.split('|')
        if k == 'feat':
            continue                                  # encoder features not needed (saves RAM)
        conds.setdefault(c, {})[k] = d[key]
    return conds


def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [float(max(c - h, 0)), float(min(c + h, 1))]


class MMD7:
    """Gaussian-kernel MMD of a batch against the fixed reference; kernel precomputed per condition."""

    def __init__(self, ref):
        self.mu, self.sd = ref.mean(0), ref.std(0) + 1e-9
        self.ref = (ref - self.mu) / self.sd
        d2 = ((self.ref[:, None] - self.ref[None]) ** 2).sum(-1)
        self.gamma = 1.0 / np.median(d2[np.triu_indices(len(self.ref), 1)])
        self.n_ref = len(ref)

    def kernel(self, X):
        z = np.r_[self.ref, (X - self.mu) / self.sd]
        sq = (z ** 2).sum(1)
        return np.exp(-self.gamma * np.maximum(sq[:, None] + sq[None] - 2 * z @ z.T, 0))

    def _stats(self, K, rng, perms, observed):
        """MMD^2 (biased V-statistic) of the observed labelling (if `observed`) and `perms` random relabellings."""
        n_all, n = len(K), len(K) - self.n_ref
        A = np.full((n_all, perms + int(observed)), -1.0 / self.n_ref)
        cols = slice(1, None) if observed else slice(None)
        if observed:
            A[self.n_ref:, 0] = 1.0 / n
        pick = rng.random((perms, n_all)).argpartition(n, axis=1)[:, :n]
        A[:, cols][pick.T, np.arange(perms)[None]] = 1.0 / n
        return (A * (K @ A)).sum(0)

    def pvalue(self, Kfull, batch, rng, refine=False):
        """batch: indices into the condition's tiles. Returns (p, n_perm)."""
        idx = np.r_[np.arange(self.n_ref), self.n_ref + np.asarray(batch)]
        K = Kfull[np.ix_(idx, idx)]
        s = self._stats(K, rng, PERM, True)
        obs, c = s[0], int((s[1:] >= s[0]).sum())
        if refine and c <= 1:
            more = self._stats(K, rng, PERM_FINE - PERM, False)
            c += int((more >= obs).sum())
            return (1 + c) / (1 + PERM_FINE), PERM_FINE
        return (1 + c) / (1 + PERM), PERM


def matrix(c):
    return np.stack([np.asarray(c[k], np.float64) for k in STATS], 1)


def batch_pvalues(mmd, Kfull, n_tiles, n_batches, rng, refine=False, pool=None):
    pv = np.empty(n_batches)
    for b in range(n_batches):
        if pool is None:
            i = rng.choice(n_tiles, N, replace=False)
        else:
            i = pool[rng.choice(len(pool), N, replace=False)]
        pv[b] = mmd.pvalue(Kfull, i, rng, refine)[0]
    return pv


def survey_rules(pv_seq, m):
    """pv_seq: (n_surveys, m) p-values in scan order. Returns per rule (alarm bool, delay in batches or nan)."""
    out = {}
    rej = pv_seq < LEVEL
    rules = {'per_batch_0.01': rej, f'bonferroni_0.01/{m}': pv_seq < LEVEL / m}
    consec = np.zeros_like(rej)
    consec[:, 1:] = rej[:, 1:] & rej[:, :-1]
    rules['two_consecutive_0.01'] = consec
    for name, r in rules.items():
        alarm = r.any(1)
        delay = np.where(alarm, r.argmax(1) + 1, np.nan)
        out[name] = (alarm, delay)
    return out


def summarise_rules(pv_long, clean):
    res = {}
    for m in SURVEY_M:
        seq = pv_long.reshape(-1, m)                  # m = 10: both halves of each 20-batch survey
        for name, (alarm, delay) in survey_rules(seq, m).items():
            k, n = int(alarm.sum()), len(alarm)
            r = {'n_surveys': n, 'alarms': k, 'rate': k / n, 'wilson95': wilson(k, n)}
            if not clean:
                d = delay[alarm]
                r.update(mean_delay_batches=float(d.mean()) if len(d) else None,
                         median_delay_batches=float(np.median(d)) if len(d) else None,
                         mean_delay_tiles=float(d.mean() * N) if len(d) else None)
            res.setdefault(str(m), {})[name] = r
    return res


def f3_batches(mmd, f3, rng):
    d = np.load(TILES)
    vol, ori, sec, lat, dep = d['volume'], d['orientation'], d['section'], d['lateral'], d['depth']
    Kfull = mmd.kernel(matrix(f3))
    out = {}
    alarm = lambda i: mmd.pvalue(Kfull, i, rng)[0] < LEVEL
    rand_all = [alarm(rng.choice(len(vol), N, replace=False)) for _ in range(B_COND)]
    out['random_all_588'] = {'n_batches': B_COND, 'alarm_rate': float(np.mean(rand_all))}
    for v in np.unique(vol):
        for o in ('inline', 'crossline'):
            pool = np.flatnonzero((vol == v) & (ori == o))
            if len(pool) < N:
                continue
            order = pool[np.lexsort((dep[pool], lat[pool], sec[pool]))]
            windows = [order[s:s + N] for s in range(len(order) - N + 1)]
            cont = np.array([alarm(w) for w in windows])
            rnd = np.array([alarm(pool[rng.choice(len(pool), N, replace=False)]) for _ in range(B_COND)])
            n_sec = [len(np.unique(sec[w])) for w in windows]
            out[f'{v}_{o}'] = {'n_tiles': int(len(pool)), 'n_sections': int(len(np.unique(sec[pool]))),
                               'contiguous': {'n_windows': len(windows), 'alarm_rate': float(cont.mean()),
                                              'alarms': int(cont.sum()),
                                              'sections_per_window_mean': float(np.mean(n_sec))},
                               'random': {'n_batches': B_COND, 'alarm_rate': float(rnd.mean())}}
            print(f"F3 {v} {o}: contiguous {cont.mean():.3f} ({len(windows)} windows) random {rnd.mean():.3f}",
                  flush=True)
    return out


def write_md(out, path):
    L = ['# Final survey monitor: MMD on seven standardized statistics',
         '', f"Model set `{out['set']}`; n = {N}; level {LEVEL}; {PERM} permutations "
             f"(refined to {PERM_FINE} for the survey analysis); fresh seed {SEED}.", '']
    c = out['per_batch']['clean']
    L += ['## (1) Per-batch false alarms and power', '',
          f"Clean TGS test: {c['alarms']}/{c['n_batches']} = {c['rate']:.3f}, Wilson 95% "
          f"[{c['wilson95'][0]:.3f}, {c['wilson95'][1]:.3f}]; pool bootstrap ({c['pool_bootstrap']['n_pools']} pools x "
          f"{c['pool_bootstrap']['batches_per_pool']} batches) mean {c['pool_bootstrap']['mean']:.3f}, 95% "
          f"[{c['pool_bootstrap']['ci95'][0]:.3f}, {c['pool_bootstrap']['ci95'][1]:.3f}].", '',
          '| condition | e35 verdict | missed salt | MMD7 alarm rate (500 batches) | Wilson 95% |', '|---|---|---|---|---|']
    for r in out['per_batch']['conditions']:
        L.append(f"| {r['label']} | {r['verdict']} | {r['missed_salt']:.3f} | {r['alarm_rate']:.3f} | "
                 f"[{r['wilson95'][0]:.3f}, {r['wilson95'][1]:.3f}] |")
    g = out['per_batch']['by_verdict']
    L += ['', 'By verdict: ' + '; '.join(f"{k}: {v['n_conditions']} conditions, mean alarm rate {v['mean_alarm_rate']:.3f}, "
                                          f"min {v['min_alarm_rate']:.3f}, detected (rate >= 0.9) {v['n_rate_ge_0.9']}"
                                          for k, v in g.items()), '']
    L += ['## (2) Survey-level control', '', '| m | rule | clean false alarm (Wilson 95%) | harmful: mean detection | '
          'harmful: min detection | harmful: mean delay (batches) |', '|---|---|---|---|---|---|']
    s = out['survey']
    for m in map(str, SURVEY_M):
        for rule, v in s['clean'][m].items():
            hs = [s['harmful'][h][m][rule] for h in s['harmful']]
            dl = [h['mean_delay_batches'] for h in hs if h['mean_delay_batches'] is not None]
            L.append(f"| {m} | {rule} | {v['rate']:.3f} [{v['wilson95'][0]:.3f}, {v['wilson95'][1]:.3f}] | "
                     f"{np.mean([h['rate'] for h in hs]):.3f} | {np.min([h['rate'] for h in hs]):.3f} | "
                     f"{np.mean(dl) if dl else float('nan'):.2f} |")
    L += ['', 'Per harmful condition (m = 20): detection rate / mean delay in batches', '',
          '| condition | per batch | Bonferroni | two consecutive |', '|---|---|---|---|']
    for h, v in s['harmful'].items():
        cells = []
        for rule, r in v['20'].items():
            dd = r['mean_delay_batches']
            cells.append(f"{r['rate']:.2f} / {dd:.2f}" if dd is not None else f"{r['rate']:.2f} / -")
        L.append(f"| {h} | " + ' | '.join(cells) + ' |')
    L += ['', '## (3) F3, zero-shot: contiguous-section vs random batches', '',
          f"Random batches from all 588 tiles: alarm rate {out['f3']['random_all_588']['alarm_rate']:.3f}.", '',
          '| volume / orientation | tiles | contiguous windows | contiguous alarm rate | random alarm rate |',
          '|---|---|---|---|---|']
    for k, v in out['f3'].items():
        if k == 'random_all_588':
            continue
        L.append(f"| {k} | {v['n_tiles']} | {v['contiguous']['n_windows']} | {v['contiguous']['alarm_rate']:.3f} | "
                 f"{v['random']['alarm_rate']:.3f} |")
    L += ['', f"Runtime {out['minutes']:.1f} min.", '']
    with open(path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(L))
    print(f'Wrote {path}')


def main():
    global B_CLEAN, B_COND, B_POOL, B_PER_POOL, N_SURVEYS_CLEAN, N_SURVEYS_HARM
    ap = argparse.ArgumentParser()
    ap.add_argument('--set', default='v2_mtl_cnaug_long')
    ap.add_argument('--smoke', action='store_true', help='few batches, no output files')
    args = ap.parse_args()
    if args.smoke:
        B_CLEAN, B_COND, B_POOL, B_PER_POOL, N_SURVEYS_CLEAN, N_SURVEYS_HARM = 50, 20, 5, 20, 10, 3
    seed_everything(SEED)
    rng = np.random.default_rng(SEED)
    t0 = time.time()
    import json
    from common import RESULTS_DIR
    verdicts = {r['label']: r for r in json.load(open(os.path.join(
        RESULTS_DIR, result_file('monitor_extended', args.set))))['conditions']}
    conds = load(os.path.join(cache_dir(args.set), 'monitor_extended_stats.npz'))
    ref = conds.pop('reference (validation)')
    mmd = MMD7(matrix(ref))
    clean = conds['clean TGS test']
    K_clean = mmd.kernel(matrix(clean))
    n_clean = len(clean[STATS[0]])
    out = {'set': args.set, 'statistics': list(STATS), 'n': N, 'level': LEVEL, 'permutations': PERM,
           'permutations_refined': PERM_FINE, 'seed': SEED, 'gamma': float(mmd.gamma), 'n_reference': mmd.n_ref}

    # (1) clean false alarms
    pv = batch_pvalues(mmd, K_clean, n_clean, B_CLEAN, rng)
    k = int((pv < LEVEL).sum())
    boot = []
    for _ in range(B_POOL):
        pool = rng.integers(0, n_clean, n_clean)
        boot.append(float((batch_pvalues(mmd, K_clean, n_clean, B_PER_POOL, rng, pool=pool) < LEVEL).mean()))
    clean_row = {'n_batches': B_CLEAN, 'alarms': k, 'rate': k / B_CLEAN, 'wilson95': wilson(k, B_CLEAN),
                 'pool_bootstrap': {'n_pools': B_POOL, 'batches_per_pool': B_PER_POOL, 'mean': float(np.mean(boot)),
                                    'ci95': [float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))]}}
    print(f"clean: {k}/{B_CLEAN} = {k / B_CLEAN:.4f} {clean_row['wilson95']} | pool bootstrap "
          f"{clean_row['pool_bootstrap']} | {(time.time() - t0) / 60:.1f} min", flush=True)

    rows, kernels = [], {}
    for name, c in conds.items():
        if name in ('clean TGS test', 'F3 (all tiles)'):
            continue
        Kc = mmd.kernel(matrix(c))
        p = batch_pvalues(mmd, Kc, len(c[STATS[0]]), B_COND, rng)
        a = int((p < LEVEL).sum())
        v = verdicts[name]
        rows.append({'label': name, 'verdict': v['verdict'], 'missed_salt': v['missed_salt'],
                     'missed_ci95': v['missed_ci95'], 'n_batches': B_COND, 'alarms': a, 'rate': a / B_COND,
                     'alarm_rate': a / B_COND, 'wilson95': wilson(a, B_COND),
                     'e35_ks7_rate': v['alarm_rate_7_stats']})
        if v['verdict'] == 'broken':
            kernels[name] = Kc
        else:
            del Kc
        print(f"{name:26s} {v['verdict']:12s} alarm {a / B_COND:.3f}", flush=True)
    by = {}
    for vd in ('broken', 'inconclusive', 'holds'):
        rs = [r['alarm_rate'] for r in rows if r['verdict'] == vd]
        if rs:
            by[vd] = {'n_conditions': len(rs), 'mean_alarm_rate': float(np.mean(rs)), 'min_alarm_rate': float(np.min(rs)),
                      'n_rate_ge_0.9': int(np.sum(np.array(rs) >= 0.9)),
                      'conditions': [r['label'] for r in rows if r['verdict'] == vd]}
    out['per_batch'] = {'clean': clean_row, 'conditions': rows, 'by_verdict': by}

    # (2) survey-level rules
    M = max(SURVEY_M)
    pv_c = batch_pvalues(mmd, K_clean, n_clean, N_SURVEYS_CLEAN * M, rng, refine=True)
    survey = {'clean': summarise_rules(pv_c, True), 'harmful': {},
              'clean_per_batch_rate_refined': float((pv_c < LEVEL).mean()),
              'clean_per_batch_rate_bonferroni_20': float((pv_c < LEVEL / 20).mean())}
    print('survey clean', {m: {r: round(v['rate'], 4) for r, v in d.items()} for m, d in survey['clean'].items()},
          f'| {(time.time() - t0) / 60:.1f} min', flush=True)
    for name, Kc in kernels.items():
        p = batch_pvalues(mmd, Kc, len(Kc) - mmd.n_ref, N_SURVEYS_HARM * M, rng, refine=True)
        survey['harmful'][name] = summarise_rules(p, False)
        print('survey', name, {r: (round(v['rate'], 3), v['mean_delay_batches'])
                               for r, v in survey['harmful'][name]['20'].items()}, flush=True)
    kernels.clear()
    out['survey'] = survey

    # (3) F3 contiguous vs random
    out['f3'] = f3_batches(mmd, conds['F3 (all tiles)'], rng)
    out['minutes'] = (time.time() - t0) / 60
    out['definitions'] = __doc__
    out['provenance'] = provenance(__file__, SEED, {'B_clean': B_CLEAN, 'B_cond': B_COND, 'B_pool': B_POOL,
                                                    'B_per_pool': B_PER_POOL, 'surveys_clean': N_SURVEYS_CLEAN,
                                                    'surveys_harmful': N_SURVEYS_HARM})
    if args.smoke:
        print('smoke ok', f"{out['minutes']:.1f} min")
        return
    write_json(out, result_file('mmd_monitor_final', args.set))
    write_md(out, os.path.join(RESULTS_DIR, 'mmd_monitor_final_summary.md'))


if __name__ == '__main__':
    main()
