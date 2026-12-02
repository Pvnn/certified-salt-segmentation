"""Fixed survey monitor re-evaluated on the clean protocol. GPU pass, then CPU.

Design fixed before any result of this script was seen. The monitor is the one of record (e42),
fixed beforehand, not re-tuned: MMD on the seven standardized per-tile statistics (maha, gda, knn,
amplitude, ens_mi, ens_entropy, pred_share), Gaussian kernel, standardisation (mean, sd) and
bandwidth (median heuristic) computed ONCE on the reference and kept fixed for every permutation;
batch n = 50; 200 permutations (refined to 2000 when the count is <= 1, survey analysis only);
alarm if p < 0.01; survey rule of record = two consecutive batches with p < 0.01.
  models      clean-protocol ensemble v2_mtl_cnaug_long_clean (seeds 0, 1, 2), never tuned on test
  reference   the clean calibration part (300 tiles); densities (maha, gda, knn) on the clean train part
  conditions  untouched clean test part (400 tiles) and every perturbation of e39 (six e07, 18 e10
              coherent sweep, 13 held-out coherent), same generators and seeds as e39, plus a
              NEW band-limited, spatially correlated noise family that is not a sinusoid and not in
              the training augmentation: per image, white Gaussian noise band-pass filtered in the
              2-D Fourier domain to radial wavelengths [L / sqrt 2, L sqrt 2] px, scaled to standard
              deviation A, added to the [0, 1] image and clipped; L in {4, 10, 25} px,
              A in {0.05, 0.1, 0.2, 0.3}; rng seed [2, 1000 A, L]
  harm        per condition, missed salt (mean over salt tiles) with a 95% image-bootstrap interval at
              two thresholds: the clean RCPS alpha = 0.10 threshold (0.107) and the original-protocol
              threshold (0.215); verdict harmful / borderline / within as in e39
  (1) per batch  clean test: 1000 batches of 50 without replacement, false-alarm rate, Wilson 95%;
                 every condition: 500 batches, alarm rate, Wilson 95% (alarm rate against
                 missed salt per condition)
  (2) survey     m = 10, 20 consecutive batches, rules per batch / Bonferroni / two consecutive as in
                 e42; 500 clean surveys of 20 batches (halves give m = 10); 100 surveys per condition
                 that is harmful or borderline at either threshold
  (3) half ref.   held-out-half reference: 200 random halvings of the calibration part; reference = one
                 half (150), MMD refitted on it; false alarms on 5 batches of 50 from the other half
                 and on 5 batches of 50 from clean test per halving (1000 batches each)
Outputs: results/clean_monitor_<set>.json, results/clean_monitor_summary.md.
"""
import argparse
import json
import os
import time

import numpy as np

from common import RESULTS_DIR, cache_dir, provenance, seed_everything, write_json

SET = 'v2_mtl_cnaug_long_clean'
THR_CLEAN, THR_ORIG = 0.107, 0.215
BAND_L, BAND_A = (4, 10, 25), (0.05, 0.1, 0.2, 0.3)
B_CLEAN, B_COND, N_SURV_CLEAN, N_SURV_COND, N_HALVINGS = 1000, 500, 500, 100, 200
N_BOOT, ALPHA, SEED = 2000, 0.10, 48


def band_noise(test, amp, wl, rng):
    from e07_ood import MEAN, STD
    n, _, h, w = test.shape
    fy, fx = np.meshgrid(np.fft.fftfreq(h), np.fft.fftfreq(w), indexing='ij')
    fr = np.hypot(fy, fx)
    keep = (fr >= 1 / (wl * np.sqrt(2))) & (fr <= np.sqrt(2) / wl)
    raw = test * STD[None] + MEAN[None]
    out = np.empty_like(test)
    for i in range(n):
        z = np.real(np.fft.ifft2(np.fft.fft2(rng.normal(size=(h, w))) * keep))
        r = np.clip(raw[i, 0] + amp * z / (z.std() + 1e-12), 0, 1).astype(np.float32)
        out[i] = (np.repeat(r[None], 3, 0) - MEAN) / STD
    return out


def gpu_stats(cache, limit=None):
    """Seven statistics and the full per-tile missed-salt curve (salt tiles, float16) for every condition."""
    import torch
    from tqdm import tqdm
    from torch.utils.data import DataLoader
    from common import data_module, model_set, sigmoid
    from e07_ood import PERTURBATIONS, entropy_bits, perturb
    from e10_coherent_noise import AMPLITUDES, WAVELENGTHS, add_coherent_noise
    from e14_conformal import loss_curves
    from e17_shift_gate import Density, Runner, image_scores
    from e35_monitor_extended import STATS
    from e39_clean_protocol import HELD_OUT
    from src.datasets.salt_dataset import SaltDataset

    members = model_set(SET)
    dm = data_module(batch_size=16, split='clean')
    runner = Runner(members)
    train_ds = SaltDataset(dm.datasets[0], dm.orig_img_size, dm.orig_img_size, dm.valid_transform)
    feats, cls, seen = [], [], 0
    for b in tqdm(DataLoader(train_ds, batch_size=64), desc='train features'):
        x = b['input'].numpy()
        feats.append(runner(x, members=False)['feat'])
        cls.append((b['mask'].numpy().reshape(len(x), -1) > 0).any(1).astype(int))
        seen += len(x)
        if limit and seen >= 4 * limit:
            break
    dens = Density(np.concatenate(feats), np.concatenate(cls))
    del feats

    def images(loader):
        xs, ys = [], []
        for b in loader:
            xs.append(b['input'].numpy()); ys.append(np.asarray(b['mask']) > 0)
            if limit and sum(len(v) for v in xs) >= limit:
                break
        y = np.concatenate(ys)
        return np.concatenate(xs).astype(np.float32), (y[:, 0] if y.ndim == 4 else y)

    cal, _ = images(dm.calib_dataloader())
    test, y = images(dm.test_dataloader())
    salt = y.reshape(len(y), -1).any(1)

    def stats(imgs, with_loss):
        out = {}
        for s0 in range(0, len(imgs), 100):
            run = runner(imgs[s0:s0 + 100])
            s = image_scores(run, imgs[s0:s0 + 100], dens)
            p = sigmoid(run['z']).mean(0)
            s['ens_entropy'] = entropy_bits(p).mean((1, 2))
            s['pred_share'] = (p >= 0.5).mean((1, 2))
            part = {k: np.asarray(s[k], np.float64) for k in STATS}
            if with_loss:
                yc, sc = y[s0:s0 + 100], salt[s0:s0 + 100]
                part['loss'] = loss_curves(p[sc], yc[sc]).astype(np.float16)
            for k, v in part.items():
                out.setdefault(k, []).append(v)
        return {k: np.concatenate(v) for k, v in out.items()}

    todo = [('clean test', 'clean', lambda: test)]
    for kind in PERTURBATIONS:
        def gen(kind=kind):
            prng = np.random.default_rng([0, PERTURBATIONS.index(kind)])
            return np.stack([perturb(test[i], kind, prng)[0] for i in range(len(test))]).astype(np.float32)
        todo.append((kind, 'e07 perturbation', gen))
    for wl in WAVELENGTHS:
        for amp in AMPLITUDES[1:]:
            todo.append((f'coherent A={amp} L={wl}', 'e10 coherent sweep',
                         lambda amp=amp, wl=wl: add_coherent_noise(
                             test, amp, wl, np.random.default_rng([0, int(amp * 1000), wl])).astype(np.float32)))
    for amp, wl in HELD_OUT:
        todo.append((f'held-out A={amp} L={wl}', 'held-out coherent (outside augmentation range)',
                     lambda amp=amp, wl=wl: add_coherent_noise(
                         test, amp, wl, np.random.default_rng([1, int(amp * 1000), wl])).astype(np.float32)))
    for wl in BAND_L:
        for amp in BAND_A:
            todo.append((f'band noise A={amp} L={wl}', 'band-limited noise (new)',
                         lambda amp=amp, wl=wl: band_noise(test, amp, wl, np.random.default_rng([2, int(amp * 1000), wl]))))
    if limit:
        todo = [t for t in todo if t[0] in ('clean test', 'random_noise', 'coherent A=0.3 L=10',
                                            'band noise A=0.2 L=10', 'band noise A=0.3 L=4')]
    conds = {'reference (calibration)': stats(cal, False)}
    groups = {}
    for name, group, gen in todo:
        conds[name] = stats(gen(), True)
        groups[name] = group
        print(name, flush=True)
    del runner
    torch.cuda.empty_cache()
    np.savez_compressed(cache, **{f'{c}|{k}': v for c, d in conds.items() for k, v in d.items()})
    with open(cache.replace('.npz', '_groups.json'), 'w') as f:
        json.dump(groups, f)


def wilson(k, n, z=1.96):
    from e42_mmd_monitor_final import wilson as w
    return w(k, n, z)


def main():
    import e42_mmd_monitor_final as e42
    from e14_conformal import GRID
    from e39_clean_protocol import load_stats, verdict
    ap = argparse.ArgumentParser()
    ap.add_argument('--smoke', action='store_true')
    ap.add_argument('--recache', action='store_true')
    args = ap.parse_args()
    global B_CLEAN, B_COND, N_SURV_CLEAN, N_SURV_COND, N_HALVINGS, N_BOOT
    if args.smoke:
        B_CLEAN, B_COND, N_SURV_CLEAN, N_SURV_COND, N_HALVINGS, N_BOOT = 40, 20, 4, 2, 4, 100
    seed_everything(SEED)
    rng = np.random.default_rng(SEED)
    t0 = time.time()
    cdir = cache_dir(SET)
    cache = os.path.join(cdir, 'clean_monitor_r3_smoke.npz' if args.smoke else 'clean_monitor_r3_stats.npz')
    if args.recache or not os.path.exists(cache):
        gpu_stats(cache, limit=112 if args.smoke else None)
    print(f'stats ready | {(time.time() - t0) / 60:.1f} min', flush=True)
    conds, groups = load_stats(cache)
    ref = conds.pop('reference (calibration)')

    # check against the e39 cache (same generators and seeds; must match up to GPU nondeterminism)
    old = os.path.join(cdir, 'clean_protocol_stats.npz')
    check = {}
    if os.path.exists(old) and not args.smoke:
        o = np.load(old)
        for c in ('clean test', 'random_noise', 'coherent A=0.3 L=10'):
            check[c] = {k: float(np.max(np.abs(o[f'{c}|{k}'] - conds[c][k]))) for k in e42.STATS}
        check['reference'] = {k: float(np.max(np.abs(o[f'reference (calibration)|{k}'] - ref[k]))) for k in e42.STATS}
    print('max abs difference to e39 cache', check, flush=True)

    col = lambda thr: int(round((1 - thr) * (len(GRID) - 1)))

    def harm(loss, thr):
        v = loss[:, col(thr)].astype(np.float64)
        m = rng.choice(v, (N_BOOT, len(v))).mean(1)
        lo, hi = float(np.quantile(m, 0.025)), float(np.quantile(m, 0.975))
        return {'missed_salt': float(v.mean()), 'missed_ci95': [lo, hi], 'verdict': verdict(lo, hi, ALPHA)}

    mmd = e42.MMD7(e42.matrix(ref))
    clean = conds['clean test']
    n_clean = len(clean[e42.STATS[0]])
    K_clean = mmd.kernel(e42.matrix(clean))
    pv = e42.batch_pvalues(mmd, K_clean, n_clean, B_CLEAN, rng)
    k = int((pv < e42.LEVEL).sum())
    out = {'set': SET, 'statistics': list(e42.STATS), 'n': e42.N, 'level': e42.LEVEL, 'permutations': e42.PERM,
           'n_reference': mmd.n_ref, 'gamma': float(mmd.gamma), 'thresholds': {'clean': THR_CLEAN, 'original': THR_ORIG},
           'check_vs_e39_cache': check,
           'clean': {'n_batches': B_CLEAN, 'alarms': k, 'rate': k / B_CLEAN, 'wilson95': wilson(k, B_CLEAN),
                     'harm_clean_thr': harm(clean['loss'], THR_CLEAN), 'harm_orig_thr': harm(clean['loss'], THR_ORIG)}}
    print(f"clean false alarms {k}/{B_CLEAN} | {(time.time() - t0) / 60:.1f} min", flush=True)

    rows, survey_conds = [], []
    for name, c in conds.items():
        if name == 'clean test':
            continue
        Kc = mmd.kernel(e42.matrix(c))
        p = e42.batch_pvalues(mmd, Kc, len(c[e42.STATS[0]]), B_COND, rng)
        a = int((p < e42.LEVEL).sum())
        r = {'label': name, 'group': groups.get(name, ''), 'n_batches': B_COND, 'alarms': a,
             'alarm_rate': a / B_COND, 'wilson95': wilson(a, B_COND),
             'harm_clean_thr': harm(c['loss'], THR_CLEAN), 'harm_orig_thr': harm(c['loss'], THR_ORIG)}
        rows.append(r)
        if r['harm_clean_thr']['verdict'] != 'within' or r['harm_orig_thr']['verdict'] != 'within':
            survey_conds.append(name)
        print(f"{name:28s} missed {r['harm_clean_thr']['missed_salt']:.3f} {r['harm_clean_thr']['verdict']:10s} | "
              f"@0.215 {r['harm_orig_thr']['missed_salt']:.3f} {r['harm_orig_thr']['verdict']:10s} | "
              f"alarm {a / B_COND:.3f}", flush=True)
        del Kc
    out['conditions'] = rows

    # (2) surveys
    M = max(e42.SURVEY_M)
    pv_c = e42.batch_pvalues(mmd, K_clean, n_clean, N_SURV_CLEAN * M, rng, refine=True)
    survey = {'clean': e42.summarise_rules(pv_c, True), 'conditions': {}}
    print('survey clean', {m: {r: round(v['rate'], 4) for r, v in d.items()} for m, d in survey['clean'].items()},
          f'| {(time.time() - t0) / 60:.1f} min', flush=True)
    for name in survey_conds:
        c = conds[name]
        Kc = mmd.kernel(e42.matrix(c))
        p = e42.batch_pvalues(mmd, Kc, len(c[e42.STATS[0]]), N_SURV_COND * M, rng, refine=True)
        survey['conditions'][name] = e42.summarise_rules(p, False)
        print('survey', name, {r: round(v['rate'], 3) for r, v in survey['conditions'][name]['20'].items()}, flush=True)
        del Kc
    out['survey'] = survey

    # (3) held-out-half reference
    R = e42.matrix(ref)
    fa_half, fa_test = [], []
    for _ in range(N_HALVINGS):
        perm = rng.permutation(len(R))
        a_idx, b_idx = perm[:len(R) // 2], perm[len(R) // 2:]
        m2 = e42.MMD7(R[a_idx])
        Kb = m2.kernel(R[b_idx])
        fa_half += list(e42.batch_pvalues(m2, Kb, len(b_idx), 5, rng) < e42.LEVEL)
        Kt = m2.kernel(e42.matrix(clean))
        fa_test += list(e42.batch_pvalues(m2, Kt, n_clean, 5, rng) < e42.LEVEL)
    out['held_out_half_reference'] = {
        'n_halvings': N_HALVINGS, 'reference_size': len(R) // 2,
        'other_half': {'n_batches': len(fa_half), 'rate': float(np.mean(fa_half)), 'wilson95': wilson(int(np.sum(fa_half)), len(fa_half))},
        'clean_test': {'n_batches': len(fa_test), 'rate': float(np.mean(fa_test)), 'wilson95': wilson(int(np.sum(fa_test)), len(fa_test))}}
    print('held-out-half reference', out['held_out_half_reference'], flush=True)

    out['minutes'] = (time.time() - t0) / 60
    out['definitions'] = __doc__
    out['provenance'] = provenance(__file__, SEED, {'B_clean': B_CLEAN, 'B_cond': B_COND, 'surveys_clean': N_SURV_CLEAN,
                                                    'surveys_cond': N_SURV_COND, 'halvings': N_HALVINGS})
    if args.smoke:
        print('smoke ok', f"{out['minutes']:.1f} min")
        return
    write_json(out, f'clean_monitor_{SET}.json')
    write_md(out, os.path.join(RESULTS_DIR, 'clean_monitor_summary.md'))


def write_md(o, path):
    c = o['clean']
    L = ['# Fixed MMD monitor on the clean protocol', '',
         f"Reference: clean calibration part ({o['n_reference']} tiles). Clean test false alarms: {c['alarms']}/"
         f"{c['n_batches']} = {c['rate']:.3f} [{c['wilson95'][0]:.3f}, {c['wilson95'][1]:.3f}].", '',
         '| condition | group | missed @0.107 [95%] | verdict | missed @0.215 [95%] | verdict | alarm rate [Wilson 95%] |',
         '|---|---|---|---|---|---|---|']
    for r in o['conditions']:
        a, b = r['harm_clean_thr'], r['harm_orig_thr']
        L.append(f"| {r['label']} | {r['group']} | {a['missed_salt']:.3f} [{a['missed_ci95'][0]:.3f}, {a['missed_ci95'][1]:.3f}] | "
                 f"{a['verdict']} | {b['missed_salt']:.3f} [{b['missed_ci95'][0]:.3f}, {b['missed_ci95'][1]:.3f}] | {b['verdict']} | "
                 f"{r['alarm_rate']:.3f} [{r['wilson95'][0]:.3f}, {r['wilson95'][1]:.3f}] |")
    L += ['', '## Surveys', '', '| m | rule | clean false alarm [Wilson 95%] |', '|---|---|---|']
    for m, d in o['survey']['clean'].items():
        for rule, v in d.items():
            L.append(f"| {m} | {rule} | {v['rate']:.3f} [{v['wilson95'][0]:.3f}, {v['wilson95'][1]:.3f}] |")
    L += ['', '| condition | m | per batch | Bonferroni | two consecutive (rate / mean delay) |', '|---|---|---|---|---|']
    for name, d in o['survey']['conditions'].items():
        for m, rr in d.items():
            cells = [f"{v['rate']:.2f} / {v['mean_delay_batches']:.2f}" if v['mean_delay_batches'] is not None
                     else f"{v['rate']:.2f} / -" for v in rr.values()]
            L.append(f"| {name} | {m} | " + ' | '.join(cells) + ' |')
    h = o['held_out_half_reference']
    L += ['', f"Held-out-half reference ({h['n_halvings']} halvings, reference {h['reference_size']} tiles): "
          f"false alarms on the other half {h['other_half']['rate']:.3f} {h['other_half']['wilson95']}, "
          f"on clean test {h['clean_test']['rate']:.3f} {h['clean_test']['wilson95']}.", '',
          f"Runtime {o['minutes']:.1f} min.", '']
    with open(path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(L))
    print('Wrote', path)


if __name__ == '__main__':
    main()
