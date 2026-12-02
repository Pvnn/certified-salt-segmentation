"""Conformal risk control of the missed-salt rate (framework item F1). CPU only, from the cache.

Conformal risk control (Angelopoulos, Bates, Fisch, Lei, Schuster; ICLR 2024) chooses a
threshold on the calibration split so that the expected loss on a new exchangeable image
is at most alpha. Here:
  prediction    C_lam(x) = {pixels with P(salt) >= 1 - lam}, lam in [0, 1]
  loss          L_i(lam) = 1 - |C_lam(x_i) & Y_i| / |Y_i|, the fraction of the image's salt
                that is missed (false-negative rate); non-increasing in lam, bounded by B = 1
  population    images whose ground truth contains salt, so the guarantee reads
                E[missed-salt fraction | image contains salt] <= alpha
  threshold     lam_hat = inf{lam : n/(n+1) * Rhat_n(lam) + B/(n+1) <= alpha},
                Rhat_n = mean calibration loss, on a grid of 1001 values of lam
Calibration = validation split, evaluation = test split. Reported per alpha and regime:
probability threshold 1 - lam_hat, test missed-salt fraction (image-bootstrap 95% CI), the
fraction of test images whose own missed fraction exceeds alpha, and the cost: salt
precision, predicted-salt area relative to ground truth, false-positive rate on
background, Kaggle mAP of the thresholded mask, and on images without salt the share
with any predicted salt.
High-confidence variant (RCPS; Bates, Angelopoulos, Lei, Malik, Jordan, J. ACM 2021): CRC
controls the expected risk over draws of the calibration set, so about half of the draws
give a realised risk above alpha. RCPS instead picks the smallest lam whose Hoeffding-
Bentkus upper confidence bound is below alpha for it and every larger lam, so that
P(risk > alpha) <= delta (delta = 0.1).
Validity check: validation and test are pooled and re-split at random R times into a
calibration part of the validation size and an evaluation part; the mean realised risk
must be <= alpha and the realised risks follow the Beta-type distribution of the theory.
"""
import argparse
import os

import numpy as np
from scipy.stats import binom

from common import cache_dir, cached_members, provenance, result_file, seed_everything, sigmoid, write_json
from src.utils.metric import indiv_scores

ALPHAS = [0.01, 0.02, 0.05, 0.10, 0.15, 0.20]
DELTA = 0.1
GRID = np.linspace(0, 1, 1001)


def mc_mean(z_mc, chunk=50):
    """Mean MC probability, in chunks so the float32 copy of all passes is never held at once."""
    return np.concatenate([sigmoid(np.asarray(z_mc[s:s + chunk], np.float32)).mean(1)
                           for s in range(0, len(z_mc), chunk)])


def load(split, set_name):
    get = lambda k, mmap=None: np.load(os.path.join(cache_dir(set_name), f'{split}_{k}.npy'), mmap_mode=mmap)
    members = cached_members(set_name)
    y = get('mask').astype(bool)
    p = {'deterministic': sigmoid(get(f'z_det_{members[0]}').astype(np.float32)),
         'mc_dropout': mc_mean(get('z_mc', 'r')),
         'ensemble': np.mean([sigmoid(get(f'z_det_{m}').astype(np.float32)) for m in members], 0)}
    return y, p


def loss_curves(p, y):
    """(n_salt_images, len(GRID)) missed-salt fraction for every lam; via per-image sorted probabilities."""
    rows = []
    for pi, yi in zip(p, y):
        ps = np.sort(pi[yi])                          # salt-pixel probabilities, ascending
        thr = 1 - GRID                                # pixel kept iff p >= thr
        missed = np.searchsorted(ps, thr, side='left')
        rows.append(missed / len(ps))
    return np.array(rows)


def crc_lambda(losses, alpha, B=1.0):
    n = len(losses)
    risk = losses.mean(0)
    ok = n / (n + 1) * risk + B / (n + 1) <= alpha
    return GRID[np.argmax(ok)] if ok.any() else 1.0


def hb_pvalue(rhat, n, alpha):
    """Hoeffding-Bentkus p-value for H0: risk >= alpha, losses in [0, 1] (Bates et al. 2021, Prop. 3)."""
    a = np.minimum(rhat, alpha)
    with np.errstate(divide='ignore', invalid='ignore'):
        h1 = np.where(a > 0, a * np.log(a / alpha), 0) + (1 - a) * np.log((1 - a) / (1 - alpha))
    hoeffding = np.exp(-n * h1)
    bentkus = np.e * binom.cdf(np.ceil(n * rhat), n, alpha)
    return np.minimum(hoeffding, bentkus)


def rcps_lambda(losses, alpha, delta=DELTA):
    ok = hb_pvalue(losses.mean(0), len(losses), alpha) < delta
    if not ok[-1]:
        return 1.0
    # smallest lam such that the bound holds for it and every larger lam
    bad = np.where(~ok)[0]
    return GRID[bad[-1] + 1] if len(bad) else GRID[0]


def costs(p, y, thr):
    pred = p >= thr
    salt = y.reshape(len(y), -1).any(1)
    tp = (pred & y).sum()
    out = {'salt_precision': float(tp / max(pred.sum(), 1)),
           'predicted_area_over_gt_area': float(pred[salt].sum() / max(y[salt].sum(), 1)),
           'background_fpr': float((pred & ~y).sum() / max((~y).sum(), 1)),
           'kaggle_map': float(indiv_scores(y.astype(np.uint8), pred.astype(np.uint8)).mean()),
           'empty_images_with_predicted_salt': float(pred[~salt].reshape((~salt).sum(), -1).any(1).mean())}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--set', default='v2_mtl_long')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--n-boot', type=int, default=1000)
    ap.add_argument('--resplits', type=int, default=1000)
    args = ap.parse_args()
    seed_everything(args.seed)
    rng = np.random.default_rng(args.seed)

    y_val, p_val = load('val', args.set)
    y_test, p_test = load('test', args.set)
    sv = y_val.reshape(len(y_val), -1).any(1)
    st = y_test.reshape(len(y_test), -1).any(1)
    out = {'set': args.set, 'members': cached_members(args.set), 'alphas': ALPHAS, 'delta': DELTA,
           'n_cal_salt_images': int(sv.sum()), 'n_test_salt_images': int(st.sum()), 'regimes': {}}

    for regime in p_val:
        Lv = loss_curves(p_val[regime][sv], y_val[sv])
        Lt = loss_curves(p_test[regime][st], y_test[st])
        pool = np.concatenate([Lv, Lt])
        block = {'default_threshold_0.5': {'test_missed_salt': float(Lt[:, 500].mean()),
                                            **costs(p_test[regime], y_test, 0.5)}}
        idx = lambda lam: int(round(lam * (len(GRID) - 1)))
        for method, chooser in (('crc', crc_lambda), ('rcps', rcps_lambda)):
          block[method] = {}
          for alpha in ALPHAS:
            lam = chooser(Lv, alpha)
            per_img = Lt[:, idx(lam)]
            boot = [per_img[rng.integers(0, len(per_img), len(per_img))].mean() for _ in range(args.n_boot)]
            realised = []
            for _ in range(args.resplits):
                perm = rng.permutation(len(pool))
                cal, ev = pool[perm[:len(Lv)]], pool[perm[len(Lv):]]
                realised.append(ev[:, idx(chooser(cal, alpha))].mean())
            realised = np.array(realised)
            block[method][str(alpha)] = {
                'lambda_hat': float(lam), 'probability_threshold': float(1 - lam),
                'test_missed_salt': float(per_img.mean()),
                'test_missed_salt_ci95': [float(x) for x in np.percentile(boot, [2.5, 97.5])],
                'test_share_images_above_alpha': float((per_img > alpha).mean()),
                **costs(p_test[regime], y_test, 1 - lam),
                'resplit_mean_risk': float(realised.mean()),
                'resplit_share_risk_above_alpha': float((realised > alpha).mean()),
                'resplit_risk_p95': float(np.percentile(realised, 95))}
        out['regimes'][regime] = block
        print(f'== {args.set} {regime}  (default 0.5: missed {block["default_threshold_0.5"]["test_missed_salt"]:.3f},'
              f' mAP {block["default_threshold_0.5"]["kaggle_map"]:.3f})')
        for method in ('crc', 'rcps'):
          for a, b in block[method].items():
            print(f"  {method:4s} alpha {a:>5}: thr {b['probability_threshold']:.3f}  test missed {b['test_missed_salt']:.3f} "
                  f"{np.round(b['test_missed_salt_ci95'], 3)}  resplit mean {b['resplit_mean_risk']:.3f} "
                  f"(>alpha {b['resplit_share_risk_above_alpha']:.2f})  precision {b['salt_precision']:.3f}  "
                  f"area x{b['predicted_area_over_gt_area']:.2f}  mAP {b['kaggle_map']:.3f}")

    out['definitions'] = __doc__
    out['provenance'] = provenance(__file__, args.seed, {'n_boot': args.n_boot, 'resplits': args.resplits,
                                                        'grid': len(GRID)})
    write_json(out, result_file('conformal', args.set))


if __name__ == '__main__':
    main()
