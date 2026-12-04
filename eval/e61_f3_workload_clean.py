"""F3 interpreter workload after adaptation on the clean ten-draw run. CPU only; reads cached outputs.

For each draw of protocol P at K = 100 (results/cache/v2_mtl_cnaug_long_clean/f3_blocked_tiles_10,
written by e34), the RCPS threshold for alpha = 0.10 is fitted on the calibration salt tiles,
as in e51 part workload, and the held-out tiles are scored per inline section:
  sections_opened  held-out sections with at least one tile that has predicted salt
  flagged_share    share of held-out tiles with predicted salt
  false_salt_px_per_tile  mean false-salt pixels per held-out tile (128 x 128 grid)

Writes results/f3_workload_v2_mtl_cnaug_long_clean.json. Used for the F3 rows of the
interpreter-workload table in the Supplementary Material and Section 6.3.
"""
import os

import numpy as np

from common import ROOT, write_json
from e14_conformal import loss_curves, rcps_lambda
from e21_f3_zero_shot import TILES

ALPHA = 0.10
TILE_DIR = os.path.join(ROOT, 'results', 'cache', 'v2_mtl_cnaug_long_clean', 'f3_blocked_tiles_10')


def main():
    t = np.load(TILES)
    sec, vol = t['section'], t['volume']
    z0 = np.load(os.path.join(TILE_DIR, 'zero_shot.npz'))
    y = z0['y'].astype(bool)
    y = y[:, 0] if y.ndim == 4 else y
    salt = y.reshape(len(y), -1).any(1)
    draws = []
    for r in range(10):
        d = np.load(os.path.join(TILE_DIR, f'P_K100_draw{r}.npz'))
        p = d['p'].astype(np.float32)
        cal, held = d['cal'], d['held']
        cs = cal[salt[cal]]
        thr = 1 - rcps_lambda(loss_curves(p[cs], y[cs]), ALPHA)
        per = []
        for v, s in sorted(set(zip(vol[held], sec[held]))):
            h = held[(vol[held] == v) & (sec[held] == s)]
            pr = p[h] >= thr
            f = pr.reshape(len(h), -1).any(1)
            per.append({'tiles': int(len(h)), 'flagged': int(f.sum()),
                        'false_salt_px': float((pr & ~y[h]).reshape(len(h), -1).sum()),
                        'salt_tiles': int(salt[h].sum())})
        n_t = sum(q['tiles'] for q in per)
        rec = {'draw': r, 'threshold': float(thr), 'n_sections': len(per),
               'sections_opened': int(sum(q['flagged'] > 0 for q in per)),
               'tiles_per_section_mean': n_t / len(per),
               'flagged_share': sum(q['flagged'] for q in per) / n_t,
               'false_salt_px_per_tile': sum(q['false_salt_px'] for q in per) / n_t,
               'salt_tile_share': sum(q['salt_tiles'] for q in per) / n_t}
        print(rec, flush=True)
        draws.append(rec)
    write_json({'set': 'v2_mtl_cnaug_long_clean', 'alpha': ALPHA, 'K': 100, 'draws': draws,
                'definitions': __doc__}, 'f3_workload_v2_mtl_cnaug_long_clean.json')


if __name__ == '__main__':
    main()
