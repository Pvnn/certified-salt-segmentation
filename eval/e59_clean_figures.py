"""Clean-protocol versions of Fig_Conformal and Fig_Selective (CPU; cache of v2_mtl_cnaug_long_clean).

Fig_Conformal  missed-salt fraction on the clean test part against alpha (0.01, 0.02, 0.05, 0.10,
               0.15, 0.20) for CRC (dashed) and RCPS (solid, delta 0.1), thresholds fitted on the
               calibration salt images, per regime (ensemble, MC dropout, single model); the curves
               are written to results/clean_conformal_curves.json in the layout of e14
               (regimes.<regime>.<method>.<alpha>.test_missed_salt) and drawn with e22.conformal.
Fig_Selective  risk-coverage curves on the clean test part, e22.selective unchanged.
Output: figures/v2_mtl_cnaug_long_clean/Fig_Conformal.png, Fig_Selective.png.
"""
import os

import numpy as np

import e22_framework_figures as e22
from common import ROOT, write_json
from e14_conformal import ALPHAS, crc_lambda, loss_curves, rcps_lambda
from e57_clean_analyses import SET, load


def main():
    out = {'set': SET, 'alphas': ALPHAS, 'fit': 'calibration', 'regimes': {}}
    for reg, key in (('ensemble', 'ensemble'), ('single', 'deterministic'), ('mc', 'mc_dropout')):
        yc, pc = load('calibration', reg)
        yt, pt = load('test', reg)
        sc, st = yc.reshape(len(yc), -1).any(1), yt.reshape(len(yt), -1).any(1)
        Lc, Lt = loss_curves(pc[sc], yc[sc]), loss_curves(pt[st], yt[st])
        out['regimes'][key] = {m: {str(a): {'probability_threshold': float(1 - f(Lc, a)),
                                            'test_missed_salt': float(Lt[:, int(round(f(Lc, a) * 1000))].mean())}
                                   for a in ALPHAS}
                               for m, f in (('rcps', rcps_lambda), ('crc', crc_lambda))}
        print(key, {m: [round(v['test_missed_salt'], 3) for v in d.values()] for m, d in out['regimes'][key].items()})
    path = write_json(out, 'clean_conformal_curves.json')
    out_dir = os.path.join(ROOT, 'figures', SET)
    os.makedirs(out_dir, exist_ok=True)
    e22.RESULTS_DIR = os.path.dirname(path)
    e22.result_file = lambda base, s: 'clean_conformal_curves.json'
    e22.conformal(SET, out_dir)
    e22.selective(SET, out_dir, 0)
    print('wrote', out_dir)


if __name__ == '__main__':
    main()
