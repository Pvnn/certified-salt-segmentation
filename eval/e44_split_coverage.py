"""Salt-coverage distribution per part of the original split and of the clean split. Replays SaltDataModule's default split (train_test_split on the image
order of train.csv, random_state 42, test 0.1, then validation 0.1 of the rest, no stratification)
on the mask PNGs; coverage classes as in the clean split: 0 empty, (0, 0.1], (0.1, 0.5], > 0.5.
"""
import csv
import os

import numpy as np
from skimage import io
from sklearn.model_selection import train_test_split

from common import ROOT, provenance, write_json

DATA = os.path.join(ROOT, 'data')


def main():
    with open(os.path.join(DATA, 'train.csv')) as f:
        ids = [r[0] for r in csv.reader(f)][1:]
    cov = np.array([(io.imread(os.path.join(DATA, 'train', 'masks', f'{i}.png'), as_gray=True) > 0).mean()
                    for i in ids])
    cls = np.where(cov == 0, 0, np.where(cov <= 0.1, 1, np.where(cov <= 0.5, 2, 3)))
    idx = np.arange(len(ids))
    rest, test = train_test_split(idx, test_size=0.1, random_state=42)
    train, val = train_test_split(rest, test_size=0.1, random_state=42)
    out = {}
    for k, v in (('train', train), ('validation', val), ('test', test)):
        c = np.bincount(cls[v], minlength=4)
        out[k] = {'n': int(len(v)), 'counts': c.tolist(), 'shares': (c / len(v)).round(4).tolist(),
                  'mean_coverage': float(cov[v].mean())}
        print(k, out[k])
    write_json({'original_split': out, 'classes': ['0', '(0,0.1]', '(0.1,0.5]', '>0.5'],
                'provenance': provenance(__file__, 42)}, 'split_coverage.json')


if __name__ == '__main__':
    main()
