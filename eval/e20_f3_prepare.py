"""Cut TGS-style 101 x 101 salt tiles from the Netherlands F3 facies benchmark. CPU.

Data: Alaudah et al., "A machine-learning benchmark for facies classification",
Interpretation 7(3), 2019; Zenodo 10.5281/zenodo.3755060 (MIT licence), data.zip
(md5 bc5932279831a95c0b244fd765376d85), unpacked to data_external/f3_facies/extracted/data.
Arrays are (inline, crossline, depth sample), amplitudes in [-1, 1]; labels 0-5, where
5 = Zechstein group (evaporites; salt diapirs in the east of the survey), checked from
the arrays: class 5 lies deepest with class 4 and at high crossline indices (east).
Salt mask = label 5. This is an interval label from reinterpreted horizons, not a traced
salt boundary, so boundary metrics on F3 are not reported.
Tiles: vertical sections every SECTION_STEP inlines and every SECTION_STEP crosslines of
each benchmark volume (train, test1, test2), transposed to depth x lateral like the TGS
images; 101 x 101 windows at depth offsets 0, 77, 154 and a lateral stride of 50.
Selection (seeded): every window that contains salt is a candidate; up to MAX_SALT salt
tiles are drawn, plus half as many salt-free tiles drawn from all depths, so one third of
the tiles are empty, close to TGS (33.75% of test images).
Amplitude: one linear map for the whole survey, grey = 121.57 + 41.75 * amp / sd_F3,
clipped to [0, 255], so the grey-level mean and standard deviation match the TGS training
images (121.57, 41.75; measured on every 8th training image). The map is fixed in
advance, not fitted per tile.
Output: data_external/f3_facies/tiles/f3_tiles.npz with images (N, 101, 101) uint8, masks
(N, 101, 101) uint8 (0 / 255), and per tile the benchmark volume, orientation, section
index, lateral and depth offsets.
"""
import argparse
import json
import os

import numpy as np

from common import ROOT

SRC = os.path.join(ROOT, 'data_external', 'f3_facies', 'extracted', 'data')
OUT = os.path.join(ROOT, 'data_external', 'f3_facies', 'tiles')
VOLUMES = {'train': 'train/train', 'test1': 'test_once/test1', 'test2': 'test_once/test2'}
TILE, LAT_STRIDE, DEPTHS = 101, 50, (0, 77, 154)
SECTION_STEP = 10
SALT_CLASS = 5
MAX_SALT = 1200
TGS_MEAN, TGS_STD = 121.57, 41.75


def sections(seis, lab, step):
    """Yield (orientation, index, depth x lateral seismic, labels) for inline and crossline sections."""
    for i in range(0, seis.shape[0], step):
        yield 'inline', i, np.asarray(seis[i]).T, np.asarray(lab[i]).T
    for j in range(0, seis.shape[1], step):
        yield 'crossline', j, np.asarray(seis[:, j]).T, np.asarray(lab[:, j]).T


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)

    vols = {k: (np.load(f'{SRC}/{v}_seismic.npy', mmap_mode='r'), np.load(f'{SRC}/{v}_labels.npy', mmap_mode='r'))
            for k, v in VOLUMES.items()}
    sd = float(np.sqrt(np.mean([np.mean(np.asarray(s[::5]) ** 2) for s, _ in vols.values()])))

    salt, empty = [], []
    for vname, (seis, lab) in vols.items():
        for orient, idx, sec, lsec in sections(seis, lab, SECTION_STEP):
            for d0 in DEPTHS:
                for x0 in range(0, sec.shape[1] - TILE + 1, LAT_STRIDE):
                    m = lsec[d0:d0 + TILE, x0:x0 + TILE] == SALT_CLASS
                    rec = (vname, orient, idx, x0, d0)
                    (salt if m.any() else empty).append(rec)
    pick_salt = [salt[i] for i in rng.choice(len(salt), min(MAX_SALT, len(salt)), replace=False)]
    pick_empty = [empty[i] for i in rng.choice(len(empty), len(pick_salt) // 2, replace=False)]
    chosen = pick_salt + pick_empty

    images, masks = [], []
    for vname, orient, idx, x0, d0 in chosen:
        seis, lab = vols[vname]
        sec = np.asarray(seis[idx] if orient == 'inline' else seis[:, idx]).T
        lsec = np.asarray(lab[idx] if orient == 'inline' else lab[:, idx]).T
        amp = sec[d0:d0 + TILE, x0:x0 + TILE]
        images.append(np.clip(TGS_MEAN + TGS_STD * amp / sd, 0, 255).round().astype(np.uint8))
        masks.append(((lsec[d0:d0 + TILE, x0:x0 + TILE] == SALT_CLASS) * 255).astype(np.uint8))
    images, masks = np.stack(images), np.stack(masks)
    meta = np.array(chosen, dtype=object)

    os.makedirs(OUT, exist_ok=True)
    np.savez_compressed(os.path.join(OUT, 'f3_tiles.npz'), images=images, masks=masks,
                        volume=meta[:, 0].astype(str), orientation=meta[:, 1].astype(str),
                        section=meta[:, 2].astype(int), lateral=meta[:, 3].astype(int), depth=meta[:, 4].astype(int))
    summary = {'n_tiles': len(images), 'n_salt_tiles': len(pick_salt), 'n_empty_tiles': len(pick_empty),
               'candidates': {'salt': len(salt), 'empty': len(empty)}, 'amplitude_sd_f3': sd,
               'salt_pixel_share': float((masks > 0).mean()),
               'salt_share_in_salt_tiles': float((masks[:len(pick_salt)] > 0).mean()),
               'grey_mean': float(images.mean()), 'grey_std': float(images.std()),
               'per_volume': {v: int((meta[:, 0] == v).sum()) for v in VOLUMES}, 'seed': args.seed,
               'definitions': __doc__}
    with open(os.path.join(OUT, 'f3_tiles_summary.json'), 'w') as f:
        json.dump(summary, f, indent=2)
    print({k: v for k, v in summary.items() if k != 'definitions'})


if __name__ == '__main__':
    main()
