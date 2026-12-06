"""End-to-end figure on a real F3 section: alarm, labels chosen, mask before and after adaptation. CPU.

Model set v2_mtl_cnaug_long (deployed), protocol P of e34 with K = 100 (per-tile outputs saved
by the e34 re-run with --save-tiles). Choices fixed by rule, not by eye:
  draw     the K = 100 draw with the median held-out precision at RCPS alpha = 0.10
  section  the held-out inline section of that draw with the most true salt pixels
(a) Alarm: the fixed MMD monitor of e42 (seven per-tile statistics, reference = TGS validation
    tiles, batches of 50, 200 permutations, alarm at p < 0.01) on 200 random batches of the
    clean TGS test tiles and 200 random batches of the F3 tiles, zero-shot ensemble.
(b) Labels: role of every tiled inline section of the two F3 evaluation volumes in that draw
    (fine-tuning half, calibration half, held out); crosslines are not used by protocol P.
(c) The section: seismic (grey map of e20) with the Zechstein interval label and the outlines
    of the evaluated 101 x 101 tiles.
(d) Before adaptation: zero-shot ensemble at the TGS RCPS alpha = 0.10 threshold (0.215).
(e) After adaptation: fine-tuned ensemble at the threshold renewed on the calibration half.
Tile probabilities (128 x 128) are resized to 101 x 101 and averaged where tiles overlap;
colours are drawn only inside evaluated tiles. Missed salt and precision in (d) and (e) are
computed at 128 x 128 with e34's scoring, on the salt tiles of the shown section and on all
held-out tiles of the draw (the latter equal results/f3_blocked_rerun_<set>.json to 1e-4;
the cache stores float16 probabilities).
Output: figures/<set>/Fig_F3_EndToEnd.{svg,pdf,png}.
Clean protocol (--set v2_mtl_cnaug_long_clean --results f3_blocked_10draws --tiles f3_blocked_tiles_10):
the TGS threshold in (d) is the clean RCPS threshold of results/conformal_<set>.json, and the monitor in
(a) is e48's (reference = clean calibration part; F3 statistics from e58); rates of record from
results/clean_monitor_<set>.json and results/clean_f3_monitor_<set>.json.
"""
import argparse
import json
import os

import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle

import e34_f3_blocked as e34
import e42_mmd_monitor_final as e42
from common import ROOT, cache_dir

SRC = os.path.join(ROOT, 'data_external', 'f3_facies', 'extracted', 'data')
VOLUMES = {'train': 'train/train', 'test1': 'test_once/test1', 'test2': 'test_once/test2'}
TILE, SALT_CLASS, TGS_MEAN, TGS_STD = 101, 5, 121.57, 41.75
TGS_THR, ALPHA_KEY, K = 0.215, 'rcps_0.1', '100'
N_BATCH = 200

INK, MUTED, GRID = '#52514e', '#8a8984', '#e4e3df'
HIT, MISS, FALSE = '#2a78d6', '#eb6834', '#c026a3'
plt.rcParams.update({'font.size': 7, 'axes.titlesize': 7, 'axes.labelsize': 7, 'xtick.labelsize': 6,
                     'ytick.labelsize': 6, 'legend.fontsize': 6, 'text.color': INK, 'axes.labelcolor': INK,
                     'xtick.color': INK, 'ytick.color': INK, 'axes.edgecolor': MUTED, 'axes.linewidth': 0.5,
                     'xtick.major.width': 0.5, 'ytick.major.width': 0.5, 'svg.fonttype': 'none',
                     'pdf.fonttype': 42, 'font.family': 'DejaVu Sans'})


def grey_map():
    """e20's fixed survey-wide amplitude map."""
    vols = {k: np.load(f'{SRC}/{v}_seismic.npy', mmap_mode='r') for k, v in VOLUMES.items()}
    sd = float(np.sqrt(np.mean([np.mean(np.asarray(s[::5]) ** 2) for s in vols.values()])))
    return vols, sd


def mosaic(p, tiles, lat, dep, shape):
    acc, cnt = np.zeros(shape), np.zeros(shape)
    for i in tiles:
        q = cv2.resize(p[i].astype(np.float32), (TILE, TILE), interpolation=cv2.INTER_LINEAR)
        acc[dep[i]:dep[i] + TILE, lat[i]:lat[i] + TILE] += q
        cnt[dep[i]:dep[i] + TILE, lat[i]:lat[i] + TILE] += 1
    out = np.full(shape, np.nan)
    np.divide(acc, cnt, out=out, where=cnt > 0)
    return out, cnt > 0


def overlay(ax, prob, covered, truth, thr):
    pred = (prob >= thr) & covered
    rgba = np.zeros(truth.shape + (4,))
    for m, c in ((pred & truth, HIT), (truth & covered & ~pred, MISS), (pred & ~truth, FALSE)):
        rgba[m] = matplotlib.colors.to_rgba(c, 0.62)
    ax.imshow(rgba, interpolation='none', aspect='auto')


def tile_boxes(ax, tiles, lat, dep):
    for i in tiles:
        ax.add_patch(Rectangle((lat[i] - 0.5, dep[i] - 0.5), TILE, TILE, fill=False, lw=0.35,
                               ec='white', alpha=0.8, ls=(0, (2, 1.5))))


def section_axes(ax, x0, x1, y0, y1, title, show_y, show_x):
    ax.set_xlim(x0 - 0.5, x1 + 0.5)
    ax.set_ylim(y1 + 0.5, y0 - 0.5)
    ax.set_title(title, loc='left', pad=3)
    if show_x:
        ax.set_xlabel('crossline (trace index)')
    if show_y:
        ax.set_ylabel('depth sample')
    else:
        ax.set_yticklabels([])
    for s in ax.spines.values():
        s.set_linewidth(0.4); s.set_color(MUTED)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--set', default='v2_mtl_cnaug_long')
    ap.add_argument('--results', default='f3_blocked_rerun', help='e34 result file base name')
    ap.add_argument('--tiles', default='f3_blocked_tiles', help='e34 --save-tiles directory (in the cache)')
    args = ap.parse_args()
    global TGS_THR
    clean = args.set.endswith('_clean')
    if clean:
        TGS_THR = json.load(open(os.path.join(ROOT, 'results', f'conformal_{args.set}.json')))[
            'regimes']['ensemble']['rcps']['0.1']['probability_threshold']
    cdir = cache_dir(args.set)
    tdir = os.path.join(cdir, args.tiles)
    res = json.load(open(os.path.join(ROOT, 'results', f'{args.results}_{args.set}.json')))['protocol_P'][K]
    T = np.load(os.path.join(ROOT, 'data_external', 'f3_facies', 'tiles', 'f3_tiles.npz'))
    vol, ori, sec = T['volume'], T['orientation'], T['section']
    lat, dep = T['lateral'].astype(int), T['depth'].astype(int)
    zs = np.load(os.path.join(tdir, 'zero_shot.npz'))
    y = zs['y'].astype(bool)

    # ------------------------------------------------ choices by rule
    prec = [r['finetuned']['heldout'][ALPHA_KEY]['salt_precision'] for r in res]
    draw = int(np.argsort(prec)[len(prec) // 2])
    rec = res[draw]
    D = np.load(os.path.join(tdir, f'P_K{K}_draw{draw}.npz'))
    held = D['held']
    salt_px = {}
    for i in held:
        key = (str(vol[i]), str(ori[i]), int(sec[i]))
        salt_px[key] = salt_px.get(key, 0) + int(y[i].sum())
    v_sel, o_sel, s_sel = max(salt_px, key=salt_px.get)
    tiles = np.where((vol == v_sel) & (ori == o_sel) & (sec == s_sel))[0]
    thr_new = rec['finetuned']['thresholds'][ALPHA_KEY]
    print(f'draw {draw} (held-out precision {prec[draw]:.3f}), section {v_sel} {o_sel} {s_sel}, '
          f'renewed threshold {thr_new:.3f}', flush=True)

    # ------------------------------------------------ numbers (e34 scoring, 128 x 128)
    p_zs, p_ft = zs['p'].astype(np.float32), D['p'].astype(np.float32)
    sec_salt = tiles[y[tiles].reshape(len(tiles), -1).any(1)]
    num = {}
    for name, p, thr, ref in (('before', p_zs, TGS_THR, rec['zero_shot_tgs_thresholds_heldout'][ALPHA_KEY]),
                              ('after', p_ft, thr_new, rec['finetuned']['heldout'][ALPHA_KEY])):
        s_sec = e34.score(p[tiles], y[tiles], thr)
        s_all = e34.score(p[held], y[held], thr)
        assert abs(s_all['missed_salt'] - ref['missed_salt']) < 1e-4, (name, s_all['missed_salt'], ref['missed_salt'])
        assert abs(s_all['salt_precision'] - ref['salt_precision']) < 1e-4
        num[name] = {'threshold': thr, 'section': s_sec, 'heldout': s_all}
        print(f"  {name}: thr {thr:.3f} | section missed {s_sec['missed_salt']:.3f} prec {s_sec['salt_precision']:.2f}"
              f" | held-out missed {s_all['missed_salt']:.3f} prec {s_all['salt_precision']:.2f}", flush=True)

    # ------------------------------------------------ monitor (a)
    if clean:
        r3 = e42.load(os.path.join(cdir, 'clean_monitor_r3_stats.npz'))
        f3s = e42.load(os.path.join(cdir, 'clean_f3_monitor_stats.npz'))
        conds = {'reference (validation)': r3['reference (calibration)'], 'clean TGS test': r3['clean test'],
                 'F3 (all tiles)': f3s['F3 (all tiles)']}
    else:
        conds = e42.load(os.path.join(cdir, 'monitor_extended_stats.npz'))
    mmd = e42.MMD7(e42.matrix(conds['reference (validation)']))
    rng = np.random.default_rng(e42.SEED)
    pv = {}
    for name in ('clean TGS test', 'F3 (all tiles)'):
        X = e42.matrix(conds[name])
        pv[name] = e42.batch_pvalues(mmd, mmd.kernel(X), len(X), N_BATCH, rng)
        print(f'  {name}: alarm rate {np.mean(pv[name] < e42.LEVEL):.3f}', flush=True)

    # rates of record: e42's own batches (1000 clean, 500 F3); the dots above are an illustration
    if clean:
        cl = json.load(open(os.path.join(ROOT, 'results', f'clean_monitor_{args.set}.json')))['clean']
        f3 = json.load(open(os.path.join(ROOT, 'results', f'clean_f3_monitor_{args.set}.json')))['f3']['random_all_588']
    else:
        mon = json.load(open(os.path.join(ROOT, 'results', f'mmd_monitor_final_{args.set}.json')))
        cl, f3 = mon['per_batch']['clean'], mon['f3']['random_all_588']
    rate_txt = {'clean TGS test': f"false alarms: {cl['alarms']} of {cl['n_batches']:,} batches",
                'F3 (all tiles)': f"alarms: {round(f3['alarm_rate'] * f3['n_batches'])} of {f3['n_batches']} batches"}

    # ------------------------------------------------ section data
    vols, sd = grey_map()
    seis = np.asarray(vols[v_sel][s_sel]).T if o_sel == 'inline' else np.asarray(vols[v_sel][:, s_sel]).T
    lab = np.load(f'{SRC}/{VOLUMES[v_sel]}_labels.npy', mmap_mode='r')
    lab = np.asarray(lab[s_sel]).T if o_sel == 'inline' else np.asarray(lab[:, s_sel]).T
    grey = np.clip(TGS_MEAN + TGS_STD * seis / sd, 0, 255)
    truth = lab == SALT_CLASS
    pb, cov = mosaic(p_zs, tiles, lat, dep, grey.shape)
    pa, _ = mosaic(p_ft, tiles, lat, dep, grey.shape)
    assert truth[~cov].sum() == 0, 'salt outside the evaluated tiles'
    shown = tiles[(lat[tiles] + TILE > 0)]
    lat_min = int(min(lat[sec_salt].min(), np.where(truth.any(0))[0].min()))
    x0, x1 = max(0, lat_min - 120), grey.shape[1] - 1
    y0, y1 = max(0, int(dep[sec_salt].min()) - 17), grey.shape[0] - 1
    in_crop = [i for i in shown if lat[i] + TILE > x0 and dep[i] + TILE > y0]

    # ------------------------------------------------ figure
    fig = plt.figure(figsize=(5.42, 3.75))
    gs = fig.add_gridspec(2, 6, height_ratios=[1.0, 1.32], hspace=0.7, wspace=0.75,
                          left=0.1, right=0.975, top=0.935, bottom=0.15)

    # (a) alarm
    ax = fig.add_subplot(gs[0, 0:3])
    jit = np.random.default_rng(0)
    for row, (name, lab_txt) in enumerate((('clean TGS test', 'TGS test (clean)'), ('F3 (all tiles)', 'F3 survey'))):
        p = np.maximum(pv[name], 1e-3)
        ax.scatter(p, row + jit.uniform(-0.22, 0.22, len(p)), s=4, lw=0, color=INK, alpha=0.55)
        ax.text(0.0115, row + 0.33, rate_txt[name], va='center', ha='left', fontsize=6,
                bbox=dict(boxstyle='round,pad=0.15', fc='white', ec='none', alpha=0.85))
    ax.axvline(e42.LEVEL, color=MISS, lw=0.8)
    ax.text(e42.LEVEL * 1.1, 1.66, 'alarm if p < 0.01', color=MISS, ha='left', va='center', fontsize=6)
    ax.set_xscale('log')
    ax.set_xlim(2.5e-3, 1.25)
    ax.set_ylim(-0.45, 1.85)
    ax.set_yticks([0, 1])
    ax.set_yticklabels(['TGS test\n(clean)', 'F3\nsurvey'])
    ax.set_xlabel('monitor p-value per batch of 50 tiles')
    ax.set_title('(a) Alarm: the monitor flags the new survey', loc='left', pad=3)
    ax.grid(axis='x', color=GRID, lw=0.5)
    ax.set_axisbelow(True)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    ax.set_clip_on(False)

    # (b) labels chosen
    ax = fig.add_subplot(gs[0, 3:6])
    role = np.full(len(vol), '', object)
    role[D['ft']], role[D['cal']], role[D['held']] = 'ft', 'cal', 'held'
    style = {'ft': dict(marker='s', s=11, color=INK, lw=0),
             'cal': dict(marker='s', s=11, facecolor='white', edgecolor=INK, lw=0.6),
             'held': dict(marker='o', s=7, color='#b5b4ae', lw=0)}
    rows = (('test2', 'test2'), ('test1', 'test1'))
    for r, (v, name) in enumerate(rows):
        n_inl = vols[v].shape[0]
        ax.plot([0, n_inl - 1], [r, r], color=GRID, lw=2.2, solid_capstyle='butt', zorder=0)
        for rl in ('ft', 'cal', 'held'):
            idx = np.unique(sec[(vol == v) & (ori == 'inline') & (role == rl)])
            if len(idx):
                ax.scatter(idx, np.full(len(idx), r), zorder=2, **style[rl])
        if v == v_sel:
            ax.scatter([s_sel], [r], s=46, facecolor='none', edgecolor='black', lw=0.8, zorder=3)
            ax.annotate(f'inline {s_sel}\n(shown in c-e)', xy=(s_sel, r), xytext=(s_sel + 110, r + 0.5),
                        ha='left', va='center', fontsize=6,
                        arrowprops=dict(arrowstyle='-|>', lw=0.6, color=INK, mutation_scale=5,
                                        shrinkA=0, shrinkB=4))
    ax.set_yticks([0, 1])
    ax.set_yticklabels(['F3 test2', 'F3 test1'])
    ax.set_ylim(-0.5, 2.35)
    ax.set_xlim(-12, 612)
    ax.set_xlabel('inline number')
    n_lab = len(D['lab'])
    ax.set_title(f'(b) Labels: {n_lab} tiles from whole sections', loc='left', pad=3)
    h = [Line2D([], [], ls='none', markersize=3.6, label=lbl, **{k: v for k, v in (
            ('marker', st['marker']), ('markerfacecolor', st.get('facecolor', st.get('color'))),
            ('markeredgecolor', st.get('edgecolor', st.get('color'))), ('markeredgewidth', st['lw']))})
         for lbl, st in (('fine-tuning half', style['ft']), ('calibration half', style['cal']),
                         ('held out', style['held']))]
    ax.legend(handles=h, loc='upper right', ncol=3, frameon=False, handletextpad=0.2, columnspacing=0.9,
              borderaxespad=0.1)
    for s in ('top', 'right', 'left'):
        ax.spines[s].set_visible(False)
    ax.tick_params(axis='y', length=0)

    # (c)-(e) the section
    panels = (('(c) Section and salt label', None, None),
              (f"(d) Before (threshold {TGS_THR:.3f})", pb, TGS_THR),
              (f"(e) After (threshold {thr_new:.3f})", pa, thr_new))
    for k, (title, prob, thr) in enumerate(panels):
        ax = fig.add_subplot(gs[1, 2 * k:2 * k + 2])
        ax.imshow(grey, cmap='gray', vmin=0, vmax=255, interpolation='none', aspect='auto')
        if prob is None:
            ax.contour(truth.astype(float), levels=[0.5], colors=[MISS], linewidths=0.9)
            tile_boxes(ax, in_crop, lat, dep)
            ax.text(0.02, 0.96, 'line: salt label\ndashed: tiles',
                    transform=ax.transAxes, fontsize=5.5, color='white', va='top',
                    bbox=dict(boxstyle='round,pad=0.2', fc='black', ec='none', alpha=0.45))
        else:
            overlay(ax, prob, cov, truth, thr)
            n = num['before' if k == 1 else 'after']
            ax.text(0.03, 0.04, f"missed salt {n['section']['missed_salt']:.2f}\n"
                                f"precision {n['section']['salt_precision']:.2f}",
                    transform=ax.transAxes, fontsize=6, color='white', va='bottom',
                    bbox=dict(boxstyle='round,pad=0.2', fc='black', ec='none', alpha=0.45))
        section_axes(ax, x0, x1, y0, y1, title, k == 0, k == 1)
    fig.legend(handles=[Patch(color=HIT, alpha=0.62, label='salt found'),
                        Patch(color=MISS, alpha=0.62, label='salt missed'),
                        Patch(color=FALSE, alpha=0.62, label='false salt')],
               loc='lower center', ncol=3, frameon=False, bbox_to_anchor=(0.54, -0.01), handlelength=1.2,
               columnspacing=1.0)

    out_dir = os.path.join(ROOT, 'figures', args.set)
    os.makedirs(out_dir, exist_ok=True)
    for ext in ('svg', 'pdf', 'png'):
        path = os.path.join(out_dir, f'Fig_F3_EndToEnd.{ext}')
        fig.savefig(path, dpi=600)
        print('Wrote', path, flush=True)
    summary = {'set': args.set, 'draw': draw, 'section': [v_sel, o_sel, s_sel], 'numbers': num,
               'monitor_alarm_rate': {k: float(np.mean(v < e42.LEVEL)) for k, v in pv.items()}}
    with open(os.path.join(out_dir, 'Fig_F3_EndToEnd_numbers.json'), 'w') as f:
        json.dump(summary, f, indent=1, default=float)


if __name__ == '__main__':
    main()
