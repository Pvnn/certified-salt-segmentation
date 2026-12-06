"""Tables and headline numbers for the F3 and TGS-adaptation results (CPU; result JSON only).

Reads whichever of these exist for --set (missing files are reported and skipped):
  e21  f3_zero_shot_<set>.json                 zero-shot transfer (Table f3)
  e34  <e34>_<set>.json                        adaptation and re-certification, protocol P (test-volume
                                               labels, K = 80, 100) and T (training-volume labels)
  e41  <e41>_<set>.json                        section as calibration unit (protocol P, K = 100) and the
                                               contiguous hold-out at each buffer (gap) in inlines
  e38  <e38>_<set>.json                        image-blind depth prior after the same RCPS calibration,
                                               paired with e34 by draw (same order of draws)
  e36  f3_random_split_control_<set>.json      random tile split in place of the split by section
  e47  <e47>_<set>.json                        adaptation under synthetic shifts on TGS (Table tgsadapt)
  e58  clean_f3_monitor_<set>.json             survey monitor on F3 (clean protocol)
Each draw-level quantity is summarised over draws as 'min--max' (the table convention of the paper)
and as median, with the number of draws above alpha where that applies. Resplit columns are the
share of the 200 resplits with missed salt above alpha. Nothing is fitted or resampled here.
Output: results/f3_tables_<set>.md (LaTeX rows inside, ready to paste) and the same text on stdout.
"""
import argparse
import json
import os

import numpy as np

from common import RESULTS_DIR

ALPHA = 0.1


def load(name):
    p = os.path.join(RESULTS_DIR, name)
    if not os.path.exists(p):
        return None
    return json.load(open(p))


def get(d, path):
    for k in path.split('/'):
        if d is None:
            return None
        d = d.get(k) if isinstance(d, dict) else None
    return d


def vals(rows, path):
    v = [get(r, path) for r in rows]
    return np.array([x for x in v if x is not None], float)


def rng(v, nd=3, pct=False):
    if len(v) == 0:
        return '--'
    f = (lambda x: f'{100 * x:.{max(nd - 2, 0)}f}\\%') if pct else (lambda x: f'{x:.{nd}f}')
    lo, hi = v.min(), v.max()
    return f(lo) if f(lo) == f(hi) else f'{f(lo)}--{f(hi)}'


def med(v, nd=3):
    return '--' if len(v) == 0 else f'{np.median(v):.{nd}f}'


def above(v, a=ALPHA):
    return f'{int((v > a).sum())} of {len(v)}' if len(v) else '--'


class Out:
    def __init__(self):
        self.lines = []

    def __call__(self, *a):
        s = ' '.join(str(x) for x in a)
        print(s)
        self.lines.append(s)


def table_row(out, label, rows, base, rs=None, thr_path=None, tgs_after='tgs_map_after', nd_thr=3):
    """One row of the adaptation table: Threshold, Missed salt, Resplits > alpha, Precision, Area, mAP, TGS mAP after."""
    thr = vals(rows, thr_path or f'{base}/threshold')
    miss = vals(rows, f'{base}/missed_salt')
    cells = [rng(thr, nd_thr), rng(miss), rng(vals(rows, rs), 1, pct=True) if rs else '--',
             rng(vals(rows, f'{base}/salt_precision'), 2), rng(vals(rows, f'{base}/predicted_area_over_gt_area'), 1),
             rng(vals(rows, f'{base}/kaggle_map')), rng(vals(rows, tgs_after)) if tgs_after else '--']
    out(f'{label} & ' + ' & '.join(cells) + ' \\\\')
    out(f'%   median missed {med(miss)}, draws above alpha {above(miss)}, median precision '
        f'{med(vals(rows, base + "/salt_precision"), 2)}, n = {len(rows)}')


def e21(out, s):
    d = load(f'f3_zero_shot_{s}.json')
    if d is None:
        return out('e21: missing')
    sc = d['segmentation_calibration']['ensemble'] if 'ensemble' in d['segmentation_calibration'] else None
    out('## e21 zero-shot transfer (Table f3)')
    if sc:
        f, t = sc['f3'], sc['tgs_test']
        out(f"mAP {t['kaggle_map']:.3f} / {f['kaggle_map']:.3f}; IoU salt tiles {t.get('iou_salt_tiles', 0):.3f} / "
            f"{f.get('iou_salt_tiles', 0):.3f}; predicted / true share {t['predicted_salt_share']:.3f} / "
            f"{t['true_salt_share']:.3f} and {f['predicted_salt_share']:.3f} / {f['true_salt_share']:.3f}; ECE "
            f"{t['ece_pct']:.2f} ({t.get('ece_pct_ts', float('nan')):.2f}) / {f['ece_pct']:.2f} "
            f"({f.get('ece_pct_ts', float('nan')):.2f}); temperature fitted: {d.get('temperature_fitted')}")
    g = d['gate_flag_rate']
    out(f"gate flag rate F3 {rng(np.array(list(g['f3'].values())), 2)}, TGS {rng(np.array(list(g['tgs_test'].values())), 2)}; "
        f"shift-detection AUROC {rng(np.array(list(d['shift_detection_auroc'].values())), 2)}")
    r = d['referral']
    out(f"referral AURC entropy {r['ens_entropy']['aurc']:.3f} (random {r['random']['aurc']:.3f}), MI {r['ens_mi']['aurc']:.3f}; "
        f"mAP at 50% coverage {r['ens_entropy']['map_at_50']:.2f} / {r['ens_mi']['map_at_50']:.2f}")
    c = d['conformal']['tgs_calibrated']['0.1']['rcps']
    out(f"TGS RCPS threshold {c['threshold']:.3f}: missed salt F3 all {c['missed_salt_f3_all']:.3f}, test volumes "
        f"{c['missed_salt_f3_eval_volumes']:.3f}; pixel-error AUROC {d['pixel_error_auroc_ens_entropy']}")


def e34(out, s, name, e38name):
    d = load(f'{name}_{s}.json')
    if d is None:
        return out(f'e34 ({name}): missing')
    out(f'## e34 adaptation table ({name}); rows as in Table adapt')
    zs = d['zero_shot_eval']['rcps_0.1']
    P = d['protocol_P']
    rs = 'resplits/finetuned/eval_volumes/0.1'
    for K in sorted(P, key=int):
        rows = P[K]
        out(f'% protocol P, K = {K}: calibration salt tiles {rng(vals(rows, "n_calibration_salt"), 0)}, held-out salt '
            f'{rng(vals(rows, "n_heldout_salt"), 0)}, trivial RCPS threshold (0) in '
            f'{int((vals(rows, "finetuned/thresholds/rcps_0.1") == 0).sum())} of {len(rows)} draws')
    rows = P.get('100', [])
    out(f'TGS ensemble, TGS threshold (all test-volume tiles) & {zs["threshold"]:.3f} & {zs["missed_salt"]:.3f} & -- & '
        f'{zs["salt_precision"]:.2f} & {zs["predicted_area_over_gt_area"]:.2f} & {zs["kaggle_map"]:.3f} & -- \\\\')
    table_row(out, 'TGS ensemble, TGS threshold (held-out, K = 100)', rows, 'zero_shot_tgs_thresholds_heldout/rcps_0.1', tgs_after=None)
    table_row(out, '$K = 100$, no fine-tuning, RCPS', rows, 'recalibration_only/heldout/rcps_0.1', rs='resplits/zero_shot/eval_volumes/0.1/rcps/share_splits_above_alpha', tgs_after=None)
    table_row(out, '$K = 100$, fine-tuned, threshold 0.5', rows, 'finetuned/heldout/default_0.5')
    for K in sorted(P, key=int):
        table_row(out, f'$K = {K}$, fine-tuned, RCPS', P[K], 'finetuned/heldout/rcps_0.1', rs=f'{rs}/rcps/share_splits_above_alpha')
    table_row(out, '$K = 100$, fine-tuned, CRC', rows, 'finetuned/heldout/crc_0.1', rs=f'{rs}/crc/share_splits_above_alpha')
    for K in sorted(P, key=int):
        out(f'% K = {K} resplit mean missed: RCPS {rng(vals(P[K], rs + "/rcps/mean_missed"))}, CRC '
            f'{rng(vals(P[K], rs + "/crc/mean_missed"))}; RCPS resplit precision {rng(vals(P[K], rs + "/rcps/cost_mean/salt_precision"), 2)}')
    for K in sorted(P, key=int):
        out(f'% K = {K} monitor after adaptation (calibration-half reference): F3 false alarms n=25 '
            f'{rng(vals(P[K], "monitor_after_adaptation/false_alarm_heldout_f3/25"), 3)}, TGS detection n=50 '
            f'{rng(vals(P[K], "monitor_after_adaptation/power_tgs_test/50"), 2)}')
    T = d.get('protocol_T') or {}
    for K in sorted(T, key=int):
        out(f'% protocol T (training-volume labels), K = {K}:')
        for m in ('rcps', 'crc'):
            table_row(out, f'Training volume, $K = {K}$, fine-tuned, {m.upper()}', T[K],
                      f'finetuned_train_volume_thresholds_on_eval/{m}_0.1',
                      rs=f'resplits/finetuned/train_volume/0.1/{m}/share_splits_above_alpha')
    dp = load(f'{e38name}_{s}.json')
    if dp is None:
        return out(f'e38 ({e38name}): missing')
    out(f'## e38 depth prior ({e38name}), paired with e34 by draw')
    for K in sorted(dp['P'], key=int):
        pr = dp['P'][K]
        ens = P.get(K, [])
        m = vals(pr, 'rcps/missed_salt')
        out(f'% P, K = {K}: prior RCPS missed {rng(m)} (above alpha {above(m)}), precision {rng(vals(pr, "rcps/salt_precision"), 2)}, '
            f'area {rng(vals(pr, "rcps/predicted_area_over_gt_area"), 1)}, trivial threshold in '
            f'{int((vals(pr, "rcps/threshold") == 0).sum())} of {len(pr)}')
        if len(ens) == len(pr):
            diff = vals(ens, 'finetuned/heldout/rcps_0.1/salt_precision') - vals(pr, 'rcps/salt_precision')
            out(f'%   ensemble minus prior precision per draw: {rng(diff, 2)} (median {med(diff, 2)})')
    for K in sorted(dp.get('T', {}), key=int):
        pr = dp['T'][K]
        out(f'% T, K = {K}: prior RCPS missed {rng(vals(pr, "rcps/missed_salt"))}, precision {rng(vals(pr, "rcps/salt_precision"), 2)}')


def e41(out, s, name):
    d = load(f'{name}_{s}.json')
    if d is None:
        return out(f'e41 ({name}): missing')
    out(f'## e41 section as calibration unit and contiguous hold-out ({name})')
    rows = d['protocol_P_section_level']
    out(f'% calibration salt sections {rng(vals(rows, "n_calibration_salt_sections"), 0)}; section RCPS trivial (lambda 1) in '
        f'{int((vals(rows, "lambda/section_rcps_0.1") >= 1).sum())} of {len(rows)} draws')
    # unit = 'tile': tile-mean missed salt and resplit share (the convention of the current Table adapt);
    # unit = 'section': section-mean missed salt, the quantity the section-level bound controls
    for key, lab, unit in (('section_rcps_0.1', 'RCPS per section', 'tile'), ('section_crc_0.1', 'CRC per section', 'tile'),
                           ('section_rcps_0.1', 'RCPS per section [section mean]', 'section'),
                           ('section_crc_0.1', 'CRC per section [section mean]', 'section')):
        b = f'finetuned_heldout/{key}'
        cells = [rng(vals(rows, b + '/threshold')), rng(vals(rows, f'{b}/missed_salt_{unit}_mean')),
                 rng(vals(rows, f'resplits_finetuned/{key}/share_splits_{unit}_mean_above_alpha'), 1, pct=True),
                 rng(vals(rows, b + '/salt_precision'), 2), rng(vals(rows, b + '/predicted_area_over_gt_area'), 1),
                 rng(vals(rows, b + '/kaggle_map')), '--']
        out(f'$K = 100$, fine-tuned, {lab} & ' + ' & '.join(cells) + ' \\\\')
    for key in ('section_crc_0.1', 'tile_rcps_0.1', 'tile_crc_0.1'):
        r = f'resplits_finetuned/{key}'
        out(f'% resplits {key}: mean section-mean missed {rng(vals(rows, r + "/mean_missed_salt_section_mean"))}, share of '
            f'resplits with section mean above alpha {rng(vals(rows, r + "/share_splits_section_mean_above_alpha"), 1, pct=True)}, '
            f'mean share of sections above alpha {rng(vals(rows, r + "/mean_share_sections_above_alpha"), 1, pct=True)}')
    out('## distance curve: contiguous block scored alone, labels from inlines <= cut - gap')
    out('% gap (inlines) | K | block salt tiles | zero-shot 0.5 missed | fine-tuned 0.5 missed | tile RCPS missed '
        '(draws above alpha; trivial) | tile RCPS precision | section CRC missed | tile CRC missed')
    for g in sorted(d['contiguous_holdout'], key=int):
        c = d['contiguous_holdout'][g]
        dr = c['draws']
        b = 'finetuned_block'
        m = vals(dr, f'{b}/tile_rcps_0.1/missed_salt_tile_mean')
        out(f'% {g} | {c["K"]} | {c["n_block_salt_tiles"]} | '
            f'{get(c, "zero_shot_block/default_0.5/missed_salt_tile_mean") or float("nan"):.3f} | '
            f'{rng(vals(dr, b + "/default_0.5/missed_salt_tile_mean"))} | {rng(m)} ({above(m)}; '
            f'{int((vals(dr, b + "/tile_rcps_0.1/threshold") == 0).sum())}) | '
            f'{rng(vals(dr, b + "/tile_rcps_0.1/salt_precision"), 2)} | '
            f'{rng(vals(dr, b + "/section_crc_0.1/missed_salt_section_mean"))} | '
            f'{rng(vals(dr, b + "/tile_crc_0.1/missed_salt_tile_mean"))}')


def e36(out, s):
    d = load(f'f3_random_split_control_{s}.json')
    if d is None:
        return out('e36: missing')
    out('## e36 random tile split (training-volume labels)')
    for K, rows in d['protocol_T_random'].items():
        out(f'% K = {K}: calibration salt tiles sharing samples with fine-tuning tiles '
            f'{rng(vals(rows, "calibration_salt_tiles_sharing_samples_with_finetune"), 0)}; RCPS missed on test volumes '
            f'{rng(vals(rows, "thresholds_on_eval/rcps_0.1/missed_salt"))}, threshold {rng(vals(rows, "thresholds_on_eval/rcps_0.1/threshold"))}')


def e47(out, s, name):
    d = load(f'{name}_{s}.json')
    if d is None:
        return out(f'e47 ({name}): missing')
    out(f'## e47 adaptation under synthetic shift on TGS ({name}); TGS RCPS threshold {d["tgs_thresholds"]["rcps_0.1"]:.3f}')
    for sh, v in d['shifts'].items():
        z = v['zero_shot_all_tiles']['rcps_0.1']
        out(f'\\multicolumn{{7}}{{l}}{{\\emph{{{sh}}}}} \\\\')
        out(f'No labels, TGS threshold & {z["threshold"]:.3f} & {z["missed_salt"]:.3f} & -- & {z["salt_precision"]:.2f} & '
            f'{z["predicted_area_over_gt_area"]:.2f} & {z["kaggle_map"]:.2f} \\\\')
        for K in sorted(v['K'], key=int):
            rows = v['K'][K]
            rs = 'resplits/{}/0.1/{}/share_splits_above_alpha'
            spec = [('fine-tuned, RCPS', 'finetuned/heldout/rcps_0.1', rs.format('finetuned', 'rcps'))]
            if K == '100':
                spec = [('no fine-tuning, RCPS', 'recalibration_only/heldout/rcps_0.1', rs.format('zero_shot', 'rcps')),
                        ('fine-tuned, threshold 0.5', 'finetuned/heldout/default_0.5', None)] + spec + [
                        ('fine-tuned, CRC', 'finetuned/heldout/crc_0.1', rs.format('finetuned', 'crc')),
                        ('position prior, RCPS', 'position_prior/heldout/rcps_0.1', rs.format('position_prior', 'rcps'))]
            for lab, base, r in spec:
                table_row(out, f'$K = {K}$, {lab}', rows, base, rs=r, tgs_after=None)
            out(f'% K = {K}: calibration salt {rng(vals(rows, "n_calibration_salt"), 0)}; resplit mean missed RCPS '
                f'{rng(vals(rows, "resplits/finetuned/0.1/rcps/mean_missed"))}, CRC {rng(vals(rows, "resplits/finetuned/0.1/crc/mean_missed"))}; '
                f'clean mAP held-out before {rng(vals(rows, "clean_map_before_heldout"), 2)} after {rng(vals(rows, "clean_map_after_heldout"), 2)}; '
                f'shifted mAP at 0.5 before {rng(vals(rows, "shifted_map_before_heldout"), 2)}; monitor FA n=25 '
                f'{rng(vals(rows, "monitor_after_adaptation/false_alarm_heldout_shifted/25"), 3)}, clean alarms n=25 '
                f'{rng(vals(rows, "monitor_after_adaptation/alarm_clean_heldout/25"), 2)}')


def e58(out, s):
    d = load(f'clean_f3_monitor_{s}.json')
    if d is None:
        return out('e58: missing')
    out('## e58 survey monitor on F3 (clean protocol)')
    out(json.dumps(d['f3'])[:2000])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--set', default='v2_mtl_cnaug_long_clean')
    ap.add_argument('--e34', default='f3_blocked_10draws')
    ap.add_argument('--e38', default='f3_depth_baseline_10draws')
    ap.add_argument('--e41', default='f3_section_level_10draws')
    ap.add_argument('--e47', default='tgs_shift_adapt_10draws')
    args = ap.parse_args()
    out = Out()
    out(f'# F3 and TGS-adaptation tables, set {args.set}')
    e21(out, args.set)
    e34(out, args.set, args.e34, args.e38)
    e41(out, args.set, args.e41)
    e36(out, args.set)
    e47(out, args.set, args.e47)
    if args.set.endswith('_clean'):
        e58(out, args.set)
    p = os.path.join(RESULTS_DIR, f'f3_tables_{args.set}.md')
    open(p, 'w', encoding='utf-8').write('\n'.join(out.lines) + '\n')
    print('wrote', p)


if __name__ == '__main__':
    main()
