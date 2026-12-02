"""Paper tables for the framework items from their results JSON (CPU; no model needed).

Reads, for one model set, whichever of these exist and skips the others:
  shift_gate_<set>.json            (e17: F4 shift gate, F3 edge-head part)
  faithful_attribution_<set>.json  (e18: F6)
  local_ts_<set>.json              (e19: F7)
  f3_zero_shot_<set>.json          (e21: E7 real-survey transfer)
and writes results/framework_tables_<set>.md: one markdown table per item, laid out as
in the paper, plus the few numbers the text quotes. Run again after each result lands.
"""
import argparse
import json
import os
import sys

from common import RESULTS_DIR, result_file

SCORES = [('maha', 'Mahalanobis'), ('gda', 'Class-cond. Gaussian'), ('knn', 'kNN'), ('amplitude', 'Column amplitude'),
          ('edge_mean', 'Edge head'), ('ens_mi', 'Ensemble MI'), ('det_entropy', 'Single-model entropy')]
GATES = [('maha+amplitude', 'Mahalanobis'), ('gda+amplitude', 'Class-cond. Gaussian'), ('knn+amplitude', 'kNN')]
PERT_LABEL = {'legacy_band': 'Legacy band', 'dead_traces': 'Dead traces', 'shadow_zone': 'Shadow zone',
              'footprint': 'Footprint', 'coherent_noise': 'Coherent noise', 'random_noise': 'Random noise'}
SWEEP_ROWS = [(0.025, 5), (0.1, 5), (0.3, 5), (0.1, 10), (0.1, 20), (0.3, 20)]


def load(base, set_name):
    path = os.path.join(RESULTS_DIR, result_file(base, set_name))
    if not os.path.exists(path):
        return None
    with open(path, encoding='utf-8') as f:
        return json.load(f)


def fmt(v, d=2, sign=False):
    if v is None:
        return '–'
    return f'{v:+.{d}f}' if sign else f'{v:.{d}f}'


def ci(v, d=2):
    return f'[{v[0]:+.{d}f}, {v[1]:+.{d}f}]'


def shift_gate(d):
    rows = [(PERT_LABEL.get(r['label'], r['label']), r) for r in d['perturbations']]
    sweep = {(r['amplitude'], r['wavelength_px']): r for r in d['coherent_sweep']}
    rows += [(f'Coherent A = {a}, L = {w} px', sweep[(a, w)]) for a, w in SWEEP_ROWS if (a, w) in sweep]
    out = ['## F4. Shift detection: image-level AUROC, clean test vs perturbed', '',
           '| Perturbation | ' + ' | '.join(n for _, n in SCORES) + ' |', '|---|' + '---|' * len(SCORES)]
    for name, r in rows:
        out.append(f'| {name} | ' + ' | '.join(fmt(r['detection_auroc'].get(k)) for k, _ in SCORES) + ' |')
    rc = d['rcps_threshold']
    out += ['', f"## F4. Gates (feature score or column amplitude above the validation 95th percentile) and the "
                f"RCPS guarantee (ensemble, α = {d['rcps_alpha']}, threshold {rc:.3f})", '',
            'Flag: share of images flagged. Missed salt: mean missed-salt fraction over salt images, all vs '
            'those the gate accepts. Target: ≤ α.', '',
            '| Condition | Missed salt, no gate | ' + ' | '.join(f'{n}: flag / missed' for _, n in GATES) + ' |',
            '|---|---|' + '---|' * len(GATES)]
    c = d['clean']
    out.append(f"| Clean test | {fmt(c['missed_salt_all'], 3)} | " + ' | '.join(
        f"{fmt(c['gates'][g]['false_alarm_rate'])} / {fmt(c['gates'][g]['missed_salt_accepted'], 3)}" for g, _ in GATES)
               + ' |')
    for name, r in rows:
        out.append(f"| {name} | {fmt(r['missed_salt_all'], 3)} | " + ' | '.join(
            f"{fmt(r['gates'][g]['flag_rate'])} / {fmt(r['gates'][g]['missed_salt_accepted'], 3)}" for g, _ in GATES)
                   + ' |')
    e = d.get('edge_head_missed_salt')
    if e:
        out += ['', f"Edge head (F3), clean test: among {e['n_empty_predictions']} images with no predicted salt "
                    f"({e['n_missed_salt']} contain salt), AUROC for missed salt: edge-head maximum "
                    f"{fmt(e['auroc_edge_max'])}, mask entropy {fmt(e['auroc_mask_entropy'])}."]
    return out


def attribution(d):
    names = {'occlusion': 'Occlusion', 'rise': 'RISE', 'gradcam': 'Grad-CAM', 'hirescam': 'HiResCAM'}
    san = d['sanity_spearman_vs_trained']
    out = [f"## F6. Attribution on {d['n_images']} test images (model {d['model']})", '',
           'Enrichment: share of positive attribution in the region / share of pixels (1 = uniform), median. '
           'Gap: LeRF − MoRF deletion AUC, mean (median); > 0 means deleting the most-attributed pixels hurts '
           'the prediction most. Sanity: Spearman ρ between maps of the trained and the randomised model '
           '(low = the map depends on the weights).', '',
           '| Method | Band enrichment | Salt enrichment | Gap, blurred baseline | Gap, median baseline '
           '| Sanity ρ, decoder + heads randomised | Sanity ρ, all randomised |', '|---|---|---|---|---|---|---|']
    for m, s in d['methods'].items():
        out.append(f"| {names.get(m, m)} | {fmt(s['band_ratio']['median'])} | {fmt(s['salt_ratio']['median'])} | "
                   f"{fmt(s['gap']['mean'], 3, True)} ({fmt(s['gap']['median'], 3, True)}) | "
                   f"{fmt(s['gap_median']['mean'], 3, True)} ({fmt(s['gap_median']['median'], 3, True)}) | "
                   f"{fmt(san.get('decoder_heads', {}).get(m, {}).get('mean'))} | "
                   f"{fmt(san.get('all', {}).get(m, {}).get('mean'))} |")
    return out


def local_ts(d):
    label = {'uncalibrated': 'Uncalibrated', 'global_ts': 'Global TS', 'lts_logit': 'Local TS (logit input)',
             'lts_image': 'Local TS (logit + image)'}
    out = ['## F7. Local temperature scaling vs global temperature scaling (test split)', '',
           'Δ: minus global TS, paired image bootstrap 95% CI.', '',
           '| Regime | Calibrator | ECE % | NLL | Band ECE % | Band NLL | Δ ECE [CI] | Δ band ECE [CI] |',
           '|---|---|---|---|---|---|---|---|']
    notes = []
    for regime, b in d['regimes'].items():
        for k, m in b['test'].items():
            pb = b['paired_bootstrap_vs_global_ts'].get(k)
            delta = (f"{fmt(pb['delta_ece_pct'], 2, True)} {ci(pb['delta_ece_ci95'])} | "
                     f"{fmt(pb['delta_band_ece_pct'], 2, True)} {ci(pb['delta_band_ece_ci95'])}") if pb else '– | –'
            out.append(f"| {regime} | {label.get(k, k)} | {fmt(m['ece_pct'])} | {fmt(m['nll'], 4)} | "
                       f"{fmt(m['band_ece_pct'])} | {fmt(m['band_nll'], 3)} | {delta} |")
        notes.append(f"- {regime}: global T {fmt(b['global_temperature'], 3)}; " + '; '.join(
            f"{label[k]}: epochs {v['epochs']} (fold best {v['fold_best_epochs']}), mean T {fmt(v['test_T_mean'], 3)}, "
            f"in band {fmt(v['test_T_band_mean'], 3)}, outside {fmt(v['test_T_outside_band_mean'], 3)}"
            for k, v in b['lts'].items()))
    out += [''] + notes
    return out


def f3(d):
    out = [f"## E7. Transfer to F3 ({d['n_f3_tiles']} tiles, {d['n_f3_salt_tiles']} with salt): segmentation and "
           'calibration', '',
           '| Regime | Data | mAP | IoU (salt tiles) | Predicted / true salt share | ECE % | ECE % after TS | NLL |',
           '|---|---|---|---|---|---|---|---|']
    for regime, b in d['segmentation_calibration'].items():
        for data, m in (('TGS test', b['tgs_test']), ('F3', b['f3'])):
            out.append(f"| {regime} | {data} | {fmt(m['kaggle_map'], 3)} | {fmt(m['iou_salt_tiles'], 3)} | "
                       f"{fmt(m['predicted_salt_share'], 3)} / {fmt(m['true_salt_share'], 3)} | {fmt(m['ece_pct'])} | "
                       f"{fmt(m.get('ece_pct_ts'))} | {fmt(m['nll'], 3)} |")
    out += ['', '## E7. Shift detection on F3 (AUROC, TGS test vs F3) and gate flag rates', '',
            '| Score | AUROC |', '|---|---|']
    out += [f"| {n} | {fmt(d['shift_detection_auroc'].get(k))} |" for k, n in SCORES if k in d['shift_detection_auroc']]
    out += ['', '| Gate | Flag rate F3 | Flag rate TGS test |', '|---|---|---|']
    out += [f"| {n} | {fmt(d['gate_flag_rate']['f3'][g])} | {fmt(d['gate_flag_rate']['tgs_test'][g])} |"
            for g, n in GATES]
    out += ['', '## E7. Missed-salt control on F3 salt tiles', '',
            '| α | Method | TGS-calibrated threshold | Missed salt, F3 (eval volumes) | F3-recalibrated threshold '
            '| Missed salt, F3 eval volumes |', '|---|---|---|---|---|---|']
    for a, row in d['conformal']['tgs_calibrated'].items():
        rec = d['conformal']['f3_recalibrated'].get(a, {})
        for m in ('crc', 'rcps'):
            t, r = row.get(m), rec.get(m)
            out.append(f"| {a} | {m.upper()} | {fmt(t['threshold'], 3) if t else '–'} | "
                       f"{fmt(t['missed_salt_f3_eval_volumes'], 3) if t else '–'} | "
                       f"{fmt(r['threshold'], 3) if r else '–'} | {fmt(r['missed_salt_f3_eval_volumes'], 3) if r else '–'} |")
    n_cal = next((r['n_calibration_tiles'] for v in d['conformal']['f3_recalibrated'].values() for r in v.values()), None)
    n_ev = next((r['n_eval_tiles'] for v in d['conformal']['f3_recalibrated'].values() for r in v.values()), None)
    out += ['', f'Recalibration on {n_cal} salt tiles of the F3 training volume, evaluated on {n_ev} salt tiles of '
                'test1 + test2.', '', '| Referral score | AURC | mAP at 50% coverage | mAP at 90% coverage |',
            '|---|---|---|---|']
    out += [f"| {k} | {fmt(v['aurc'], 3)} | {fmt(v['map_at_50'], 3)} | {fmt(v['map_at_90'], 3)} |"
            for k, v in d['referral'].items()]
    p = d['pixel_error_auroc_ens_entropy']
    out += ['', f"Pixel error detection by ensemble entropy, AUROC: F3 {fmt(p['f3'])}, TGS test {fmt(p['tgs_test'])}."]
    return out


def main():
    sys.stdout.reconfigure(encoding='utf-8')
    ap = argparse.ArgumentParser()
    ap.add_argument('--set', default='v2_mtl_long')
    args = ap.parse_args()
    lines = [f'# Framework tables ({args.set}) generated from results/*.json by eval/e24_framework_tables.py', '']
    for base, fn in (('shift_gate', shift_gate), ('faithful_attribution', attribution), ('local_ts', local_ts),
                     ('f3_zero_shot', f3)):
        d = load(base, args.set)
        if d is None:
            lines += [f'_{result_file(base, args.set)}: not yet available._', '']
            continue
        lines += fn(d) + ['']
    path = os.path.join(RESULTS_DIR, f'framework_tables_{args.set}.md')
    with open(path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines) + '\n')
    print('\n'.join(lines))
    print('Wrote', path)


if __name__ == '__main__':
    main()
