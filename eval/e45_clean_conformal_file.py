"""Write results/conformal_v2_mtl_cnaug_long_clean.json in the layout e34 reads
(regimes.ensemble.{rcps,crc}.<alpha>.probability_threshold), copied from the clean-protocol
result (e39: thresholds fitted on the calibration part of the clean split). No recomputation."""
import json
import os

from common import RESULTS_DIR, provenance, result_file, write_json

SET = 'v2_mtl_cnaug_long_clean'
src = json.load(open(os.path.join(RESULTS_DIR, 'clean_protocol_v2_mtl_cnaug_long_clean.json')))['conformal']
ens = {m: {a: {'probability_threshold': v['probability_threshold'], 'test_missed_salt': v['test_missed_salt']}
           for a, v in src[m].items()} for m in ('rcps', 'crc')}
write_json({'set': SET, 'derived_from': 'results/clean_protocol_v2_mtl_cnaug_long_clean.json (e39)',
            'regimes': {'ensemble': ens}, 'provenance': provenance(__file__, 0)}, result_file('conformal', SET))
print({m: {a: round(v['probability_threshold'], 3) for a, v in ens[m].items()} for m in ens})
