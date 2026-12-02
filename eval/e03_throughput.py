"""Measured throughput and peak GPU memory for deterministic, MC-dropout and ensemble inference.

Timing protocol: batch of one 128x128 patch (or one tile for the memory sweep),
warm-up iterations discarded, torch.cuda.synchronize() around every timed
iteration, time covers forward pass + softmax probability + copy to host.
MC dropout is measured two ways: T sequential passes, and one batched pass
with the input repeated T times (Dropout2d draws independent masks per sample).
"""
import argparse
import time

import numpy as np
import torch

from common import enable_mc_dropout, load_model, model_set, provenance, result_file, seed_everything, write_json


def timed(fn, warmup, iters):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(iters):
        t0 = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        ts.append(time.perf_counter() - t0)
    ts = np.array(ts)
    return {'ms_mean': 1e3 * ts.mean(), 'ms_std': 1e3 * ts.std(ddof=1), 'fps': 1.0 / ts.mean()}


def peak_mem(fn):
    fn()  # warm-up so one-off allocator/cuDNN workspace growth is not counted
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    fn()
    torch.cuda.synchronize()
    return torch.cuda.max_memory_allocated() / 2 ** 20


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--warmup', type=int, default=30)
    ap.add_argument('--iters', type=int, default=200)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--set', default='legacy', help="model set; the first member is timed alone and under MC dropout")
    args = ap.parse_args()
    seed_everything(args.seed)
    torch.backends.cudnn.benchmark = True

    models = [load_model(name) for name in model_set(args.set)]
    base = models[0]
    n_params = sum(p.numel() for p in base.parameters())
    x = torch.randn(1, 3, 128, 128, device='cuda')

    def infer(model, inp, amp):
        with torch.autocast('cuda', dtype=torch.float16, enabled=amp):
            masks = model(inp)[0]
        return masks[:, 1].float().cpu()

    results = {'n_params_per_model': n_params, 'timing': {}, 'memory_mib': {}}
    for amp in (False, True):
        key = 'amp_fp16' if amp else 'fp32'
        res = {}
        base.eval()
        res['deterministic'] = timed(lambda: infer(base, x, amp), args.warmup, args.iters)
        res['ensemble_3_sequential'] = timed(lambda: [infer(m.eval(), x, amp) for m in models],
                                             args.warmup, args.iters)
        enable_mc_dropout(base)
        for t in (2, 3, 5, 10, 20, 30):
            res[f'mc_T{t}_sequential'] = timed(lambda: [infer(base, x, amp) for _ in range(t)],
                                               args.warmup, max(20, args.iters // t))
            xt = x.expand(t, -1, -1, -1).contiguous()
            res[f'mc_T{t}_batched'] = timed(lambda: infer(base, xt, amp), args.warmup, args.iters)
        base.eval()
        results['timing'][key] = res
        print(key, {k: round(v['fps'], 1) for k, v in res.items()})

    # Peak memory: models resident + activations, for growing tile sizes (fp32).
    # cuDNN autotuning is off here so benchmark workspaces do not inflate the peak.
    torch.backends.cudnn.benchmark = False
    for tile in (128, 512, 1024):
        xi = torch.randn(1, 3, tile, tile, device='cuda')
        entry = {}
        try:
            entry['deterministic_1_model'] = peak_mem(lambda: infer(base.eval(), xi, False))
            entry['ensemble_3_models_sequential'] = peak_mem(lambda: [infer(m.eval(), xi, False) for m in models])
            enable_mc_dropout(base)
            entry['mc_T5_batched'] = peak_mem(lambda: infer(base, xi.expand(5, -1, -1, -1).contiguous(), False))
            entry['mc_T5_sequential'] = peak_mem(lambda: [infer(base, xi, False) for _ in range(5)])
            base.eval()
        except torch.cuda.OutOfMemoryError as err:
            entry['oom'] = str(err).splitlines()[0]
            torch.cuda.empty_cache()
        results['memory_mib'][f'tile_{tile}'] = entry
        print('tile', tile, {k: (round(v) if isinstance(v, float) else v) for k, v in entry.items()})

    results['weights_mib_per_model'] = n_params * 4 / 2 ** 20
    results['provenance'] = provenance(__file__, args.seed, {'warmup': args.warmup, 'iters': args.iters,
                                                              'batch': 1, 'cudnn_benchmark': True})
    results['set'] = args.set
    write_json(results, result_file('throughput', args.set))


if __name__ == '__main__':
    main()
