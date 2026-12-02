"""CPU throughput of the deployed model.

Same protocol as e03 (forward pass + salt probability + copy, fp32, no autocast), but on the CPU and
at two batch sizes (1 and 16 patches of 128 x 128): one model, the three-model ensemble run in
sequence, and MC dropout with T = 5 (sequential and batched). The thread count is the PyTorch
default for this machine and is recorded. CUDA is never used.
"""
import argparse
import os
import platform
import time

os.environ.setdefault('CUDA_VISIBLE_DEVICES', '')
import numpy as np
import torch

import common
from common import enable_mc_dropout, model_set, provenance, result_file, seed_everything, write_json


def timed(fn, warmup, iters):
    for _ in range(warmup):
        fn()
    ts = []
    for _ in range(iters):
        t0 = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t0)
    ts = np.array(ts)
    return {'ms_mean': 1e3 * ts.mean(), 'ms_std': 1e3 * ts.std(ddof=1)}


def load_cpu(name):
    # common.load_model ends with .cuda(); load through it with .cuda patched to a no-op on the module
    orig = torch.nn.Module.cuda
    torch.nn.Module.cuda = lambda self, *a, **k: self
    try:
        return common.load_model(name).cpu().eval()
    finally:
        torch.nn.Module.cuda = orig


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--set', default='v2_mtl_cnaug_long')
    ap.add_argument('--warmup', type=int, default=5)
    ap.add_argument('--iters', type=int, default=30)
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args()
    seed_everything(args.seed)
    models = [load_cpu(n) for n in model_set(args.set)]
    base = models[0]

    def infer(model, inp):
        return model(inp)[0][:, 1].float().cpu()

    res = {}
    for bs in (1, 16):
        x = torch.randn(bs, 3, 128, 128)
        r = {}
        base.eval()
        r['one_model'] = timed(lambda: infer(base, x), args.warmup, args.iters)
        r['ensemble_3_sequential'] = timed(lambda: [infer(m.eval(), x) for m in models], args.warmup, args.iters)
        enable_mc_dropout(base)
        r['mc_T5_sequential'] = timed(lambda: [infer(base, x) for _ in range(5)], args.warmup, args.iters)
        x5 = x.repeat_interleave(5, 0)
        r['mc_T5_batched'] = timed(lambda: infer(base, x5), args.warmup, args.iters)
        base.eval()
        for v in r.values():
            v['patches_per_s'] = bs / (v['ms_mean'] / 1e3)
        res[f'batch_{bs}'] = r
        print('batch', bs, {k: round(v['patches_per_s'], 1) for k, v in r.items()})

    out = {'set': args.set, 'device': 'cpu', 'cpu': platform.processor(), 'threads': torch.get_num_threads(),
           'timing': res,
           'provenance': provenance(__file__, args.seed, {'warmup': args.warmup, 'iters': args.iters})}
    write_json(out, result_file('cpu_throughput', args.set))


if __name__ == '__main__':
    main()
