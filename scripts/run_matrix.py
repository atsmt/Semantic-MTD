"""Run the NYUv2 experiment matrix (PLAN.md §5) with run_eval.py.

    python scripts/run_matrix.py                         # headline protocol n500, all methods
    python scripts/run_matrix.py --sweep                 # + NP sweep for every method
    python scripts/run_matrix.py --methods nyu_felzenszwalb nyu_m2f_ade --limit 50

Runs are skipped if their summary.json already exists (use --force to redo).
Mask2Former predictions and relative depth are cached, so later runs are fast.
"""

import argparse
import os
import subprocess
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
METHODS = ['nyu_global', 'nyu_felzenszwalb', 'nyu_slic', 'nyu_oracle', 'nyu_m2f_ade',
           'nyu_hybrid_intersect', 'nyu_hybrid_adaptive']
SWEEP = ['np0.01', 'np0.05', 'np0.1', 'np0.5', 'np1.0']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--methods', nargs='+', default=METHODS)
    ap.add_argument('--protocols', nargs='+', default=['n500', 'mtd'])
    ap.add_argument('--sweep', action='store_true')
    ap.add_argument('--limit', type=int, default=None)
    ap.add_argument('--split', default=None)
    ap.add_argument('--stride', type=int, default=None, help='take every Nth frame (spreads --limit over the set)')
    ap.add_argument('--dadp', action='store_true', help='also run every config with DADP on')
    ap.add_argument('--force', action='store_true')
    args = ap.parse_args()

    protocols = args.protocols + (SWEEP if args.sweep else [])
    for meth in args.methods:
        for proto in protocols:
            for dadp in ([False, True] if args.dadp else [False]):
                tag = f'{meth}{"_dadp" if dadp else ""}_{proto}'
                if args.stride:
                    tag += f'_s{args.stride}'
                if args.limit:
                    tag += f'_lim{args.limit}'
                if args.split:
                    tag += f'_{args.split}'
                if not args.force and os.path.isfile(os.path.join(ROOT, 'output', 'eval', tag, 'summary.json')):
                    print('skip', tag); continue
                cmd = [sys.executable, 'run_eval.py', '--config', f'configs/{meth}.json',
                       '--protocol', proto, '--tag', tag]
                if args.limit:
                    cmd += ['--limit', str(args.limit)]
                if args.split:
                    cmd += ['--split', args.split]
                if args.stride:
                    cmd += ['--set', f'dataset.stride={args.stride}']
                if dadp:
                    cmd += ['--set', 'algorithm.use_dadp=true']
                print('>>', ' '.join(cmd), flush=True)
                subprocess.run(cmd, cwd=os.path.join(ROOT, 'src'), check=True)


if __name__ == '__main__':
    main()
