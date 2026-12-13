"""Summarise run_eval.py outputs: metrics table, paired significance, NP-sweep plots.

    python scripts/summarize_runs.py                       # all runs under output/eval
    python scripts/summarize_runs.py --baseline nyu_felzenszwalb_n500 --runs 'nyu_*_n500'

Writes output/eval/summary.md and, if NP-sweep runs (…_np<P>) exist,
output/eval/np_sweep.png and output/eval/mae_vs_segments.png.
"""

import argparse
import csv
import fnmatch
import json
import os
import re

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
METRICS = ['mae', 'rmse', 'absrel', 'delta1']


def load_runs(base, pattern):
    runs = {}
    for tag in sorted(os.listdir(base)):
        p = os.path.join(base, tag, 'summary.json')
        if os.path.isfile(p) and fnmatch.fnmatch(tag, pattern):
            s = json.load(open(p, encoding='utf-8'))
            with open(os.path.join(base, tag, 'per_image.csv')) as fh:
                s['rows'] = {r['name']: r for r in csv.DictReader(fh)}
            runs[tag] = s
    return runs


def paired(a, b, metric):
    """Wilcoxon signed-rank on per-image metric (common frames)."""
    from scipy.stats import wilcoxon
    common = sorted(set(a['rows']) & set(b['rows']))
    x = np.array([float(a['rows'][n][metric]) for n in common])
    y = np.array([float(b['rows'][n][metric]) for n in common])
    if not common:
        return 0, float('nan'), float('nan')
    d = float(np.mean(x - y))
    if len(common) < 5 or np.allclose(x, y):
        return len(common), d, float('nan')       # too few frames for a test
    return len(common), d, float(wilcoxon(x, y).pvalue)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dir', default=os.path.join(ROOT, 'output', 'eval'))
    ap.add_argument('--runs', default='*', help='glob over run tags')
    ap.add_argument('--baseline', default=None, help='run tag for paired tests')
    args = ap.parse_args()

    runs = load_runs(args.dir, args.runs)
    if not runs:
        raise SystemExit(f'No runs under {args.dir}')
    lines = ['| run | frames | ' + ' | '.join(m.upper() for m in METRICS) + ' | segs/img | seeded segs | t_seg ms |',
             '|---|---|' + '---|' * (len(METRICS) + 3)]
    for tag, s in runs.items():
        m, st = s['metrics'], s['stats']
        lines.append(f"| {tag} | {s['n_frames']} | " + ' | '.join(f'{m[k]:.4f}' for k in METRICS)
                     + f" | {st['n_segments']:.0f} | {st['frac_seeded_segments']:.2f} | {st['t_seg_s']*1000:.0f} |")
    if args.baseline and args.baseline in runs:
        b = runs[args.baseline]
        lines += ['', f'Paired Wilcoxon vs `{args.baseline}` (Δ = run − baseline, per-image mean):', '',
                  '| run | n | ΔMAE | p | ΔRMSE | p | ΔAbsRel | p |', '|---|---|---|---|---|---|---|---|']
        for tag, s in runs.items():
            if tag == args.baseline:
                continue
            cells = []
            for k in ['mae', 'rmse', 'absrel']:
                n, d, p = paired(s, b, k)
                cells += [f'{d:+.4f}', f'{p:.3g}']
            lines.append(f'| {tag} | {n} | ' + ' | '.join(cells) + ' |')
    md = '\n'.join(lines)
    open(os.path.join(args.dir, 'summary.md'), 'w', encoding='utf-8').write(md + '\n')
    print(md)

    # NP sweep: tags like <method>_np<P>
    sweep = {}
    for tag, s in runs.items():
        mt = re.match(r'(.+)_np([0-9.]+)$', tag)
        if mt:
            sweep.setdefault(mt.group(1), []).append((float(mt.group(2)), s))
    if sweep:
        fig, ax = plt.subplots(1, 2, figsize=(10, 4))
        for meth, pts in sorted(sweep.items()):
            pts.sort(key=lambda t: t[0])
            ax[0].plot([p for p, _ in pts], [s['metrics']['mae'] for _, s in pts], 'o-', label=meth)
            ax[1].plot([s['stats']['n_segments'] for _, s in pts], [s['metrics']['mae'] for _, s in pts], 'o-', label=meth)
        ax[0].set_xscale('log'); ax[0].set_xlabel('seed density NP (%)'); ax[0].set_ylabel('MAE (m)')
        ax[1].set_xscale('log'); ax[1].set_xlabel('segments per image'); ax[1].set_ylabel('MAE (m)')
        ax[0].legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(os.path.join(args.dir, 'np_sweep.png'), dpi=120)
        print('wrote', os.path.join(args.dir, 'np_sweep.png'))


if __name__ == '__main__':
    main()
