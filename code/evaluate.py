"""Run the frozen paper configuration on selected datasets and support seeds."""
import argparse
import json
from pathlib import Path
import runner
from common import JD
from knowledge import CLASS_PROMPTS


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--datasets', nargs='+', choices=sorted(CLASS_PROMPTS), default=['neem'])
    ap.add_argument('--shots', type=int, nargs='+', default=[1, 3, 5, 10])
    ap.add_argument('--seeds', type=int, nargs='+', default=list(range(620, 625)))
    ap.add_argument('--mode', choices=['test', 'inductive', 'val'], default='test')
    ap.add_argument('--config', type=Path, default=Path(JD)/'results/tune_pick.json')
    ap.add_argument('--output', default='evaluation', help='Output basename in results/')
    ap.add_argument('--jobs', type=int, default=1)
    a = ap.parse_args()
    if any(k < 0 for k in a.shots):
        ap.error('Shots must be non-negative.')
    if a.mode == 'val' and a.datasets != ['neem']:
        ap.error('The validation protocol is defined only for Neem.')
    if Path(a.output).name != a.output or not a.output:
        ap.error('--output must be a filename stem, not a path.')
    with a.config.open(encoding='utf8') as f:
        pick = json.load(f)
    cfg = {key: pick[key] for key in ('frac','rounds','C','keep','kappa','wsup')}
    cfg['rounds'] = int(cfg['rounds'])
    jobs = [dict(ds=ds, tag=pick['tag'], k=k, seed=seed, cfg=cfg, mode=a.mode, name='frozen')
            for ds in a.datasets for k in a.shots for seed in a.seeds]
    df = runner.grid(jobs, a.output, n_jobs=a.jobs)
    final = df[df.stage == 'final']
    print(final.groupby(['ds', 'k'])[['acc','mp','mr','mf1']].agg(['mean','std']).round(2))
    print('Saved:', Path(JD)/'results'/f'{a.output}.csv')


if __name__ == '__main__':
    main()
