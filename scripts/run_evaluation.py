"""Reproduce both tracks with isolated outputs and an auditable execution log."""
import argparse
import importlib.metadata
import json
from pathlib import Path
import platform
import shlex
import subprocess
import sys
import time
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[1]


def commands(args):
    common = ['--data-dir', args.data_dir, '--work-dir', args.work_dir,
              '--reports', args.reports, '--figures', args.figures, '--reviews', args.reviews]
    training = ['--epochs', str(args.epochs), '--series-epochs', str(args.series_epochs)]
    if args.quick:
        training.append('--quick')
    steps = [('prepare', []), ('baseline', []), ('train', training),
             ('improve', ['--track', 'series', *training])]
    if not args.quick:
        steps.extend([('export-errors', []), ('evaluate', []), ('report', [])])
    return [[sys.executable, 'main.py', command, *common, *extra] for command, extra in steps]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', default='local/data')
    parser.add_argument('--work-dir', default='local/evaluation_run')
    parser.add_argument('--reports', default='reports/evaluation')
    parser.add_argument('--figures', default='reports/evaluation/figures')
    parser.add_argument('--reviews', default='local/evaluation_reviews/reviews.csv')
    parser.add_argument('--epochs', type=int, default=15)
    parser.add_argument('--series-epochs', type=int, default=80)
    parser.add_argument('--quick', action='store_true', help='Small training check; never opens Test')
    args = parser.parse_args()
    if args.epochs < 1 or args.series_epochs < 1:
        parser.error('epoch counts must be positive')
    for name in ('work_dir', 'reports', 'figures'):
        path = ROOT / getattr(args, name)
        if path.exists() and any(path.iterdir()):
            parser.error(f'{name} must be empty or new: {path}; select a new path')
    if (ROOT / args.reviews).exists():
        parser.error('review sheet already exists; choose a new --reviews path')
    reports = ROOT / args.reports
    reports.mkdir(parents=True, exist_ok=True)
    import torch
    metadata = {
        'started_utc': datetime.now(timezone.utc).isoformat(),
        'scope': 'smoke only; Test not evaluated' if args.quick else 'full independent rerun; no new human review',
        'python': sys.version, 'platform': platform.platform(),
        'packages': {p: importlib.metadata.version(p) for p in
                     ('numpy', 'pandas', 'matplotlib', 'torch', 'torchvision', 'scikit-learn', 'yfinance')},
        'cuda': torch.version.cuda, 'cuda_available': torch.cuda.is_available(),
        'device': torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU/MPS',
        'arguments': vars(args), 'steps': [],
    }
    destination = reports / 'execution.json'
    for index, command in enumerate(commands(args), 1):
        label = command[2]
        log = reports / f'{index:02d}_{label}.log'
        print(f'[{index}] {shlex.join(command)}', flush=True)
        started = time.perf_counter()
        with log.open('w', encoding='utf-8') as output:
            result = subprocess.run(command, cwd=ROOT, stdout=output, stderr=subprocess.STDOUT)
        metadata['steps'].append({'command': shlex.join(command), 'returncode': result.returncode,
                                  'seconds': round(time.perf_counter()-started, 3), 'log': log.name})
        metadata['completed_utc'] = datetime.now(timezone.utc).isoformat()
        destination.write_text(json.dumps(metadata, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
        if result.returncode:
            print(log.read_text(encoding='utf-8')[-6000:], file=sys.stderr)
            raise SystemExit(result.returncode)
        print(f'    completed in {metadata["steps"][-1]["seconds"]:.1f}s', flush=True)
    print(f'Completed. Evidence: {destination}', flush=True)
    print('New image-error candidates remain unreviewed. Historical human tags were not copied to new predictions.')


if __name__ == '__main__':
    main()
