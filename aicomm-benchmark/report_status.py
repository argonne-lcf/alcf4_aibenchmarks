"""Create result-table status.csv files from existing benchmark evidence."""
import csv
import json
import re
import statistics
from pathlib import Path
from typing import Any


def write(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def report(root):
    combined = {}
    for path in sorted(root.glob('1_simple_all_reduce/outputs/*/results.csv')):
        run = path.parent.name
        correctness = json.loads(path.with_suffix('.json').read_text())['correctness']
        rows = []
        for raw in csv.DictReader(path.open()):
            row: dict[str, Any] = dict(system=run.split('-')[0], run=run, benchmark='allreduce', **raw)
            for key in list(row):
                if key.startswith('t_') and key.endswith('_s'):
                    row[key[:-2] + '_ms'] = float(row.pop(key)) * 1000
                elif key.endswith('_bytes_per_s'):
                    row[key.replace('_bytes_per_s', '_GBps')] = float(row.pop(key)) / 1e9
            row.update(correctness_checks=correctness['total_checks'],
                       correctness_failures=correctness['total_failures'],
                       verified=correctness['passed'])
            rows.append(row)
        write(path.parent / 'status.csv', rows)
        combined.setdefault(run.split('-')[0], []).extend(rows)
    for path in sorted(root.glob('2_simple_d2d_d2h_h2d/outputs/*/results_summary.csv')):
        run = path.parent.name
        rows = [dict(system=run.split('-')[0], run=run, benchmark='transfer', **row)
                for row in csv.DictReader(path.open())]
        write(path.parent / 'status.csv', rows)
        combined.setdefault(run.split('-')[0], []).extend(rows)
    for folder in sorted((root / 'miniapp/logs').iterdir()):
        if not folder.is_dir():
            continue
        system = 'tara' if folder.name.startswith('tara-') else 'sunspot'
        rows = []
        for path in sorted(folder.glob('miniapp.log_R*.log')):
            text = path.read_text()
            if '==== Finished Running ====' not in text:
                raise ValueError(f'Incomplete miniapp log: {path}')
            match = re.search(r'_R(\d+)_', path.name)
            assert match is not None
            rank = match.group(1)
            pattern = r'INFO:root:(.+?) = \[([^\]]+)\](?: ms)?'
            for metric, numbers in re.findall(pattern, text):
                if not ('times' in metric or 'timing loop' in metric):
                    continue
                values = [float(value) for value in numbers.split()]
                if not values:
                    continue
                row = dict(system=system, run=folder.name, benchmark='miniapp',
                           rank=rank, metric=metric, min_ms=min(values),
                           median_ms=statistics.median(values),
                           mean_ms=statistics.mean(values), max_ms=max(values),
                           recorded_samples=len(values),
                           recorded_times_ms=json.dumps(values),
                           verification='execution only; no numerical correctness check',
                           timing_definition='reported timing-loop array; unfiltered')
                rows.append(row)
        if not rows:
            raise ValueError(f'No miniapp timing arrays: {folder}')
        write(folder / 'status.csv', rows)
        combined.setdefault(system, []).extend(rows)
    for system, rows in combined.items():
        destination = root / 'outputs' / system
        destination.mkdir(parents=True, exist_ok=True)
        write(destination / 'status.csv', rows)
        print(system, len(rows), 'result rows',
              {kind: sum(row['benchmark'] == kind for row in rows)
               for kind in ['allreduce', 'transfer', 'miniapp']})


if __name__ == '__main__':
    report(Path(__file__).resolve().parent)
