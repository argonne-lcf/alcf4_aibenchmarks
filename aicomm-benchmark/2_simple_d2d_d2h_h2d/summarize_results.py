"""Flatten recorded transfer results without changing timing definitions."""
import argparse
import csv
import json
from pathlib import Path


def write_csv(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def headline_rows(summaries):
    """One scenario per row, memory types side-by-side; stages stay in backup."""
    grouped = {}
    for row in summaries:
        name = row['case']
        grouped.setdefault(name, []).append(row)
    result = []
    for name, rows in grouped.items():
        if 'bidirectional' in name:
            metric = 'elapsed_s'
        elif name.startswith('network_'):
            metric = 'destination_pipeline_s'
        else:
            metric = next((row.get('metric') for row in rows if 'metric' in row), None)
        base = dict(scenario=name, metric=metric)
        for key in ('scope', 'direction', 'source_host_name', 'destination_host_name',
                    'source_gpu_id', 'destination_gpu_id', 'bytes_per_direction'):
            base[key] = rows[0].get(key)
        for memory in ('pinned', 'pageable'):
            matching = [row for row in rows if row.get('metric') == metric
                        and row.get('host_memory') == memory]
            if len(matching) == 1:
                row = matching[0]
                for key in ('median_ms', 'per_direction_GBps', 'aggregate_GBps', 'verified'):
                    base[f'{memory}_{key}'] = row.get(key)
            else:
                base[f'{memory}_verified'] = False
                base[f'{memory}_error'] = 'missing or ambiguous headline metric'
        result.append(base)
    return result


def summarize(root):
    summaries, samples = [], []
    statuses = list(csv.DictReader((root / 'status.tsv').open(), delimiter='\t'))
    for status in statuses:
        path = root / status['case'] / 'results.json'
        base = dict(case=status['case'], exit_code=int(status['exit_code']))
        if not path.exists():
            summaries.append(dict(base, error='missing results.json'))
            continue
        data = json.loads(path.read_text())
        for key in ('source_host_name', 'destination_host_name', 'source_gpu_id',
                    'destination_gpu_id', 'source_cpu_id', 'destination_cpu_id',
                    'source_cpu_affinity', 'destination_cpu_affinity', 'direction',
                    'overlap_verified'):
            base[key] = data.get(key)
        base['scope'] = ('local' if data['source_host_id'] == data['destination_host_id']
                         else 'network')
        base['results_file'] = str(path.relative_to(root))
        for memory, case in data['cases'].items():
            common = dict(base, host_memory=memory)
            if 'measurements' in case:
                for measurement in case['measurements']:
                    summary = dict(common, metric=measurement['direction'],
                                   bytes_per_direction=measurement['bytes'],
                                   verified=measurement['verified'],
                                   median_ms=measurement['median_s'] * 1000,
                                   best_ms=measurement['best_s'] * 1000,
                                   per_direction_GBps=measurement['median_GBps'],
                                   best_GBps=measurement['best_GBps'],
                                   sample_definition='all recorded times; no warmup flag supplied')
                    summaries.append(summary)
                    for index, seconds in enumerate(measurement['times_s']):
                        samples.append(dict(common, metric=measurement['direction'],
                                            iteration=index, warmup='unspecified',
                                            elapsed_ms=seconds * 1000,
                                            verified=measurement['verified']))
            else:
                recorded = case['rows']
                verified = all(row['verified'] if 'verified' in row
                               else row['bad_elements'] == 0 for row in recorded)
                for metric, values in case['summary'].items():
                    summaries.append(dict(common, metric=metric,
                                          bytes_per_direction=case.get('bytes', 1 << 30),
                                          verified=verified,
                                          median_ms=values['median_s'] * 1000,
                                          per_direction_GBps=values.get('per_direction_GBps',
                                                                       values.get('median_GBps')),
                                          aggregate_GBps=values.get('aggregate_GBps'),
                                          sample_definition='summary excludes flagged warmups'))
                for row in recorded:
                    sample = dict(common, **row)
                    for key in list(sample):
                        if key.endswith('_s'):
                            sample[key[:-2] + '_ms'] = sample.pop(key) * 1000
                    samples.append(sample)
    write_csv(root / 'results_summary.csv', headline_rows(summaries))
    write_csv(root / 'backup_detailed_results_summary.csv', summaries)
    write_csv(root / 'backup_detailed_results_samples.csv', samples)
    print(f'{len(statuses)} launches; {len(summaries)} metric rows; {len(samples)} sample rows')
    return summaries, samples


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run_directory', type=Path)
    summarize(parser.parse_args().run_directory)
