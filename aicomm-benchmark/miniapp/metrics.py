"""Device-independent metric definitions. GB means decimal 10**9 bytes."""
import math
import statistics
import time


class Collector:
    def __init__(self, rank, synchronize):
        self.rank = rank
        self.synchronize = synchronize
        self.records = []
        self.outputs = []
        self.verify = False

    def begin(self, iteration, warmup=False, verify=False):
        self.iteration = iteration
        self.warmup = warmup
        self.verify = verify
        self.outputs = []

    def measure(self, operation, section, layer, group_ranks, input, output, call, group=None):
        # Snapshot only during the untimed validation pass; no clone in timed runs.
        source = input.clone() if self.verify else None
        # Drain preceding GEMMs before starting: measure completed communication,
        # not enqueue latency or the preceding compute. End synchronization is timed.
        self.synchronize()
        start = time.perf_counter_ns()
        call()
        self.synchronize()
        elapsed = time.perf_counter_ns() - start
        if not self.warmup:
            self.records.append(operation_record(operation, section, self.rank, self.iteration,
                                layer, group_ranks, input.shape, output.shape,
                                input.element_size(), elapsed))
        self.outputs.append(output)
        if self.verify:
            verify_collective(operation, source, output, group, group_ranks, self.rank)

    def check_finite(self):
        import torch
        if any(not torch.isfinite(output).all().item() for output in self.outputs):
            raise ValueError('non-finite collective result')


def verify_collective(operation, source, output, group, group_ranks, rank):
    """Independent reference from gathered pre-operation tensors; NEVER timed."""
    import torch
    peers = [torch.empty_like(source) for _ in group_ranks]
    torch.distributed.all_gather(peers, source, group=group)
    index = group_ranks.index(rank)
    if operation == 'all_reduce':
        expected = torch.stack(peers).sum(dim=0)
    elif operation == 'all_gather_into_tensor':
        expected = torch.cat(peers, dim=0).reshape(output.shape)
    elif operation == 'reduce_scatter_tensor':
        expected = torch.stack(peers).sum(dim=0).chunk(len(peers), dim=0)[index]
    elif operation == 'all_to_all_single':
        expected = torch.cat([peer.chunk(len(peers), dim=0)[index] for peer in peers], dim=0).reshape(output.shape)
    else:
        raise ValueError('unsupported verification operation')
    tolerance = 0.02 if source.dtype == torch.bfloat16 else 1e-5
    if not torch.isfinite(output).all().item() or not torch.allclose(output, expected, rtol=tolerance, atol=tolerance):
        raise ValueError(f'collective result verification failed: {operation}')
from collections import defaultdict


def compact_matrix(directory):
    import csv
    from pathlib import Path
    rows = []
    for config, section in [('tp8', 'TP'), ('sp8', 'SP'), ('ulysses8', 'Ulysses_SP'), ('dp8', 'DP_gradient_sync')]:
        if (Path(directory) / config / 'RUNNING').exists():
            raise ValueError(f'incomplete run: {config}')
        with (Path(directory) / config / 'results_summary.csv').open() as f:
            records = list(csv.DictReader(f))
        matches = [r for r in records if r['section'] == section]
        if len(matches) != 1:
            raise ValueError(f'expected exactly one {section} summary')
        rows.extend(matches)
        if config == 'dp8':
            whole = [r for r in records if r['section'] == 'whole_step']
            if len(whole) != 1:
                raise ValueError('missing DP whole step summary')
            rows.append(dict(whole[0], section='DP_overall'))
    return rows




def group_layout(world_size, tp, dp_enabled):
    if tp < 1 or world_size < 1 or world_size % tp:
        raise ValueError('world size must be divisible by positive TP degree')
    tp_groups = [list(range(start, start + tp)) for start in range(0, world_size, tp)]
    dp_groups = [list(range(offset, world_size, tp)) for offset in range(tp)] if dp_enabled else [[r] for r in range(world_size)]
    return tp_groups, dp_groups


def bucket_sizes(parameters, largest_bucket):
    if parameters < 1 or largest_bucket < 1:
        raise ValueError('parameter count and bucket size must be positive')
    count, tail = divmod(parameters, largest_bucket)
    return [largest_bucket] * count + ([tail] if tail else [])


def summarize(records, world_size, iterations, expected_operations, configuration):
    expected = dict(expected_operations, whole_step=1)
    grouped = defaultdict(list)
    for r in records:
        if not math.isfinite(r['elapsed_ns']) or r['elapsed_ns'] <= 0:
            raise ValueError('latency must be finite positive')
        key = (r['section'], r['iteration'], r['rank'])
        grouped[key].append(r)
    wanted = {(section, iteration, rank) for section in expected
              for iteration in range(iterations) for rank in range(world_size)}
    if set(grouped) != wanted or any(len(v) != expected[k[0]] for k, v in grouped.items()):
        raise ValueError('unexpected or missing samples')
    rows = []
    for section in expected:
        # Select the slowest rank AFTER summing its calls for each step.
        # Summing each operation's rank maximum would create a fictitious rank.
        critical = []
        for iteration in range(iterations):
            ranks = [grouped[section, iteration, rank] for rank in range(world_size)]
            critical.append(max(ranks, key=lambda rs: sum(r['elapsed_ns'] for r in rs)))
        times = [sum(r['elapsed_ns'] for r in rs) for rs in critical]
        comm = section != 'whole_step'
        # Bytes/ns is numerically decimal GB/s; pool bytes and time, not rates.
        algorithm_bytes = sum(r['algorithm_bytes'] for rs in critical for r in rs) if comm else None
        bus_bytes = sum(r['bus_bytes'] for rs in critical for r in rs) if comm else None
        rows.append(dict(configuration=configuration, section=section, samples=iterations,
                         ranks=world_size, operations_per_rank_iteration=expected[section],
                         latency_mean_ms=statistics.mean(times) / 1e6,
                         latency_min_ms=min(times) / 1e6, latency_max_ms=max(times) / 1e6,
                         algorithm_bytes_per_iteration=algorithm_bytes / iterations if comm else None,
                         algorithm_GB_s=algorithm_bytes / sum(times) if comm else None,
                         bus_GB_s=bus_bytes / sum(times) if comm else None))
    return rows


def operation_record(operation, section, rank, iteration, layer, group_ranks,
                     input_shape, output_shape, element_size, elapsed_ns):
    n = len(group_ranks)
    if n < 2 or rank not in group_ranks:
        raise ValueError('communication requires a participating multi-rank group')
    if not math.isfinite(elapsed_ns) or elapsed_ns <= 0:
        raise ValueError('communication latency must be finite positive')
    input_bytes = math.prod(input_shape) * element_size
    output_bytes = math.prod(output_shape) * element_size
    # Conventional traffic normalization, not observed physical network bytes.
    factors = {'all_reduce': 2 * (n - 1) / n,
               'all_gather_into_tensor': (n - 1) / n,
               'reduce_scatter_tensor': (n - 1) / n,
               'all_to_all_single': (n - 1) / n}
    if operation not in factors:
        raise ValueError(f'unsupported collective: {operation}')
    # Gather uses the full output; scatter uses the full input. Equal-size
    # allreduce/alltoall use their input. Do not multiply by world size again.
    algorithm_bytes = max(input_bytes, output_bytes)
    if algorithm_bytes <= 0:
        raise ValueError('payload must be positive')
    return dict(kind='communication', operation=operation, section=section,
                rank=rank, iteration=iteration, layer=layer, group_ranks=list(group_ranks),
                input_shape=list(input_shape), output_shape=list(output_shape),
                element_size=element_size, input_bytes=input_bytes, output_bytes=output_bytes,
                algorithm_bytes=algorithm_bytes, elapsed_ns=elapsed_ns,
                algorithm_GB_s=algorithm_bytes / elapsed_ns,
                bus_normalization_factor=factors[operation],
                bus_bytes=algorithm_bytes * factors[operation],
                bus_GB_s=algorithm_bytes * factors[operation] / elapsed_ns)


if __name__ == '__main__':
    import csv
    import sys
    from pathlib import Path
    directory = Path(sys.argv[1])
    rows = compact_matrix(directory)
    with (directory / 'results_summary.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print('Section comparison (critical-rank mean latency; decimal GB/s):')
    for r in rows:
        bandwidth = '' if not r.get('algorithm_GB_s') else f" | algorithm {float(r['algorithm_GB_s']):.3f} | normalized bus {float(r['bus_GB_s']):.3f} GB/s"
        print(f"  {r['section']}: {float(r['latency_mean_ms']):.3f} ms{bandwidth}")
