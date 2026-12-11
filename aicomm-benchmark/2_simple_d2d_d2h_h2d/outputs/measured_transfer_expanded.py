import argparse
import json
import os
import socket
import statistics
import time
from pathlib import Path

NBYTES = 1 << 30
COUNT = NBYTES // 4
GPU_BACKEND = "xpu"  # Resolved by main before any allocation.


def select_backend(torch, requested='auto'):
    available = [name for name in ('cuda', 'xpu')
                 if hasattr(torch, name) and getattr(torch, name).is_available()]
    if requested == 'auto':
        if len(available) != 1:
            raise ValueError('Expected exactly one available CUDA/XPU backend; use --device explicitly')
        return available[0]
    if requested not in available:
        raise ValueError(f'Requested {requested} backend is unavailable')
    return requested


def gpu_id_arg(value):
    if value == 'host':
        return None
    try:
        gpu_id = int(value)
    except ValueError:
        gpu_id = -1
    if gpu_id < 0:
        raise argparse.ArgumentTypeError('expected a nonnegative GPU index or "host"')
    return gpu_id


def host_rank(host_id, host_name, hosts):
    if host_id is not None:
        if not 0 <= host_id < len(hosts):
            raise ValueError(f'host ID {host_id} is out of range (0 to {len(hosts) - 1})')
        return host_id
    name = host_name.rstrip('.').lower()
    names = [host.rstrip('.').lower() for host in hosts]
    matches = [i for i, host in enumerate(names) if host == name]
    if not matches:
        matches = [i for i, host in enumerate(names)
                   if ('.' not in name or '.' not in host) and host.split('.')[0] == name.split('.')[0]]
    if len(matches) != 1:
        reason = 'is ambiguous' if matches else 'is outside the MPI allocation'
        raise ValueError(f'host name {host_name!r} {reason}; launched hosts: {hosts}')
    return matches[0]


def bind_cpus(requested):
    if not hasattr(os, 'sched_getaffinity') or not hasattr(os, 'sched_setaffinity'):
        if requested:
            raise ValueError('per-endpoint CPU binding requires Linux CPU affinity support')
        return None
    allowed = os.sched_getaffinity(0)
    if requested:
        unavailable = requested - allowed
        if unavailable:
            raise ValueError(f'CPUs {sorted(unavailable)} are outside the current affinity '
                             f'{sorted(allowed)}. Use --cpu-bind=none on mpiexec for script-managed binding.')
        os.sched_setaffinity(0, requested)
        allowed = os.sched_getaffinity(0)
        if allowed != requested:
            raise ValueError(f'requested CPUs {sorted(requested)}, got {sorted(allowed)}')
    return sorted(allowed)


def make_buffer(torch, device, *, pinned=False, fill=False):
    buffer = torch.empty(COUNT, dtype=torch.int32, device=device,
                         pin_memory=pinned and device.type == 'cpu')
    if fill:
        # Generate identical data independently on the source and destination.
        torch.arange(1, COUNT + 1, device=device, out=buffer).mul_(1_664_525)
    return buffer


def metrics(elapsed):
    return {'median_s': elapsed, 'median_GBps': NBYTES / elapsed / 1e9}


def print_transfer_result(stage, source_memory, destination_memory, pinned, elapsed,
                          iteration=None, phase='median'):
    # GB/s counts one 1 GiB payload, not combined read/write traffic.
    host_kind = f'{GPU_BACKEND.upper()}-pinned' if pinned else 'ordinary/pageable'
    print(f'{stage.upper():10s} | buffer=1 GiB ({NBYTES:,} bytes), int32 | '
          f'{source_memory} -> {destination_memory} | host={host_kind} | '
          f'{phase}' + (f' iteration={iteration}' if iteration is not None else '')
          + f' | {elapsed * 1000:.3f} ms | {NBYTES / elapsed / 1e9:.2f} GB/s', flush=True)


def benchmark_local(torch, source, destination, pinned):
    gpu_devices = dict.fromkeys(device for device in (source, destination) if device.type == GPU_BACKEND)
    if gpu_devices:
        getattr(torch, GPU_BACKEND).set_device(next(iter(gpu_devices)))
    src = make_buffer(torch, source, pinned=pinned, fill=True)
    dst = make_buffer(torch, destination, pinned=pinned)
    for device in gpu_devices:
        getattr(torch, GPU_BACKEND).synchronize(device)

    direction = f"{'h' if source.type == 'cpu' else 'd'}2{'h' if destination.type == 'cpu' else 'd'}"
    non_blocking = direction == 'd2d' or (pinned and direction in ('h2d', 'd2h'))
    times = []
    print('Iteration   Copy (ms)   Bandwidth (GB/s)', flush=True)
    for iteration in range(25):
        start = time.perf_counter()
        dst.copy_(src, non_blocking=non_blocking)
        for device in gpu_devices:
            getattr(torch, GPU_BACKEND).synchronize(device)
        elapsed = time.perf_counter() - start
        if iteration >= 5:
            times.append(elapsed)
        print_transfer_result(direction, str(source), str(destination), pinned, elapsed, iteration, 'timed')

    expected = src if source == destination else make_buffer(torch, destination, fill=True)
    if not torch.equal(dst, expected):
        raise RuntimeError(f'Copy verification failed for {source} -> {destination}')
    median = metrics(statistics.median(times))
    print_transfer_result(direction, str(source), str(destination), pinned, median['median_s'])
    print(f"Median: {median['median_s'] * 1000:.3f} ms | {median['median_GBps']:.2f} GB/s | verified",
          flush=True)
    return {'measurements': [{
        'direction': direction, 'bytes': NBYTES, 'times_s': times,
        'best_s': min(times), 'best_GBps': NBYTES / min(times) / 1e9,
        **median, 'verified': True,
    }]}


def benchmark_mpi(torch, MPI, comm, device, source_gpu, destination_gpu, pinned):
    sender = comm.rank == 0
    gpu_endpoint = device.type == GPU_BACKEND
    if gpu_endpoint:
        getattr(torch, GPU_BACKEND).set_device(device)
    host = make_buffer(torch, torch.device('cpu'), pinned=pinned, fill=sender and not gpu_endpoint)
    local = make_buffer(torch, device, fill=sender) if gpu_endpoint else host
    mpi_buffer = [host.numpy(), MPI.INT32_T]
    expected = None if sender else make_buffer(torch, device, fill=True)
    if gpu_endpoint:
        getattr(torch, GPU_BACKEND).synchronize(device)

    keys = ['h2h_s', 'destination_pipeline_s']
    if source_gpu:
        keys.insert(0, 'd2h_s')
    if destination_gpu:
        keys.insert(-1, 'h2d_s')
    if sender:
        print('Iteration   Phase   ' + '   '.join(keys) + ' (ms)', flush=True)

    rows = []
    for iteration in range(25):
        comm.Barrier()
        start = time.perf_counter()
        d2h = h2d = 0.0
        if sender and gpu_endpoint:
            host.copy_(local, non_blocking=pinned)
            getattr(torch, GPU_BACKEND).synchronize(device)
            d2h = time.perf_counter() - start

        comm.Barrier()
        mpi_start = time.perf_counter()
        if sender:
            comm.Send(mpi_buffer, dest=1, tag=10)
        else:
            comm.Recv(mpi_buffer, source=0, tag=10)
        mpi_end = time.perf_counter()
        if not sender and gpu_endpoint:
            local.copy_(host, non_blocking=pinned)
            getattr(torch, GPU_BACKEND).synchronize(device)
            h2d = time.perf_counter() - mpi_end
        elapsed = time.perf_counter() - start

        verified = comm.bcast(None if sender else torch.equal(local, expected), root=1)
        if not verified:
            raise RuntimeError(f'MPI transfer verification failed at iteration {iteration}')
        gathered = comm.gather((d2h, mpi_end - mpi_start, h2d, elapsed), root=0)
        if sender:
            tx, rx = gathered
            stages = {'d2h_s': tx[0], 'h2h_s': max(tx[1], rx[1]),
                      'h2d_s': rx[2], 'destination_pipeline_s': rx[3]}
            rows.append({
                'iteration': iteration, 'warmup': iteration < 5, 'bad_elements': 0,
                **{key: stages[key] for key in keys},
            })
            phase = 'warmup' if iteration < 5 else 'timed'
            memory_paths = {
                'd2h_s': ('source GPU memory', 'source host memory'),
                'h2h_s': ('source host memory', 'destination host memory (MPI)'),
                'h2d_s': ('destination host memory', 'destination GPU memory'),
                'destination_pipeline_s': (
                    'source GPU memory' if source_gpu else 'source host memory',
                    'destination GPU memory' if destination_gpu else 'destination host memory'),
            }
            for key in keys:
                print_transfer_result(key.removesuffix('_s'), *memory_paths[key], pinned,
                                      stages[key], iteration, phase)
            print('Full destination buffer verified', flush=True)

    if sender:
        summary = {key: metrics(statistics.median(row[key] for row in rows if not row['warmup']))
                   for key in keys}
        print('\nMEDIANS: five measured iterations; two warmups excluded', flush=True)
        for key, result in summary.items():
            print_transfer_result(key.removesuffix('_s'), *memory_paths[key], pinned,
                                  result['median_s'])
        return {'bytes': NBYTES, 'rows': rows, 'summary': summary}


def benchmark_bidirectional(torch, MPI, comm, source, destination, pinned):
    """Independent forward/reverse buffers; no claimed hardware overlap."""
    local = comm is None
    devices = list(dict.fromkeys(d for d in (source, destination) if d.type == GPU_BACKEND))
    def sync():
        for d in devices:
            getattr(torch, GPU_BACKEND).synchronize(d)
    rows = []
    if local:
        forward = make_buffer(torch, source, pinned=pinned, fill=True)
        reverse = make_buffer(torch, destination, pinned=pinned, fill=True)
        forward_out = make_buffer(torch, destination, pinned=pinned)
        reverse_out = make_buffer(torch, source, pinned=pinned)
        streams = ([getattr(torch, GPU_BACKEND).Stream(device=destination if destination.type == GPU_BACKEND else source),
                    getattr(torch, GPU_BACKEND).Stream(device=source if source.type == GPU_BACKEND else destination)]
                   if devices else [])
        def enqueue(dst, src, index):
            if streams:
                with getattr(torch, GPU_BACKEND).stream(streams[index % len(streams)]):
                    dst.copy_(src, non_blocking=True)
            else:
                dst.copy_(src)
        for iteration in range(25):
            sync(); start = time.perf_counter()
            enqueue(forward_out, forward, 0)
            enqueue(reverse_out, reverse, 1)
            sync(); elapsed = time.perf_counter() - start
            assert torch.equal(forward_out, reverse) and torch.equal(reverse_out, forward)
            rows.append({'iteration': iteration, 'warmup': iteration < 5,
                         'elapsed_s': elapsed, 'verified': True})
    else:
        # Both ranks send their own payload and receive into a distinct buffer.
        device = source if comm.rank == 0 else destination
        devices = [device] if device.type == GPU_BACKEND else []
        tx = make_buffer(torch, torch.device('cpu'), pinned=pinned, fill=device.type == 'cpu')
        rx = make_buffer(torch, torch.device('cpu'), pinned=pinned)
        gpu_tx = make_buffer(torch, device, fill=True) if devices else tx
        gpu_rx = make_buffer(torch, device) if devices else rx
        expected = make_buffer(torch, device, fill=True)
        # Distinguish the directions' payloads to detect receiving one's own data.
        gpu_tx.add_(comm.rank)
        expected.add_(1 - comm.rank)
        sync()
        for iteration in range(25):
            comm.Barrier(); start = time.perf_counter()
            if devices:
                tx.copy_(gpu_tx, non_blocking=pinned); sync()
            comm.Barrier(); network_start = time.perf_counter()
            requests = [comm.Irecv([rx.numpy(), MPI.INT32_T], 1 - comm.rank, 20),
                        comm.Isend([tx.numpy(), MPI.INT32_T], 1 - comm.rank, 20)]
            MPI.Request.Waitall(requests)
            network_s = time.perf_counter() - network_start
            if devices:
                gpu_rx.copy_(rx, non_blocking=pinned); sync()
            elapsed = time.perf_counter() - start
            verified = comm.allreduce(bool(torch.equal(gpu_rx, expected)), op=MPI.LAND)
            assert verified, 'bidirectional destination verification failed'
            elapsed = comm.allreduce(elapsed, op=MPI.MAX)
            network_s = comm.allreduce(network_s, op=MPI.MAX)
            rows.append({'iteration': iteration, 'warmup': iteration < 5,
                         'elapsed_s': elapsed, 'h2h_s': network_s, 'verified': True})
    summary = {}
    for key in ['elapsed_s'] + ([] if local else ['h2h_s']):
        elapsed = statistics.median(row[key] for row in rows if not row['warmup'])
        summary[key] = {'median_s': elapsed, 'per_direction_GBps': NBYTES / elapsed / 1e9,
                        'aggregate_GBps': 2 * NBYTES / elapsed / 1e9}
    if local or comm.rank == 0:
        for row in rows:
            print(f"BIDIRECTIONAL iteration={row['iteration']} warmup={row['warmup']} "
                  f"buffer=1 GiB per direction int32 host={GPU_BACKEND.upper() + '-pinned' if pinned else 'ordinary/pageable'} "
                  f"{row['elapsed_s'] * 1000:.3f} ms "
                  f"aggregate={2 * NBYTES / row['elapsed_s'] / 1e9:.2f} GB/s | verified", flush=True)
        print('BIDIRECTIONAL SUMMARY:', json.dumps(summary), flush=True)
    return {'rows': rows, 'summary': summary,
            'overlap_verified': False,
            'per_direction_definition': 'one payload divided by shared completion interval'}


def main():
    global GPU_BACKEND
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', choices=('auto', 'cuda', 'xpu'), default='auto',
                        help='auto selects the sole available accelerator backend')
    source_host = parser.add_mutually_exclusive_group(required=True)
    source_host.add_argument('--source-host-id', type=int, help='source node index (MPI rank)')
    source_host.add_argument('--source-host-name', help='source node hostname in the MPI allocation')
    parser.add_argument('--source-cpu-id', type=int, help='source Linux logical CPU ID')
    parser.add_argument('--source-gpu-id', type=gpu_id_arg, metavar='ID',
                        help='source GPU index on that node (omit or set to "host" for host memory)')
    destination_host = parser.add_mutually_exclusive_group(required=True)
    destination_host.add_argument('--destination-host-id', type=int, help='destination node index (MPI rank)')
    destination_host.add_argument('--destination-host-name', help='destination node hostname in the MPI allocation')
    parser.add_argument('--destination-cpu-id', type=int, help='destination Linux logical CPU ID')
    parser.add_argument('--destination-gpu-id', type=gpu_id_arg, metavar='ID',
                        help='destination GPU index on that node (omit or set to "host" for host memory)')
    parser.add_argument('--host-memory', choices=('pinned', 'pageable', 'both'), default='both',
                        help='default: test both GPU-runtime-pinned and ordinary pageable host buffers')
    parser.add_argument('--direction', choices=('unidirectional', 'bidirectional'), default='unidirectional')
    args = parser.parse_args()

    src_gpu, dst_gpu = args.source_gpu_id, args.destination_gpu_id
    src_cpu, dst_cpu = args.source_cpu_id, args.destination_cpu_id
    if any(cpu is not None and cpu < 0 for cpu in (src_cpu, dst_cpu)):
        parser.error('CPU IDs must be nonnegative Linux logical CPU indices')
    host_memory = args.host_memory or ('pageable' if src_gpu is None and dst_gpu is None else 'pinned')
    pinned = host_memory == 'pinned'

    try:
        from mpi4py import MPI
    except ModuleNotFoundError as exc:
        if exc.name != 'mpi4py':
            raise
        host_ids = (args.source_host_id, args.destination_host_id)
        if any(host_id not in (0, None) for host_id in host_ids) or any(
            name in os.environ for name in ('PMI_SIZE', 'PMIX_RANK', 'OMPI_COMM_WORLD_SIZE', 'PALS_RANKID')
        ):
            parser.error('MPI launches and host IDs beyond 0 require mpi4py')
        MPI = None

    comm = MPI.COMM_WORLD if MPI is not None else None
    rank, size = (comm.rank, comm.size) if comm is not None else (0, 1)
    hostname = socket.gethostname()
    hosts = comm.allgather(hostname) if comm is not None else [hostname]
    if len(set(hosts)) != size:
        parser.error(f'expected one MPI rank per node; got {hosts}')
    try:
        src_rank = host_rank(args.source_host_id, args.source_host_name, hosts)
        dst_rank = host_rank(args.destination_host_id, args.destination_host_name, hosts)
    except ValueError as exc:
        parser.error(str(exc))

    # A local copy uses one process, so both CPU IDs form one affinity mask.
    requested = {cpu for host_id, cpu in ((src_rank, src_cpu), (dst_rank, dst_cpu))
                 if host_id == rank and cpu is not None}
    affinity, binding_error = None, None
    if rank in (src_rank, dst_rank):
        try:
            affinity = bind_cpus(requested)
        except (OSError, ValueError) as exc:
            binding_error = f'CPU affinity on {hostname}: {exc}'
    bindings = comm.allgather((affinity, binding_error)) if comm is not None else [(affinity, binding_error)]
    for _, error in bindings:
        if error:
            parser.error(error)

    import torch

    backend_error = None
    try:
        GPU_BACKEND = select_backend(torch, args.device)
    except ValueError as exc:
        backend_error = str(exc)
    backend_states = comm.allgather((GPU_BACKEND, backend_error)) if comm is not None else [(GPU_BACKEND, backend_error)]
    if any(error for _, error in backend_states):
        parser.error(f'Backend selection failed on ranks: {backend_states}')
    if len({name for name, _ in backend_states}) != 1:
        parser.error(f'Mixed accelerator backends are unsupported: {backend_states}')

    needs_gpu = (rank == src_rank and src_gpu is not None) or (rank == dst_rank and dst_gpu is not None)
    count = getattr(torch, GPU_BACKEND).device_count() if needs_gpu else 0
    counts = comm.allgather(count) if comm is not None else [count]
    for host_id, gpu_id in ((src_rank, src_gpu), (dst_rank, dst_gpu)):
        if gpu_id is not None and gpu_id >= counts[host_id]:
            parser.error(f'{GPU_BACKEND} {gpu_id} is unavailable on host {host_id} ({hosts[host_id]}; {counts[host_id]} visible GPUs)')

    # Keep IDs in the result even when both endpoints use the same local GPU index.
    endpoints = {
        'accelerator_backend': GPU_BACKEND,
        'source_host_id': src_rank, 'source_host_name': hosts[src_rank],
        'source_cpu_id': src_cpu, 'source_cpu_affinity': bindings[src_rank][0], 'source_gpu_id': src_gpu,
        'destination_host_id': dst_rank, 'destination_host_name': hosts[dst_rank],
        'destination_cpu_id': dst_cpu, 'destination_cpu_affinity': bindings[dst_rank][0], 'destination_gpu_id': dst_gpu,
        'source_device': f"{hosts[src_rank]}:" + ('cpu' if src_gpu is None else f'{GPU_BACKEND}:{src_gpu}'),
        'destination_device': f"{hosts[dst_rank]}:" + ('cpu' if dst_gpu is None else f'{GPU_BACKEND}:{dst_gpu}'),
    }
    if rank == src_rank:
        print(f"{endpoints['source_device']} -> {endpoints['destination_device']} | 1 GiB", flush=True)
        if src_cpu is not None or dst_cpu is not None:
            print(f'CPU affinity: source {bindings[src_rank][0]}, destination {bindings[dst_rank][0]}', flush=True)

    if rank == src_rank:
        print('RUN CONFIG:', json.dumps({**endpoints, 'direction': args.direction,
              'host_memory': host_memory, 'payload_bytes_per_direction': NBYTES,
              'dtype': 'int32', 'apis': 'PyTorch copy_ + synchronize; mpi4py for cross-node',
              'route': 'network with host staging' if src_rank != dst_rank else 'physical link unknown',
              'overlap_verified': False}), flush=True)

    if src_rank == dst_rank:
        if rank != src_rank:
            return
        source = torch.device('cpu') if src_gpu is None else torch.device(GPU_BACKEND, src_gpu)
        destination = torch.device('cpu') if dst_gpu is None else torch.device(GPU_BACKEND, dst_gpu)
        if src_gpu is not None and dst_gpu is not None and src_gpu != dst_gpu:
            can_access_peer = getattr(getattr(torch, GPU_BACKEND), 'can_device_access_peer', None)
            if can_access_peer is None or not can_access_peer(source, destination):
                parser.error(f'direct peer access could not be confirmed for {source} -> {destination}')
        cases = {}
        for memory in (['pinned', 'pageable'] if host_memory == 'both' else [host_memory]):
            print(f'\n=== Host memory: {memory} ===', flush=True)
            cases[memory] = (benchmark_bidirectional(torch, MPI, None, source, destination, memory == 'pinned')
                             if args.direction == 'bidirectional' else
                             benchmark_local(torch, source, destination, memory == 'pinned'))
        result = cases[host_memory] if host_memory != 'both' else {'cases': cases}
    else:
        # Arrange the selected ranks as source=0 and destination=1 in the pair communicator.
        member = rank in (src_rank, dst_rank)
        pair = comm.Split(0 if member else MPI.UNDEFINED, 0 if rank == src_rank else 1)
        if not member:
            return
        gpu_id = src_gpu if rank == src_rank else dst_gpu
        device = torch.device('cpu') if gpu_id is None else torch.device(GPU_BACKEND, gpu_id)
        # Run each allocation type independently; never overwrite the first case's results.
        cases = {}
        for memory in (['pinned', 'pageable'] if host_memory == 'both' else [host_memory]):
            pair.Barrier()
            if pair.rank == 0:
                print(f'\n=== Host memory: {memory} ===', flush=True)
            if args.direction == 'bidirectional':
                source = torch.device('cpu') if src_gpu is None else torch.device(GPU_BACKEND, src_gpu)
                destination = torch.device('cpu') if dst_gpu is None else torch.device(GPU_BACKEND, dst_gpu)
                case = benchmark_bidirectional(torch, MPI, pair, source, destination, memory == 'pinned')
            else:
                case = benchmark_mpi(torch, MPI, pair, device,
                                     src_gpu is not None, dst_gpu is not None, memory == 'pinned')
            if pair.rank == 0:
                cases[memory] = case
        result = cases[host_memory] if rank == src_rank and host_memory != 'both' else {'cases': cases}
        pair.Free()

    if rank == src_rank:
        Path('results.json').write_text(json.dumps({
            **endpoints, 'hosts': hosts, 'host_memory': host_memory,
            'direction': args.direction, 'overlap_verified': False, **result,
        }, indent=2))


if __name__ == '__main__':
    main()
