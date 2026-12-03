"""Measure and verify 1 GiB transfers between host memory and Intel XPUs."""

import argparse
import json
import os
import socket
import statistics
import time
from pathlib import Path

NBYTES = 1 << 30
COUNT = NBYTES // 4


def gpu_id_arg(value):
    if value == 'host':
        return None
    try:
        gpu_id = int(value)
    except ValueError:
        gpu_id = -1
    if gpu_id < 0:
        raise argparse.ArgumentTypeError('expected a nonnegative XPU index or "host"')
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


def benchmark_local(torch, source, destination, pinned):
    gpu_devices = dict.fromkeys(device for device in (source, destination) if device.type == 'xpu')
    if gpu_devices:
        torch.xpu.set_device(next(iter(gpu_devices)))
    src = make_buffer(torch, source, pinned=pinned, fill=True)
    dst = make_buffer(torch, destination, pinned=pinned)
    for device in gpu_devices:
        torch.xpu.synchronize(device)

    direction = f"{'h' if source.type == 'cpu' else 'd'}2{'h' if destination.type == 'cpu' else 'd'}"
    non_blocking = direction == 'd2d' or (pinned and direction in ('h2d', 'd2h'))
    times = []
    print('Iteration   Copy (ms)   Bandwidth (GB/s)', flush=True)
    for iteration in range(1, 11):
        start = time.perf_counter()
        dst.copy_(src, non_blocking=non_blocking)
        for device in gpu_devices:
            torch.xpu.synchronize(device)
        elapsed = time.perf_counter() - start
        times.append(elapsed)
        print(f'{iteration:9d} {elapsed * 1000:11.3f} {NBYTES / elapsed / 1e9:18.2f}', flush=True)

    expected = src if source == destination else make_buffer(torch, destination, fill=True)
    if not torch.equal(dst, expected):
        raise RuntimeError(f'Copy verification failed for {source} -> {destination}')
    median = metrics(statistics.median(times))
    print(f"Median: {median['median_s'] * 1000:.3f} ms | {median['median_GBps']:.2f} GB/s | verified",
          flush=True)
    return {'measurements': [{
        'direction': direction, 'bytes': NBYTES, 'times_s': times,
        'best_s': min(times), 'best_GBps': NBYTES / min(times) / 1e9,
        **median, 'verified': True,
    }]}


def benchmark_mpi(torch, MPI, comm, device, source_gpu, destination_gpu, pinned):
    sender = comm.rank == 0
    gpu_endpoint = device.type == 'xpu'
    if gpu_endpoint:
        torch.xpu.set_device(device)
    host = make_buffer(torch, torch.device('cpu'), pinned=pinned, fill=sender and not gpu_endpoint)
    local = make_buffer(torch, device, fill=sender) if gpu_endpoint else host
    mpi_buffer = [host.numpy(), MPI.INT32_T]
    expected = None if sender else make_buffer(torch, device, fill=True)
    if gpu_endpoint:
        torch.xpu.synchronize(device)

    keys = ['h2h_s', 'destination_pipeline_s']
    if source_gpu:
        keys.insert(0, 'd2h_s')
    if destination_gpu:
        keys.insert(-1, 'h2d_s')
    if sender:
        print('Iteration   Phase   ' + '   '.join(keys) + ' (ms)', flush=True)

    rows = []
    for iteration in range(7):
        comm.Barrier()
        start = time.perf_counter()
        d2h = h2d = 0.0
        if sender and gpu_endpoint:
            host.copy_(local, non_blocking=pinned)
            torch.xpu.synchronize(device)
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
            torch.xpu.synchronize(device)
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
                'iteration': iteration, 'warmup': iteration < 2, 'bad_elements': 0,
                **{key: stages[key] for key in keys},
            })
            phase = 'warmup' if iteration < 2 else 'timed'
            timing = ' '.join(f'{stages[key] * 1000:10.3f}' for key in keys)
            print(f'{iteration:9d} {phase:7s} {timing} | verified', flush=True)

    if sender:
        summary = {key: metrics(statistics.median(row[key] for row in rows if not row['warmup']))
                   for key in keys}
        for key, result in summary.items():
            print(f"{key:25s}: {result['median_s'] * 1000:10.3f} ms | "
                  f"{result['median_GBps']:9.2f} GB/s", flush=True)
        return {'bytes': NBYTES, 'rows': rows, 'summary': summary}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source_host = parser.add_mutually_exclusive_group(required=True)
    source_host.add_argument('--source-host-id', type=int, help='source node index (MPI rank)')
    source_host.add_argument('--source-host-name', help='source node hostname in the MPI allocation')
    parser.add_argument('--source-cpu-id', type=int, help='source Linux logical CPU ID')
    parser.add_argument('--source-gpu-id', type=gpu_id_arg, metavar='ID',
                        help='source XPU index on that node (omit or set to "host" for host memory)')
    destination_host = parser.add_mutually_exclusive_group(required=True)
    destination_host.add_argument('--destination-host-id', type=int, help='destination node index (MPI rank)')
    destination_host.add_argument('--destination-host-name', help='destination node hostname in the MPI allocation')
    parser.add_argument('--destination-cpu-id', type=int, help='destination Linux logical CPU ID')
    parser.add_argument('--destination-gpu-id', type=gpu_id_arg, metavar='ID',
                        help='destination XPU index on that node (omit or set to "host" for host memory)')
    parser.add_argument('--host-memory', choices=('pinned', 'pageable'),
                        help='default: pageable for H2H, pinned for transfers involving an XPU')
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

    needs_gpu = (rank == src_rank and src_gpu is not None) or (rank == dst_rank and dst_gpu is not None)
    count = torch.xpu.device_count() if needs_gpu else 0
    counts = comm.allgather(count) if comm is not None else [count]
    for host_id, gpu_id in ((src_rank, src_gpu), (dst_rank, dst_gpu)):
        if gpu_id is not None and gpu_id >= counts[host_id]:
            parser.error(f'XPU {gpu_id} is unavailable on host {host_id} ({hosts[host_id]}; {counts[host_id]} visible XPUs)')

    # Keep IDs in the result even when both endpoints use the same local XPU index.
    endpoints = {
        'source_host_id': src_rank, 'source_host_name': hosts[src_rank],
        'source_cpu_id': src_cpu, 'source_cpu_affinity': bindings[src_rank][0], 'source_gpu_id': src_gpu,
        'destination_host_id': dst_rank, 'destination_host_name': hosts[dst_rank],
        'destination_cpu_id': dst_cpu, 'destination_cpu_affinity': bindings[dst_rank][0], 'destination_gpu_id': dst_gpu,
        'source_device': f"{hosts[src_rank]}:" + ('cpu' if src_gpu is None else f'xpu:{src_gpu}'),
        'destination_device': f"{hosts[dst_rank]}:" + ('cpu' if dst_gpu is None else f'xpu:{dst_gpu}'),
    }
    if rank == src_rank:
        print(f"{endpoints['source_device']} -> {endpoints['destination_device']} | 1 GiB", flush=True)
        if src_cpu is not None or dst_cpu is not None:
            print(f'CPU affinity: source {bindings[src_rank][0]}, destination {bindings[dst_rank][0]}', flush=True)

    if src_rank == dst_rank:
        if rank != src_rank:
            return
        source = torch.device('cpu') if src_gpu is None else torch.device('xpu', src_gpu)
        destination = torch.device('cpu') if dst_gpu is None else torch.device('xpu', dst_gpu)
        if src_gpu is not None and dst_gpu is not None and src_gpu != dst_gpu:
            can_access_peer = getattr(torch.xpu, 'can_device_access_peer', None)
            if can_access_peer is None or not can_access_peer(source, destination):
                parser.error(f'direct peer access could not be confirmed for {source} -> {destination}')
        result = benchmark_local(torch, source, destination, pinned)
    else:
        # Arrange the selected ranks as source=0 and destination=1 in the pair communicator.
        member = rank in (src_rank, dst_rank)
        pair = comm.Split(0 if member else MPI.UNDEFINED, 0 if rank == src_rank else 1)
        if not member:
            return
        gpu_id = src_gpu if rank == src_rank else dst_gpu
        device = torch.device('cpu') if gpu_id is None else torch.device('xpu', gpu_id)
        result = benchmark_mpi(torch, MPI, pair, device, src_gpu is not None, dst_gpu is not None, pinned)
        pair.Free()

    if rank == src_rank:
        Path('results.json').write_text(json.dumps({
            **endpoints, 'hosts': hosts, 'host_memory': host_memory, **result,
        }, indent=2))


if __name__ == '__main__':
    main()
