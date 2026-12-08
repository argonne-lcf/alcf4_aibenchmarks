"""Transformer proxy GEMMs with completed TP/SP/Ulysses/DP communication timing."""
import argparse
import csv
import hashlib
import json
import logging
import os
import socket
import time
from pathlib import Path

import torch
from metrics import Collector, bucket_sizes, group_layout, summarize


def parse_bool(value):
    if value.lower() in ('true', '1', 'yes'):
        return True
    if value.lower() in ('false', '0', 'no'):
        return False
    raise argparse.ArgumentTypeError('expected true or false')


parser = argparse.ArgumentParser(description="parse input arguments for tensor and data  parallel partial benchmark")

parser.add_argument("-s", "--sequence_length",
                    help="Maximum sequence length. The size of the ALLGATHER buffer",
                    type=int, default=4608)
parser.add_argument("-d", "--hidden_dimension",
                    help="Hidden dimension for the matrix multiplication. Proxy for the model size.",
                    type=int, default=9216)
parser.add_argument("-it", "--iterations",
                    help="number of iterations for the timing loop",
                    type=int, default=3)
parser.add_argument("-wit", "--warmup_iterations", help="number of warmup iterations",
                    type=int, default=2)

parser.add_argument("-bucket", "--grad_allreduce_bucket", help="The largest bucket of message passed to do the allreduce over the data parallel groups (in number of elements in a message).",
                    type=float, default=5e8)

parser.add_argument("-dp_switch", "--data_parallel_switch", help="If TRUE, calculates data parallelism degree based of tp_degree",
                    type=parse_bool, default=True)

parser.add_argument("-tp_degree", "--tensor_parallel_degree", help="Tensor Parallel degree. In this context, the model is distributed across the number of (tensor parallel degree)) ranks",
                    type=int, default=None)

parser.add_argument("-sp_switch", "--sequence_parallel_switch", help="Switch sequence parallelism on or off", action='store_true')

parser.add_argument("-ulysses_enable", "--ulysses_sequence_parallel_switch", help="Switch Ulysses parallelism on or off", action='store_true')

parser.add_argument("-n_layers", "--number_of_transformer_layers", help="Number of transformer layers", type=int, default=80)

parser.add_argument("-ones", "--torch_ones", help="Fixed inputs and weights with torch.ones", action='store_true')

parser.add_argument("--init_std", help="Standard deviation for initializing weights and inputs with normal distribution",
                    type=float, default=0.01)

parser.add_argument("--init_mean", help="Mean for initializing weights and inputs with normal distribution",
                    type=float, default=0.0)

parser.add_argument("-p", "--precision", help="Data type for the elements of a tensor. float32 and bfloat16 supported.",
                    type=str, default="float32")

parser.add_argument("-dvc", "--device", help="Device type. cuda and xpu supported.",
                    type=str, default="cuda")

parser.add_argument("-f", "--log_file", help="Output file name",
                    type=str, default="tensor_parallel.log")

parser.add_argument("-dir", "--log_directory", help="Output file path",
                    type=str, default="logs/")

parser.add_argument("--tg1", help="TP with first half of GPUs", action='store_true')
parser.add_argument("--tg2", help="TP with second half of GPUs", action='store_true')
parser.add_argument("--no_grad_sync", help="Do NOT perform gradient synchronization over dp groups", action='store_true')
parser.add_argument("--barrier", help="Put a torch barrier before the grad sync allreduce", action='store_true')

parser.add_argument("--logging", help="Switch logging on", action='store_true')
parser.add_argument("--save", help="Save detail results in npy format", action='store_true') ## Generates huge files, use with caution
parser.add_argument("--trace", default=None, type=str)

parser.add_argument('--configuration', default=None, help='label in results_summary.csv')
parser.add_argument('--require_cross_node', action='store_true', help='reject active groups contained on one host')


def validate_args(args, world_size):
    TP = args.tensor_parallel_degree or 1
    if args.tg1 or args.tg2:
        raise ValueError('half-TP --tg1/--tg2 paths are unsupported: not all ranks participate')
    group_layout(world_size, TP, args.data_parallel_switch)
    if args.precision not in ('float32', 'bfloat16') or args.device not in ('cuda', 'xpu'):
        raise ValueError('supported precision float32/bfloat16; device cuda/xpu')
    if args.sequence_parallel_switch and args.ulysses_sequence_parallel_switch:
        raise ValueError('SP and Ulysses are mutually exclusive')
    if min(args.sequence_length, args.hidden_dimension, args.number_of_transformer_layers, args.iterations) < 1 or args.warmup_iterations < 0:
        raise ValueError('positive model sizes/iterations and nonnegative warmup required')
    if args.sequence_length % TP or args.hidden_dimension % TP:
        raise ValueError('sequence length and hidden dimension must be divisible by TP')
    if (args.sequence_parallel_switch or args.ulysses_sequence_parallel_switch) and TP < 2:
        raise ValueError('SP/Ulysses require TP >= 2')
    if int(args.grad_allreduce_bucket) < 1:
        raise ValueError('gradient bucket must be positive')
    return TP


def make_tensors(args, TP, device):
    # Same four attention/MLP proxy GEMMs as the original miniapp. No attention,
    # backward, optimizer or synthetic compute is introduced here.
    S, H, M = args.sequence_length, args.hidden_dimension, 1
    ULSS = args.ulysses_sequence_parallel_switch
    data_type = getattr(torch, args.precision)
    def initialized(shape, scale=None):
        if args.torch_ones:
            return torch.ones(shape, dtype=data_type, device=device) * (1 if scale is None else scale)
        return torch.normal(mean=args.init_mean, std=torch.ones(shape, dtype=data_type, device=device) * args.init_std)
    width = H if ULSS else H // TP
    attn_W_QKV = initialized([width, H], 1e-4)
    attn_WO = initialized([H, width], 1e-3)
    mat_h_4h = initialized([4 * width, H], 1e-4)
    mat_4h_h = initialized([H, 4 * width], 1e-3)
    n_layers = args.number_of_transformer_layers
    number_of_total_parameters = sum(w.numel() for w in (attn_W_QKV, attn_WO, mat_h_4h, mat_4h_h)) * n_layers
    gradient_bucket_sizes = bucket_sizes(number_of_total_parameters, int(args.grad_allreduce_bucket))
    return dict(input=initialized([S, M, H]), partial_input=initialized([S // TP, M, H]),
                partial_interim2=torch.zeros([S // TP, M, H], dtype=data_type, device=device),
                partial_interim4=torch.zeros([S // TP, M, H], dtype=data_type, device=device),
                attn_W_QKV=attn_W_QKV, attn_WO=attn_WO, mat_h_4h=mat_h_4h, mat_4h_h=mat_4h_h,
                number_of_total_parameters=number_of_total_parameters,
                gradient_bucket_sizes=gradient_bucket_sizes,
                allreduce_grad=torch.ones([max(gradient_bucket_sizes)], dtype=data_type, device=device))


def run_iterations(args, tensors, tp_group, dp_group, tp_ranks, dp_ranks,
                   collector, iterations, warmup=False, verify=False):
    input, partial_input = tensors['input'], tensors['partial_input']
    partial_interim2, partial_interim4 = tensors['partial_interim2'], tensors['partial_interim4']
    attn_W_QKV, attn_WO = tensors['attn_W_QKV'], tensors['attn_WO']
    mat_h_4h, mat_4h_h = tensors['mat_h_4h'], tensors['mat_4h_h']
    TP = len(tp_ranks)
    SP, ULSS = args.sequence_parallel_switch, args.ulysses_sequence_parallel_switch
    section = 'Ulysses_SP' if ULSS else 'SP' if SP else 'TP'
    DP = args.data_parallel_switch and not args.no_grad_sync and len(dp_ranks) > 1
    dist = torch.distributed
    interim4 = None
    for m in range(iterations):
        collector.begin(m, warmup=warmup, verify=verify)
        # Reset the proxy gradient BEFORE whole-step timing; repeated in-place
        # SUM otherwise grows exponentially and overflows during long runs.
        tensors['allreduce_grad'].fill_(1)
        collector.synchronize()
        dist.barrier()
        collector.synchronize()
        step_start = time.perf_counter_ns()
        for i in range(args.number_of_transformer_layers):
            if ULSS:
                ulss_interim1 = torch.matmul(partial_input, attn_W_QKV.t())
                # Pack destination head shards of computed QKV into contiguous
                # first-dimension chunks: local sequence/full H -> full S/H/TP.
                S, M, H = input.shape
                input_ulss = ulss_interim1.reshape(S // TP, M, TP, H // TP).permute(2, 0, 1, 3).contiguous().reshape(S, M, H // TP)
                global_context_ulss = torch.empty_like(input_ulss)
                collector.measure('all_to_all_single', section, i, tp_ranks, input_ulss, global_context_ulss,
                                  lambda: dist.all_to_all_single(global_context_ulss, input_ulss, group=tp_group), tp_group)
                ulss_restored = torch.empty_like(input_ulss)
                collector.measure('all_to_all_single', section, i, tp_ranks, global_context_ulss, ulss_restored,
                                  lambda: dist.all_to_all_single(ulss_restored, global_context_ulss, group=tp_group), tp_group)
                ulss_interim1 = ulss_restored.reshape(TP, S // TP, M, H // TP).permute(1, 2, 0, 3).contiguous().reshape(S // TP, M, H)
                ulss_interim2 = torch.matmul(ulss_interim1, attn_WO.t())
                ulss_interim3 = torch.matmul(ulss_interim2, mat_h_4h.t())
                interim4 = torch.matmul(ulss_interim3, mat_4h_h.t())
            else:
                if SP:
                    collector.measure('all_gather_into_tensor', section, i, tp_ranks, partial_input, input,
                                      lambda: dist.all_gather_into_tensor(input, partial_input, group=tp_group), tp_group)
                interim1 = torch.matmul(input, attn_W_QKV.t())
                interim2 = torch.matmul(interim1, attn_WO.t())
                if SP:
                    collector.measure('reduce_scatter_tensor', section, i, tp_ranks, interim2, partial_interim2,
                                      lambda: dist.reduce_scatter_tensor(partial_interim2, interim2, group=tp_group), tp_group)
                    collector.measure('all_gather_into_tensor', section, i, tp_ranks, partial_interim2, interim2,
                                      lambda: dist.all_gather_into_tensor(interim2, partial_interim2, group=tp_group), tp_group)
                elif TP > 1:
                    collector.measure('all_reduce', section, i, tp_ranks, interim2, interim2,
                                      lambda: dist.all_reduce(interim2, group=tp_group), tp_group)
                interim3 = torch.matmul(interim2, mat_h_4h.t())
                interim4 = torch.matmul(interim3, mat_4h_h.t())
                if SP:
                    collector.measure('reduce_scatter_tensor', section, i, tp_ranks, interim4, partial_interim4,
                                      lambda: dist.reduce_scatter_tensor(partial_interim4, interim4, group=tp_group), tp_group)
                elif TP > 1:
                    collector.measure('all_reduce', section, i, tp_ranks, interim4, interim4,
                                      lambda: dist.all_reduce(interim4, group=tp_group), tp_group)
        if DP:
            if args.barrier:
                dist.barrier(group=dp_group)
            for k, size in enumerate(tensors['gradient_bucket_sizes']):
                allreduce_grad = tensors['allreduce_grad'][:size]
                # Reused storage is reset for every logical parameter bucket.
                allreduce_grad.fill_(1)
                collector.measure('all_reduce', 'DP_gradient_sync', k, dp_ranks, allreduce_grad, allreduce_grad,
                                  lambda: dist.all_reduce(allreduce_grad, group=dp_group), dp_group)
            if args.barrier:
                dist.barrier(group=dp_group)
        collector.synchronize()
        elapsed = time.perf_counter_ns() - step_start
        if not warmup:
            collector.records.append(dict(kind='step', section='whole_step', rank=collector.rank, iteration=m, elapsed_ns=elapsed))
        # Checks are outside BOTH communication and whole-step timing.
        collector.check_finite()
        if not torch.isfinite(interim4).all().item():
            raise ValueError('non-finite proxy compute result')
    return interim4


def prepare_output(directory):
    directory = Path(directory)
    if any((directory / name).exists() for name in ('results_summary.csv', 'metadata.json', 'RUNNING')) or list(directory.glob('raw_rank*.jsonl')):
        raise FileExistsError(f'refusing existing results in {directory}; use a fresh run directory')
    directory.mkdir(parents=True, exist_ok=True)
    (directory / 'RUNNING').write_text('Incomplete until metadata.json and results_summary.csv are published.\n')


def main():
    from mpi4py import MPI
    args = parser.parse_args()
    rank, world_size = MPI.COMM_WORLD.Get_rank(), MPI.COMM_WORLD.Get_size()
    directory = Path(args.log_directory)
    if rank == 0:
        prepare_output(directory)
    MPI.COMM_WORLD.Barrier()
    TP = validate_args(args, world_size)
    device_api = getattr(torch, args.device)
    if not device_api.is_available() or device_api.device_count() == 0:
        raise RuntimeError(f'{args.device} device unavailable')
    backend = 'xccl' if args.device == 'xpu' else 'nccl'
    available = getattr(torch.distributed, 'is_' + backend + '_available', lambda: False)
    if not available():
        raise RuntimeError(f'Native {backend.upper()} required; XPU: load frameworks/2026.1.0')
    local_comm = MPI.COMM_WORLD.Split_type(MPI.COMM_TYPE_SHARED)
    local_rank, local_size = local_comm.Get_rank(), local_comm.Get_size()
    if device_api.device_count() != 1 and local_size > device_api.device_count():
        raise RuntimeError('more local ranks than visible devices')
    visible_device = local_rank if device_api.device_count() > 1 else 0
    device_api.set_device(visible_device)
    hosts = MPI.COMM_WORLD.allgather(socket.gethostname())
    tp_groups, dp_groups = group_layout(world_size, TP, args.data_parallel_switch)
    active_groups = [r for r in tp_groups if len(r) > 1] + ([] if args.no_grad_sync else [r for r in dp_groups if len(r) > 1])
    if args.require_cross_node and (not active_groups or any(len({hosts[r] for r in group}) < 2 for group in active_groups)):
        raise ValueError('cross-node required: every active group must span hosts')
    master_addr = MPI.COMM_WORLD.bcast(hosts[0] if rank == 0 else None, root=0)
    if rank == 0:
        with socket.socket() as sock:
            sock.bind(('', 0))
            master_port = int(os.environ.get('MASTER_PORT', sock.getsockname()[1]))
    else:
        master_port = None
    master_port = MPI.COMM_WORLD.bcast(master_port, root=0)
    os.environ.update(MASTER_ADDR=master_addr, MASTER_PORT=str(master_port))
    torch.distributed.init_process_group(backend=backend, init_method='env://', world_size=world_size, rank=rank)
    def build(groups):
        selected = None
        ranks_selected = None
        for ranks in groups:
            group = torch.distributed.new_group(ranks)
            if rank in ranks:
                selected, ranks_selected = group, ranks
        return selected, ranks_selected
    # All ranks create groups in identical order, including singleton groups.
    # DP spans equal tensor-shard offsets; it must not fall back to WORLD.
    tp_group, tp_ranks = build(tp_groups)
    dp_group, dp_ranks = build(dp_groups)
    directory = Path(args.log_directory)
    directory.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(filename=str(directory / f'{args.log_file}_R{rank}_of_{world_size}.log') if args.logging else None,
                        level=logging.INFO)
    torch.manual_seed(1234 + rank)
    if args.device == 'cuda':
        torch.backends.cuda.matmul.allow_tf32 = False
    tensors = make_tensors(args, TP, f'{args.device}:{visible_device}')
    collector = Collector(rank, device_api.synchronize)
    # Separate untimed validation pass; then real warmup and measured passes.
    run_iterations(args, tensors, tp_group, dp_group, tp_ranks, dp_ranks, collector, 1, warmup=True, verify=True)
    run_iterations(args, tensors, tp_group, dp_group, tp_ranks, dp_ranks, collector, args.warmup_iterations, warmup=True)
    run_iterations(args, tensors, tp_group, dp_group, tp_ranks, dp_ranks, collector, args.iterations)
    if args.trace:
        from torch.profiler import profile, ProfilerActivity
        with profile(activities=[ProfilerActivity.CPU, getattr(ProfilerActivity, args.device.upper())], record_shapes=True) as prof:
            run_iterations(args, tensors, tp_group, dp_group, tp_ranks, dp_ranks, collector, 1, warmup=True)
        prof.export_chrome_trace(str(directory / f'{args.trace}-{rank}-of-{world_size}.json'))
    with (directory / f'raw_rank{rank}.jsonl').open('w') as f:
        for record in collector.records:
            f.write(json.dumps(record, allow_nan=False) + '\n')
    if args.save:
        import numpy as np
        np.save(directory / f'{args.log_file}_R{rank}.npy', collector.records)
    all_records = MPI.COMM_WORLD.gather(collector.records, root=0)
    rank_metadata = MPI.COMM_WORLD.gather(dict(rank=rank, host=hosts[rank], local_rank=local_rank,
                      visible_device=visible_device, device_name=device_api.get_device_name(visible_device),
                      tp_ranks=tp_ranks, dp_ranks=dp_ranks), root=0)
    if rank == 0:
        section = 'Ulysses_SP' if args.ulysses_sequence_parallel_switch else 'SP' if args.sequence_parallel_switch else 'TP'
        expected = {section: args.number_of_transformer_layers * (4 if args.sequence_parallel_switch else 2)} if TP > 1 else {}
        if len(dp_ranks) > 1 and args.data_parallel_switch and not args.no_grad_sync:
            expected['DP_gradient_sync'] = len(tensors['gradient_bucket_sizes'])
        configuration = args.configuration or f'{section.lower()}{TP}_dp{len(dp_ranks)}'
        rows = summarize([r for rs in all_records for r in rs], world_size, args.iterations, expected, configuration)
        with (directory / 'results_summary.csv').open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        metadata = dict(arguments=vars(args), torch_version=torch.__version__, backend=backend,
                        ranks=rank_metadata, TP_groups=tp_groups, DP_groups=dp_groups,
                        precision=args.precision, batch_size=1, seed='1234+rank', tf32=False,
                        tensor_shapes={k: list(v.shape) for k, v in tensors.items() if isinstance(v, torch.Tensor)},
                        parameters_per_rank=tensors['number_of_total_parameters'], gradient_bucket_sizes=tensors['gradient_bucket_sizes'],
                        validation='all active collectives verified in separate untimed pass against gathered input reference; finite outputs checked after each step',
                        expected_operations_per_rank_iteration=expected,
                        timing='perf_counter_ns: device sync before start, collective call, device sync before end; warmup excluded. Whole step includes proxy GEMMs, communication, allocations and bucket resets, excludes initial barrier/gradient reset and all validation. Section critical latency=max_rank(sum of completed communication operation latencies), not sum of operation maxima.',
                        bandwidth='decimal GB/s: sum algorithm bytes / sum critical-rank section ns. Algorithm bytes=full allreduce input, allgather output, reduce-scatter input, alltoall input; bus factors AR=2(n-1)/n, AG/RS/A2A=(n-1)/n. Normalized model traffic, NOT measured physical wire bandwidth. Whole step has no bandwidth.',
                        ulysses_scope='proxy equal-split alltoall of computed QKV output followed by inverse exchange, sequence/head packing and inverse exchange; no attention kernel',
                        source_sha256={name: hashlib.sha256((Path(__file__).parent / name).read_bytes()).hexdigest() for name in (Path(__file__).name, 'metrics.py')})
        (directory / 'metadata.json').write_text(json.dumps(metadata, indent=2, allow_nan=False) + '\n')
        (directory / 'RUNNING').unlink()
        print(f'Configuration {configuration}: {args.precision} S={args.sequence_length} H={args.hidden_dimension} M=1 layers={args.number_of_transformer_layers}; warmup={args.warmup_iterations}, timed={args.iterations}; verified')
        for row in rows:
            bw = '' if row['algorithm_GB_s'] is None else f" | algorithm {row['algorithm_GB_s']:.3f} GB/s | normalized bus {row['bus_GB_s']:.3f} GB/s"
            label = 'DP overall (proxy whole step)' if row['section'] == 'whole_step' and 'DP_gradient_sync' in expected else row['section']
            print(f"  {label}: critical-rank mean {row['latency_mean_ms']:.3f} ms (min {row['latency_min_ms']:.3f}, max {row['latency_max_ms']:.3f}){bw}")
        print(f'Results: {directory}/results_summary.csv; metadata.json; raw_rank*.jsonl', flush=True)
    torch.distributed.destroy_process_group()


if __name__ == '__main__':
    try:
        main()
    except Exception:
        logging.exception('miniapp failed; no valid summary')
        # MPI peers must not hang forever after a rank-local verification error.
        from mpi4py import MPI
        MPI.COMM_WORLD.Abort(1)
