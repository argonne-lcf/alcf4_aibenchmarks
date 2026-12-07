"""Real two-rank CPU/Gloo functional checks, not accelerator performance claims."""
import importlib.util
from pathlib import Path
import sys
import pytest

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))


def worker(rank, rendezvous, output):
    import torch
    import torch.distributed as dist
    import miniapp_tp_sp_dp_comm_benchmark as app
    from metrics import Collector, summarize
    dist.init_process_group('gloo', init_method=rendezvous, rank=rank, world_size=2)
    # Fail-closed validation checks use the same importable CLI as real runs.
    bad_args = app.parser.parse_args(['-s', '15', '-tp_degree', '2'])
    with pytest.raises(ValueError, match='divisible'):
        app.validate_args(bad_args, 2)
    assert app.parser.parse_args(['-dp_switch', 'False']).data_parallel_switch is False
    from metrics import verify_collective
    source = torch.ones(8) * (rank + 1)
    with pytest.raises(ValueError, match='verification'):
        verify_collective('all_reduce', source, torch.zeros(8), None, [0, 1], rank)
    for mode in ['TP', 'SP', 'Ulysses_SP', 'DP', 'disabled_DP']:
        args = app.parser.parse_args(['-s', '16', '-d', '8', '-n_layers', '2',
                                      '-bucket', '137', '-it', '2', '-wit', '1'])
        args.tensor_parallel_degree = 1 if mode in ('DP', 'disabled_DP') else 2
        args.data_parallel_switch = mode != 'disabled_DP'
        args.sequence_parallel_switch = mode == 'SP'
        args.ulysses_sequence_parallel_switch = mode == 'Ulysses_SP'
        TP = args.tensor_parallel_degree
        tp_group = dist.new_group([0, 1]) if TP == 2 else None
        dp_group = dist.new_group([0, 1]) if TP == 1 else None
        collector = Collector(rank, lambda: None)
        tensors = app.make_tensors(args, TP, 'cpu')
        assert app.run_iterations(args, tensors, tp_group, dp_group,
                           [0, 1] if TP == 2 else [rank],
                           [0, 1] if TP == 1 else [rank], collector, 0, warmup=True) is None
        app.run_iterations(args, tensors, tp_group, dp_group,
                           [0, 1] if TP == 2 else [rank],
                           [0, 1] if TP == 1 else [rank], collector,
                           1, warmup=True, verify=True)
        assert not collector.records
        app.run_iterations(args, tensors, tp_group, dp_group,
                           [0, 1] if TP == 2 else [rank],
                           [0, 1] if TP == 1 else [rank], collector, 1, warmup=True)
        app.run_iterations(args, tensors, tp_group, dp_group,
                           [0, 1] if TP == 2 else [rank],
                           [0, 1] if TP == 1 else [rank], collector, 2)
        assert all(r['elapsed_ns'] > 0 for r in collector.records)
        if mode == 'Ulysses_SP':
            first = collector.records[0]
            assert first['input_shape'] == [16, 1, 4], 'Ulysses must exchange sequence/head-transposed computed QKV'
        if mode == 'DP':
            assert sum(r['input_bytes'] for r in collector.records if r['iteration'] == 0 and r['kind'] == 'communication') == tensors['number_of_total_parameters'] * 4
        records = [None, None]
        dist.all_gather_object(records, collector.records)
        expected = {mode if TP == 2 else 'DP_gradient_sync':
                    (8 if mode == 'SP' else 4) if TP == 2 else len(tensors['gradient_bucket_sizes'])}
        if mode == 'disabled_DP':
            expected = {}
        summary = summarize([r for rs in records for r in rs], 2, 2, expected, mode)
        if rank == 0:
            import json
            with open(output, 'a') as f:
                f.write(json.dumps(summary) + '\n')
    dist.destroy_process_group()


def test_existing_proxy_workload_real_two_rank_gloo(tmp_path):
    source = (ROOT / 'miniapp_tp_sp_dp_comm_benchmark.py').read_text()
    assert 'def run_iterations(' in source, 'testable instrumented workload missing'
    import torch.multiprocessing as mp
    mp.spawn(worker, args=('file://' + str(tmp_path / 'rdzv'), str(tmp_path / 'results.jsonl')),
             nprocs=2, join=True)
    assert len((tmp_path / 'results.jsonl').read_text().splitlines()) == 5
