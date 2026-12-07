import importlib.util
from pathlib import Path
import pytest


def load_metrics():
    path = Path(__file__).with_name('metrics.py')
    assert path.exists(), 'section metrics implementation is missing'
    spec = importlib.util.spec_from_file_location('metrics', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_miniapp_import_safe_and_instrumented_existing_compute():
    import ast
    source = Path(__file__).with_name('miniapp_tp_sp_dp_comm_benchmark.py').read_text()
    tree = ast.parse(source)
    assert any(isinstance(n, ast.If) and '__name__' in ast.unparse(n.test) for n in tree.body), 'miniapp must be import safe for real workload tests'
    assert 'collector.measure' in source
    assert 'warmup=True' in source
    assert 'torch.matmul' in source
    assert 'input_ulss = ulss_interim1.reshape' in source, 'Ulysses must exchange computed QKV'


def test_completed_collective_verification_and_warmup_exclusion():
    metrics = load_metrics()
    assert hasattr(metrics, 'Collector'), 'completed-communication collector is missing'
    import torch
    events = []
    class Group:
        ranks = [0, 1]
    # A device clock/collective stand-in is unavoidable on this CPU-only host.
    # Real gloo verification is covered by the separate multiprocessing test.
    collector = metrics.Collector(0, lambda: events.append('sync'))
    tensor = torch.ones(8)
    collector.begin(0, warmup=True)
    collector.measure('all_reduce', 'TP', 0, Group.ranks, tensor, tensor,
                      lambda: events.append('collective'))
    assert collector.records == []
    assert events == ['sync', 'collective', 'sync']
    collector.begin(0, warmup=False)
    collector.measure('all_reduce', 'TP', 0, Group.ranks, tensor, tensor,
                      lambda: events.append('collective'))
    assert len(collector.records) == 1
    assert collector.records[0]['input_bytes'] == 32
    assert collector.records[0]['elapsed_ns'] > 0


def test_matched_matrix_compacts_to_exactly_five_rows(tmp_path):
    metrics = load_metrics()
    assert hasattr(metrics, 'compact_matrix'), 'five-section matrix summary missing'
    import csv
    for config, section in [('tp2', 'TP'), ('sp2', 'SP'), ('ulysses2', 'Ulysses_SP'), ('dp2', 'DP_gradient_sync')]:
        directory = tmp_path / config
        directory.mkdir()
        with (directory / 'results_summary.csv').open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=['configuration', 'section', 'latency_mean_ms'])
            writer.writeheader()
            writer.writerows([dict(configuration=config, section=section, latency_mean_ms=1),
                             dict(configuration=config, section='whole_step', latency_mean_ms=2)])
    rows = metrics.compact_matrix(tmp_path)
    assert [r['section'] for r in rows] == ['TP', 'SP', 'Ulysses_SP', 'DP_gradient_sync', 'DP_overall']
    (tmp_path / 'sp2' / 'RUNNING').write_text('incomplete')
    with pytest.raises(ValueError, match='incomplete'):
        metrics.compact_matrix(tmp_path)
    (tmp_path / 'sp2' / 'RUNNING').unlink()
    (tmp_path / 'sp2' / 'results_summary.csv').unlink()
    with pytest.raises(FileNotFoundError):
        metrics.compact_matrix(tmp_path)


def test_existing_result_directory_refused_before_backend(tmp_path):
    import miniapp_tp_sp_dp_comm_benchmark as app
    (tmp_path / 'results_summary.csv').write_text('old result')
    assert hasattr(app, 'prepare_output'), 'stale-result refusal missing'
    with pytest.raises(FileExistsError):
        app.prepare_output(tmp_path)
    assert (tmp_path / 'results_summary.csv').read_text() == 'old result'


def test_topology_validation_and_exact_gradient_tail():
    metrics = load_metrics()
    assert metrics.group_layout(4, 2, True) == ([[0, 1], [2, 3]], [[0, 2], [1, 3]])
    assert metrics.group_layout(2, 2, False) == ([[0, 1]], [[0], [1]])
    assert metrics.bucket_sizes(21, 8) == [8, 8, 5]
    for world, tp in [(3, 2), (2, 0), (2, 3)]:
        with pytest.raises(ValueError):
            metrics.group_layout(world, tp, True)
    with pytest.raises(ValueError):
        metrics.bucket_sizes(21, 0)


def test_summary_max_of_rank_sums_not_sum_of_operation_maxima():
    metrics = load_metrics()
    records = []
    for rank, times in [(0, [100, 300]), (1, [200, 100])]:
        for layer, elapsed in enumerate(times):
            records.append(metrics.operation_record('all_reduce', 'TP', rank, 0, layer,
                                                    [0, 1], [8], [8], 4, elapsed))
        records.append(dict(kind='step', section='whole_step', rank=rank, iteration=0,
                            elapsed_ns=1000 + rank * 100))
    summary = metrics.summarize(records, 2, 1, {'TP': 2}, 'tp2')
    assert len(summary) == 2
    tp, step = summary
    assert tp['section'] == 'TP'
    assert tp['latency_mean_ms'] == .0004
    assert tp['algorithm_GB_s'] == pytest.approx(64 / 400)
    assert step['section'] == 'whole_step'
    assert step['latency_mean_ms'] == .0011
    assert step['algorithm_GB_s'] is None
    with pytest.raises(ValueError, match='samples'):
        metrics.summarize(records[:-1], 2, 1, {'TP': 2}, 'tp2')
    with pytest.raises(ValueError, match='positive'):
        broken = [dict(r) for r in records]
        broken[-1]['elapsed_ns'] = float('nan')
        metrics.summarize(broken, 2, 1, {'TP': 2}, 'tp2')



def test_payload_bandwidth_uses_full_tensor_and_explicit_normalization():
    metrics = load_metrics()
    for op, factor in [('all_reduce', 1.5), ('all_gather_into_tensor', .75),
                       ('reduce_scatter_tensor', .75), ('all_to_all_single', .75)]:
        record = metrics.operation_record(op, 'SP', 0, 0, 0, [0, 1, 2, 3],
                                          [16, 1, 8], [16, 1, 8], 4, 1000000)
        assert record['algorithm_bytes'] == 512
        assert record['algorithm_GB_s'] == .000512
        assert record['bus_GB_s'] == pytest.approx(.000512 * factor)
        assert record['bus_normalization_factor'] == factor
    with pytest.raises(ValueError, match='positive'):
        metrics.operation_record('all_reduce', 'TP', 0, 0, 0, [0, 1], [8], [8], 4, 0)
    with pytest.raises(ValueError, match='group'):
        metrics.operation_record('all_reduce', 'TP', 0, 0, 0, [0], [8], [8], 4, 1)
