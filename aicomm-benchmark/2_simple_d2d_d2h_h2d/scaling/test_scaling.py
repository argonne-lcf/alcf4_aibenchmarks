import json
from pathlib import Path
import subprocess
import sys

SCRIPT = Path(__file__).with_name('summarize.py')

def test_reducer_rejects_missing_samples(tmp_path):
    record = {'kind':'d2d','epoch':5,'warmup':False,'correct':True,'bytes_per_edge':8,'aggregate_ms':1,'edges':[[0,1]]}
    raw = tmp_path/'raw.jsonl'
    raw.write_text(json.dumps(record)+'\n')
    args = [sys.executable, str(SCRIPT), str(raw), '--expected-timed', '2', '--output', str(tmp_path/'out.csv')]
    assert subprocess.run(args, capture_output=True).returncode != 0
    args[args.index('2')] = '1'
    assert subprocess.run(args, capture_output=True).returncode == 0


def test_pair_counts():
    for n in (8,16):
        assert len([(i,j) for i in range(n) for j in range(n) if i != j]) == n*(n-1)
        assert len([(i,j) for i in range(n) for j in range(n)]) == n*n
