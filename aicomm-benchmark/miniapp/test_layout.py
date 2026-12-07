"""Local layout/launcher checks; no scheduler or accelerator required."""
import hashlib
import os
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parent


def test_evidence_hashes():
    for line in (ROOT / 'SHA256SUMS').read_text().splitlines():
        digest, relative = line.split(None, 1)
        assert hashlib.sha256((ROOT / relative).read_bytes()).hexdigest() == digest


def test_clean_machine_outputs():
    for machine in ('tara', 'sunspot'):
        assert (ROOT / machine / 'jobscripts/run.pbs').is_file()
        assert not list((ROOT / machine / 'outputs').rglob('*.log'))
        assert not list((ROOT / machine / 'logs').rglob('raw_rank*.jsonl'))
        assert len(list((ROOT / machine / 'outputs').rglob('raw_rank*.jsonl'))) == 96


def test_master_submission(tmp_path):
    # A stand-in qsub records arguments; this cannot submit a real job.
    qsub = tmp_path / 'qsub'
    qsub.write_text('#!/bin/bash\nprintf "%s\\n" "$@"\n')
    qsub.chmod(0o755)
    env = dict(os.environ, PATH=f'{tmp_path}:{os.environ["PATH"]}')
    for machine in ('tara', 'sunspot'):
        result = subprocess.run(['bash', str(ROOT / 'jobscript.sh'), machine,
                                 '-A', 'test_project'], env=env,
                                text=True, capture_output=True, check=True)
        assert result.stdout.splitlines() == ['-v', f'MINIAPP_ROOT={ROOT}',
                                              '-A', 'test_project',
                                              str(ROOT / machine / 'jobscripts/run.pbs')]
        preview = subprocess.run(['bash', str(ROOT / 'jobscript.sh'), machine,
                                  '--dry-run'], text=True, capture_output=True, check=True)
        assert 'qsub' in preview.stdout
    bad = subprocess.run(['bash', str(ROOT / 'jobscript.sh'), 'unknown'],
                         capture_output=True)
    assert bad.returncode == 2
