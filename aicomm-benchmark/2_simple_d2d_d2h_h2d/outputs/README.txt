five-transfers B evidence (task_id=five-transfer-refresh). Source bundle five-transfers-20261207T231418Z-9d8d52 manifest 30fed3c7e6b67ca43380c826bc6d0413b2d82c8dd779f0b8cea20b2b323ebc5f, run unmodified.
Valid jobs: tara/12043 (Exit 0), sunspot/12486976 (Exit 0). superseded_gate_fail/: 12042 & 12486974 exit 97 at wrapper topology gate (FQDN vs short-hostname filename bug), no benchmark executed.
Per config: <sys>/<job>/<scenario>/r<N>/{cmd.txt,stdout.log,results.json} fresh empty cwd each. CSV: five_transfers_30configs.csv.
Headline: local = median of 20 timed copy_+synchronize (iters 5..24), final full buffer verified; network = destination_pipeline_s median of 20 non-warmup rows, verified each iteration; per-stage medians in stage_medians.
CPU: script-managed --source/destination-cpu-id = lowest CPU in GPU0 PCI local_cpulist (NUMA 0) excluding CPU0 -> CPU 1 on all 4 nodes; mpiexec --cpu-bind none.
Source caveat: transfer_expanded.py network summary prints stale text 'five measured iterations; two warmups excluded' while data is 20 timed/5 warmup; local stdout labels warmup iterations 0-4 'timed' but results.json times_s excludes them (20 entries).
