cd $SRC || exit 90
ph VERIFY_BEFORE
grep -qx complete READY || { echo READY_BAD; exit 91; }
sha256sum MANIFEST.tsv | tee $E/manifest_sha256_before.txt | grep -q 30fed3c7e6b67ca43380c826bc6d0413b2d82c8dd779f0b8cea20b2b323ebc5f || { echo MANIFEST_MISMATCH; exit 92; }
sha256sum -c SHA256SUMS > $E/source_hashes_before.txt 2>&1 || { cat $E/source_hashes_before.txt; exit 93; }
cat $E/source_hashes_before.txt; echo python=$(command -v python); python -c "import torch,mpi4py;print('torch',torch.__version__,'mpi4py',mpi4py.__version__)" | tee $E/versions.txt
python $SRC/transfer_expanded.py --help > $E/cli_help.txt 2>&1
env | sort | grep -E '^(PATH|PYTHONPATH|LD_LIBRARY_PATH|LD_PRELOAD|ZE_|ONEAPI_|CUDA_|FI_|MPICH_|OMP_|PYTHONNOUSERSITE)=' > $E/effective_env.txt; module -t list > $E/modules.txt 2>&1
HOSTS=$(sort -u $PBS_NODEFILE | paste -sd, -); N0=${HOSTS%%,*}; N1=${HOSTS##*,}; echo "node0=$N0 node1=$N1" | tee $E/nodes.txt
[ "$N0" != "$N1" ] || { echo NEED_2_NODES; exit 95; }
ph TOPOLOGY
timeout -k 5 120 mpiexec --hosts $HOSTS -n 2 -ppn 1 --cpu-bind none bash -c 'python '$B'/node_probe.py '$BE' '$E'/topo/node_$(hostname).json; python '$B'/torch_map.py '$BE' > '$E'/topo/torch_map_$(hostname).json 2>/dev/null; '"$EXTRA_TOPO" > $E/topology_probe.log 2>&1; echo topo_rc=$? ; cat $E/topology_probe.log
S0=${N0%%.*}; S0=${S0%-hsn*}; S1=${N1%%.*}; S1=${S1%-hsn*}; echo "short node0=$S0 node1=$S1" | tee -a $E/nodes.txt
python - $E/topo $S0 $S1 $PEER > $E/topology_gate.txt 2>&1 <<'PY'
import json,sys,os
d,n0,n1,peer=sys.argv[1],sys.argv[2],sys.argv[3],int(sys.argv[4])
a=json.load(open(f"{d}/node_{n0}.json")); b=json.load(open(f"{d}/node_{n1}.json"))
key=lambda g:g.get('card_uuid_prefix',g['uuid'])
g0,gp=a['gpus'][0],a['gpus'][peer]
print("LOCAL_D2D src node0 idx0 uuid=%s bdf=%s | dst node0 idx%d uuid=%s bdf=%s"%(g0['uuid'],g0['bdf'],peer,gp['uuid'],gp['bdf']))
assert g0['bdf']!=gp['bdf'] and key(g0)!=key(gp), "local peer pair not distinct physical cards"
h0=b['gpus'][0]
print("NETWORK src %s GPU0 uuid=%s bdf=%s numa=%s cpu=%s | dst %s GPU0 uuid=%s bdf=%s numa=%s cpu=%s"%(a['host'],g0['uuid'],g0['bdf'],a['gpu0_numa'],a['chosen_cpu'],b['host'],h0['uuid'],h0['bdf'],b['gpu0_numa'],b['chosen_cpu']))
assert a['host']!=b['host'] and g0['uuid']!=h0['uuid'], "network endpoints not distinct"
assert a['chosen_cpu'] is not None and b['chosen_cpu'] is not None
print("TOPOLOGY_GATE PASS"); open(f"{d}/cpus.env","w").write(f"CPU0={a['chosen_cpu']}\nCPU1={b['chosen_cpu']}\n")
PY
G=$?; cat $E/topology_gate.txt; [ $G -eq 0 ] || { echo TOPOLOGY_GATE_FAIL; exit 97; }
. $E/topo/cpus.env; echo "CPU0=$CPU0 CPU1=$CPU1"
X=$SRC/transfer_expanded.py; RC=0
run(){ # name nranks args...
  local name=$1 np=$2; shift 2
  for R in 1 2 3; do
    W=$J/$name/r$R; mkdir -p $W; cd $W
    [ -z "$(ls -A $W)" ] || { echo DIRTY_CWD; exit 96; }
    ph "RUN $name r$R"
    if [ $np = 2 ]; then H=$HOSTS; else H=$N0; fi
    echo "mpiexec --hosts $H -n $np -ppn 1 --cpu-bind none python $X $*" > cmd.txt
    timeout -k 10 300 mpiexec --hosts $H -n $np -ppn 1 --cpu-bind none python $X "$@" > stdout.log 2>&1; r=$?
    echo "$name r$R rc=$r results_json=$([ -s results.json ] && echo yes || echo no)" | tee -a $E/run_rc.txt
    tail -3 stdout.log; [ $r -ne 0 ] && RC=1; cd $J
  done
}
run network_d2d_staged_unidirectional 2 --device $BE --source-host-id 0 --source-cpu-id $CPU0 --source-gpu-id 0 --destination-host-id 1 --destination-cpu-id $CPU1 --destination-gpu-id 0 --host-memory pinned --direction unidirectional
run network_h2h_unidirectional 2 --device $BE --source-host-id 0 --source-cpu-id $CPU0 --source-gpu-id host --destination-host-id 1 --destination-cpu-id $CPU1 --destination-gpu-id host --host-memory pinned --direction unidirectional
run local0_h2d_unidirectional 1 --device $BE --source-host-id 0 --source-cpu-id $CPU0 --source-gpu-id host --destination-host-id 0 --destination-gpu-id 0 --host-memory pinned --direction unidirectional
run local0_d2h_unidirectional 1 --device $BE --source-host-id 0 --source-cpu-id $CPU0 --source-gpu-id 0 --destination-host-id 0 --destination-gpu-id host --host-memory pinned --direction unidirectional
run local0_d2d_peer01_unidirectional 1 --device $BE --source-host-id 0 --source-cpu-id $CPU0 --source-gpu-id 0 --destination-host-id 0 --destination-gpu-id $PEER --host-memory pinned --direction unidirectional
ph VERIFY_AFTER; cd $SRC
sha256sum MANIFEST.tsv > $E/manifest_sha256_after.txt; sha256sum -c SHA256SUMS > $E/source_hashes_after.txt 2>&1 || RC=93
cat $E/manifest_sha256_after.txt $E/source_hashes_after.txt
ph END rc=$RC; exit $RC
