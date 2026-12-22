#!/bin/bash -l
#PBS -l select=1
#PBS -l walltime=8:00:00
#PBS -q capacity
#PBS -l filesystems=flare
#PBS -A datascience

# LLM inference FOM benchmark on Aurora: gpt-oss-120b served with vLLM and
# measured with `vllm bench serve`. This is the single entry point for 1 node
# or many nodes, with one or several vLLM servers per node.
#
#   qsub run_fom.sh                                     # 1 node, 1 x TP=8, full sweep
#   tp_size=4 qsub -v tp_size run_fom.sh                # 1 node, 3 x TP=4
#   preset=sanity qsub -q debug -l walltime=1:00:00 -v preset run_fom.sh
#   qsub -q prod -l select=256 -l walltime=6:00:00 run_fom.sh
#   python make_fom_table.py results-fom                # README FOM table
#
# Layout: one or more independent vLLM servers per node, scaled out side by
# side. Each server has its own `vllm bench serve` client on the same node, so
# there is no traffic between servers. The FOM of a run is the total work of
# all requests on all servers over the wall-clock time of the slowest one.
#
# Servers start once and stay up for the whole sweep: for each concurrency in
# $concurrencies, every input:output scenario in $scenarios is run with
# 4 x concurrency prompts per server. Defaults are the README scenarios
# (8192:8192 8192:1 512:8192) at concurrency 1, 8 and 32.
#
# preset=sanity is a quick check (fits the debug queue's 1 h): scenarios
# 1024:256 and 1024:1 at concurrency 2, context_length 4096. Any variable set
# explicitly still overrides the preset.
#
# Servers per node: an Aurora node has 12 tiles, and by default
# instances_per_node = 12 / tp_size, each on its own tiles (ZE_AFFINITY_MASK),
# port (8000 + local rank) and CPU cores. TP=8 gives 1 server per node, TP=4
# gives 3, TP=1 gives 12. concurrencies are per server.
#
# Override any default with env vars passed through qsub -v, e.g.
#   concurrencies="8 32" scenarios="8192:1" qsub -v concurrencies,scenarios run_fom.sh
# Main variables: model_name, tp_size, instances_per_node, concurrencies,
# scenarios, context_length, enforce_eager, cpu_bind, server_timeout, preset.
#
# Servers that do not become healthy are left out, and the run is labelled
# with the number of nodes that actually took part (n<N> in run_tag). A server
# that fails during a run is left out of that run's summary.
#
# Each job writes everything (server logs and one directory per run) under
# results-fom/job_<PBS job id>/; nothing is deleted.
#
# The script runs in four roles: the driver (PBS head node), and `serve`,
# `wait` and `client`, which the driver starts on the nodes with mpiexec.


setup_environment(){

    module use /soft/modulefiles
    module load frameworks

    # The module runs `conda activate` (sets CONDA_PREFIX) but Lmod then
    # prepends miniforge3/bin to PATH, so `python` resolves to the miniforge
    # base without vllm. Put the activated frameworks env first again.
    if [[ -n "$CONDA_PREFIX" && -x "$CONDA_PREFIX/bin/python" ]]; then
        export PATH="$CONDA_PREFIX/bin:$PATH"
    fi

    export HTTP_PROXY="http://proxy.alcf.anl.gov:3128"
    export HTTPS_PROXY="http://proxy.alcf.anl.gov:3128"
    export http_proxy="http://proxy.alcf.anl.gov:3128"
    export https_proxy="http://proxy.alcf.anl.gov:3128"
    # Keep traffic to the local vLLM server off the proxy; `vllm bench serve`
    # honors these env vars and otherwise gets 503s from the proxy.
    export NO_PROXY="localhost,127.0.0.1,::1"
    export no_proxy="$NO_PROXY"

    export ZE_FLAT_DEVICE_HIERARCHY=FLAT

    # Pre-downloaded shared weights. This directory is itself a hub cache
    # (models--org--name/...), so point HF_HUB_CACHE at it directly. Setting
    # HF_HOME to it instead makes HF look in .../hub/hub and re-download.
    export HF_HUB_CACHE=${HF_HUB_CACHE:-"/flare/datasets/model-weights/hub"}
    # Fail fast instead of silently downloading ~65 GB if the model is missing.
    export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1}
    export TMPDIR="/tmp"

    if ! python -c "import vllm" &> /dev/null; then
        echo "Error: vllm not importable from $(which python) on $(hostname). Check 'module load frameworks'."
        exit 1
    fi
}

instance_env(){
    # Per-rank settings for the serve, wait and client roles. mpiexec starts
    # instances_per_node ranks per node; local rank i gets tiles
    # i*tp_size .. i*tp_size+tp_size-1 and port 8000+i.
    host=$(hostname -s)
    local_rank=${PALS_LOCAL_RANKID:-0}
    port=$(( 8000 + local_rank ))
    # Instance name used for logs, health markers and results. With one
    # instance per node it is just the host, as before.
    if (( instances_per_node > 1 )); then
        inst=${host}_r${local_rank}
    else
        inst=$host
    fi
    local first=$(( local_rank * tp_size ))
    export ZE_AFFINITY_MASK=$(seq -s, $first $(( first + tp_size - 1 )))
    # Separate internal ports per instance so servers on one node do not race
    # for the same free port during distributed init.
    export VLLM_PORT=$(( 29500 + local_rank * 100 ))
}

instance_cores(){
    # CPU cores for instance $1: 8 cores per tile, tiles 0-5 on socket 0
    # (cores 1-48) and tiles 6-11 on socket 1 (cores 53-100). Cores 0 and 52
    # are left to the OS. Prints ranges like "33-48,53-68".
    local first=$(( $1 * tp_size )) out="" s="" e="" t ts
    for (( t = first; t < first + tp_size; t++ )); do
        ts=$(( (t < 6 ? 1 : 53) + (t % 6) * 8 ))
        if [[ -n $e ]] && (( ts == e + 1 )); then
            e=$(( ts + 7 ))
        else
            [[ -n $s ]] && out+="${out:+,}$s-$e"
            s=$ts; e=$(( ts + 7 ))
        fi
    done
    echo "${out:+$out,}$s-$e"
}

serve_role(){
    # Runs once per instance: one vLLM server on its tiles. SIGTERM from the
    # driver's mpiexec is forwarded to the server so that killing it stops all
    # servers. This rank always exits 0: mpiexec kills every rank on every node
    # as soon as one rank exits non-zero, so one server that fails to start
    # (e.g. a tile with memory already in use) would otherwise take down the
    # whole job. A failed server instead leaves a marker in $failed_dir and is
    # left out like any other unhealthy server.
    setup_environment
    instance_env
    local log_file="$job_log_dir/vllm-serve_$inst.log"

    # Prefix caching is disabled so that every request goes through prefill.
    # Eager mode skips torch.compile / graph capture (see enforce_eager below).
    local eager_arg=""
    [[ "$enforce_eager" == 1 ]] && eager_arg="--enforce-eager"
    # Record which CPUs this node's server may use (see cpu_bind below).
    echo "$(date '+%F %T') $inst port=$port ZE_AFFINITY_MASK=$ZE_AFFINITY_MASK cpu_bind=$cpu_bind affinity: $(taskset -pc $$ | sed 's/.*: //') ($(nproc) CPUs)" > $log_file
    vllm serve $model_name --port $port --tensor-parallel-size $tp_size --dtype $dtype \
        --max-model-len $context_length --gpu-memory-utilization 0.9 \
        --no-enable-prefix-caching $eager_arg &>> $log_file &
    local vllm_pid=$!
    stopping=0
    trap 'stopping=1; kill $vllm_pid 2> /dev/null' TERM INT
    wait $vllm_pid
    local rc=$?
    if (( stopping == 0 )); then
        echo "$(date '+%F %T') $inst: vllm serve exited with $rc" >> $log_file
        touch "$failed_dir/$inst"
    fi
    exit 0
}

wait_role(){
    # Runs once per instance, after the servers start: wait for the local
    # server and record this instance as healthy. Does not need vllm in the
    # environment, only curl. Always exits 0 (see serve_role): the driver
    # uses the healthy markers, not the exit code.
    instance_env
    local waited=0
    until curl -sf http://localhost:$port/health > /dev/null; do
        if [[ -e $failed_dir/$inst ]]; then
            echo "[$inst] vLLM server exited during startup:"
            tail -5 "$job_log_dir/vllm-serve_$inst.log"
            exit 0
        fi
        if (( waited >= server_timeout )); then
            echo "[$inst] vLLM server not healthy after ${server_timeout}s:"
            tail -20 "$job_log_dir/vllm-serve_$inst.log"
            exit 0
        fi
        sleep 10
        waited=$((waited + 10))
    done
    echo "[$inst] vLLM server ready after ~${waited}s"
    touch "$healthy_dir/$inst"
}

client_role(){
    # Runs once per instance on every healthy node for each run: check the
    # local server, wait for all instances, then benchmark the local server.
    setup_environment
    instance_env

    if ! curl -sf http://localhost:$port/health > /dev/null; then
        echo "[$inst] vLLM server is down; skipping $run_tag"
        tail -20 "$job_log_dir/vllm-serve_$inst.log"
        touch "$ready_dir/$inst.fail"
        # Exit 0 so mpiexec does not kill the other clients (see serve_role).
        exit 0
    fi

    # Barrier on the shared file system so all instances start the benchmark
    # together; otherwise faster ones finish early and the aggregate FOM
    # undercounts concurrent work. Instances whose server is down count as arrived.
    touch "$ready_dir/$inst"
    local waited=0
    until (( $(ls "$ready_dir" | wc -l) >= num_instances )); do
        if (( waited >= barrier_timeout )); then
            echo "[$inst] only $(ls "$ready_dir" | wc -l) of $num_instances instances reached the barrier; starting anyway"
            break
        fi
        sleep 1
        waited=$((waited + 1))
    done

    # Fixed lengths (range ratio 0) and ignore_eos so every request has exactly
    # input_len input and output_len output tokens. The completions endpoint
    # sends the prompt as-is, without the chat template.
    vllm bench serve --model $model_name --port $port \
        --endpoint /v1/completions \
        --dataset-name random --random-input-len $input_len --random-output-len $output_len \
        --random-range-ratio 0.0 --ignore-eos \
        --num-prompts $num_prompts --max-concurrency $concurrency --num-warmups 1 \
        --percentile-metrics ttft,tpot,itl,e2el --metric-percentiles 50,90,99 \
        --save-result --result-dir $run_dir \
        --result-filename ${run_tag}_${inst}.json \
        --metadata precision=$precision tp=$tp_size context_length=$context_length \
            enforce_eager=$enforce_eager host=$host instance=$inst num_nodes=$num_nodes \
            instances_per_node=$instances_per_node run_tag=$run_tag \
        > "$run_dir/logs/bench_$inst.log" 2>&1
    local rc=$?
    echo "[$inst] vllm bench serve exited with $rc"
    # Exit 0 so mpiexec does not kill the other clients; the driver finds
    # failed clients from their logs.
    exit 0
}

summarize(){
    # Summarize one run: one row per instance, plus an aggregate row. The
    # aggregate FOM is the sum of the work done by every instance over the
    # longest instance's duration, with b = total completed requests.
    python - $run_dir $run_tag $num_instances $tp_size $instances_per_node <<'EOF'
import csv, glob, importlib.util, json, os, sys

spec = importlib.util.spec_from_file_location("infr_bench", "infr-bench.py")
infr_bench = importlib.util.module_from_spec(spec)
spec.loader.exec_module(infr_bench)

run_dir, run_tag = sys.argv[1], sys.argv[2]
instances_expected, tp, ipn = int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
hosts = set()
rows = []
total_work = total_n = total_failed = total_tokens = total_out_tokens = 0
max_duration = 0.0
for path in sorted(glob.glob(os.path.join(run_dir, f"{run_tag}_*.json"))):
    # A client killed mid-write (e.g. when mpiexec exits) can leave an empty
    # or truncated file; skip it rather than losing the whole run.
    try:
        r = json.load(open(path))
    except (json.JSONDecodeError, OSError) as e:
        print(f"[{run_tag}] WARNING: skipping unreadable {os.path.basename(path)}: {e}")
        continue
    n = r["completed"]
    if n == 0:
        continue
    t_in = r["total_input_tokens"] / n
    t_out = r["total_output_tokens"] / n
    # compute_fom with latency 1 returns the total work C_prefill + C_decode.
    work = infr_bench.compute_fom(t_in, t_out, 1.0, b=n)
    total_work += work
    total_n += n
    total_failed += r.get("failed") or 0
    total_tokens += r["total_input_tokens"] + r["total_output_tokens"]
    total_out_tokens += r["total_output_tokens"]
    max_duration = max(max_duration, r["duration"])
    hosts.add(r.get("host"))
    rows.append({
        "run_tag": run_tag,
        "scope": r.get("instance") or r.get("host"),
        "num_nodes": 1,
        "nodes_expected": 1,
        "instances_per_node": 1,
        "tiles": tp,
        "precision": r.get("precision"),
        "enforce_eager": r.get("enforce_eager"),
        "input_length": round(t_in),
        "output_length": round(t_out),
        "max_concurrency_per_node": r.get("max_concurrency"),
        "completed": n,
        "failed": r.get("failed"),
        "duration_s": r["duration"],
        "mean_e2el_ms": r.get("mean_e2el_ms"),
        "mean_ttft_ms": r.get("mean_ttft_ms"),
        "p99_ttft_ms": r.get("p99_ttft_ms"),
        "mean_tpot_ms": r.get("mean_tpot_ms"),
        "p99_tpot_ms": r.get("p99_tpot_ms"),
        "total_token_throughput": r["total_token_throughput"],
        "output_throughput": r["output_throughput"],
        "FOM": work / r["duration"],
        "FOM_per_node": work / r["duration"],
    })

if not rows:
    sys.exit(f"[{run_tag}] FAILED: no completed requests in {run_dir}")

num_instances = len(rows)
num_nodes = len(hosts)
if num_instances != instances_expected:
    print(f"[{run_tag}] WARNING: results from {num_instances} of {instances_expected} instances; "
          f"aggregate uses the {num_instances} that completed")

fom = total_work / max_duration
rows.append({
    "run_tag": run_tag,
    "scope": "aggregate",
    "num_nodes": num_nodes,
    "nodes_expected": instances_expected // ipn,
    "instances_per_node": ipn,
    # Tiles allocated to the run, so make_fom_table.py's tiles // num_nodes
    # gives the tiles used per node.
    "tiles": num_nodes * ipn * tp,
    "precision": rows[0]["precision"],
    "enforce_eager": rows[0]["enforce_eager"],
    "input_length": rows[0]["input_length"],
    "output_length": rows[0]["output_length"],
    # Total per node, so make_fom_table.py's per-node x nodes is the total.
    "max_concurrency_per_node": rows[0]["max_concurrency_per_node"] * ipn,
    "completed": total_n,
    "failed": total_failed,
    "duration_s": max_duration,
    "mean_e2el_ms": sum(r["mean_e2el_ms"] * r["completed"] for r in rows) / total_n,
    "mean_ttft_ms": sum(r["mean_ttft_ms"] * r["completed"] for r in rows) / total_n,
    "p99_ttft_ms": max(r["p99_ttft_ms"] or 0 for r in rows),
    "mean_tpot_ms": sum(r["mean_tpot_ms"] * r["completed"] for r in rows) / total_n,
    "p99_tpot_ms": max(r["p99_tpot_ms"] or 0 for r in rows),
    "total_token_throughput": total_tokens / max_duration,
    "output_throughput": total_out_tokens / max_duration,
    "FOM": fom,
    "FOM_per_node": fom / num_nodes,
})

out = os.path.join(run_dir, f"summary_{run_tag}.csv")
with open(out, "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    writer.writeheader()
    writer.writerows(rows)
print(f"[{run_tag}] Aggregate FOM on {num_nodes} node(s), {num_instances} instance(s): {fom:.4e} FLOP/s "
      f"({fom / num_nodes:.4e} per node), duration {max_duration:.1f} s -> {out}")
EOF
}

run_one(){
    # $1 input length, $2 output length, $3 max concurrency per node.
    # Four full rounds of requests per server.
    export input_len=$1 output_len=$2 concurrency=$3
    export num_prompts=$(( $3 * 4 ))
    # _i<N> marks N instances per node; left out for 1 to keep the old names.
    local inst_tag=""
    (( instances_per_node > 1 )) && inst_tag="_i${instances_per_node}"
    export run_tag="n${num_nodes}_tp${tp_size}${inst_tag}_isl${input_len}_osl${output_len}_c${concurrency}_p${num_prompts}"
    # Inside the job's own directory, so earlier jobs' results are never
    # overwritten or mixed into this run's summary.
    export run_dir=$job_log_dir/$run_tag
    export ready_dir=$run_dir/.ready

    echo "=== $(date '+%F %T') $run_tag: input=$1 output=$2 concurrency=$3 prompts=$num_prompts per instance ==="
    mkdir -p $run_dir/logs $ready_dir

    mpiexec -n $num_instances --ppn $instances_per_node --cpu-bind $cpu_bind \
        --hostfile $healthy_hosts bash $script client
    local rc=$?
    # Clients always exit 0, so a non-zero rc means mpiexec itself failed
    # (e.g. a node did not launch). Failed clients show up as .fail markers
    # or as bench logs without a result.
    local bad_logs=$(grep -L "Serving Benchmark Result" $run_dir/logs/bench_*.log 2> /dev/null)
    if (( rc != 0 )) || compgen -G "$ready_dir/*.fail" > /dev/null || [[ -n $bad_logs ]]; then
        echo "[$run_tag] WARNING: mpiexec exited with $rc. Failed instances:"
        for f in $ready_dir/*.fail; do [[ -e $f ]] && echo "  server down: $(basename $f .fail)"; done
        for f in $bad_logs; do
            echo "--- $f"; tail -5 $f
        done
    fi
    if summarize; then
        completed_runs+=("$run_tag")
    else
        failed_runs+=("$run_tag")
    fi
}


# Presets only fill in variables that were not set explicitly.
case "${preset:-full}" in
    full) ;;
    sanity)
        scenarios=${scenarios:-"1024:256 1024:1"}
        concurrencies=${concurrencies:-2}
        context_length=${context_length:-4096}
        server_timeout=${server_timeout:-1800}
        ;;
    *) echo "Error: unknown preset '$preset' (use full or sanity)"; exit 1 ;;
esac
export preset=${preset:-full}

# Original gpt-oss-120b checkpoint (MXFP4 MoE weights), from the shared cache
export model_name=${model_name:-"openai/gpt-oss-120b"}
# Activation / non-quantized weight dtype passed to vLLM (--dtype).
export dtype="bfloat16"
# Precision label recorded with the results: MXFP4 MoE expert weights, BF16
# attention, router, embeddings, LM head and activations.
export precision="mxfp4+bf16"
export tp_size=${tp_size:-8}
# vLLM servers per node, each on its own tp_size tiles. Default: as many as
# fit on the node's 12 tiles (TP=8 -> 1, TP=4 -> 3, TP=2 -> 6, TP=1 -> 12).
tiles_per_node=12
export instances_per_node=${instances_per_node:-$(( tiles_per_node / tp_size ))}
export context_length=${context_length:-32768}
# 1 (default) = --enforce-eager (no torch.compile or graph capture). Works around
# a worker segfault at startup in the compiled path. Set enforce_eager=0 to compile.
export enforce_eager=${enforce_eager:-1}
# CPU binding for the mpiexec that starts the servers and clients. With the
# mpiexec default, the vLLM server on each node ran ~12x slower per output token
# (~560 ms) than when started directly (~45 ms), which looks like all of vLLM
# being pinned to one core. With one instance per node, "none" lets vLLM use
# every CPU on the node. With several, each instance gets the cores next to its
# tiles (8 per tile, see instance_cores), e.g. for 3 x TP=4:
#   list:1-32:33-48,53-68:69-100
if [[ -z "$cpu_bind" ]]; then
    if (( instances_per_node > 1 )); then
        cpu_bind="list"
        for (( i = 0; i < instances_per_node; i++ )); do
            cpu_bind+=":$(instance_cores $i)"
        done
    else
        cpu_bind=none
    fi
fi
export cpu_bind
# Concurrency levels to sweep, per instance (per node when 1 instance/node).
concurrencies=${concurrencies:-"1 8 32"}
# input:output lengths per run, in README order.
scenarios=${scenarios:-"8192:8192 8192:1 512:8192"}
# Seconds to wait for each server to become healthy. Hundreds of nodes read
# the ~61 GB checkpoint from Lustre at once, so allow longer than on 8 nodes.
export server_timeout=${server_timeout:-3600}
# Seconds the per-run barrier waits for stragglers before starting anyway.
export barrier_timeout=${barrier_timeout:-300}

cd ${PBS_O_WORKDIR:-$(dirname $0)}
base_dir=$PWD/${results_dir:-results-fom}
# Under PBS $0 is a spooled copy, so the roles re-run the script by name.
script=$PWD/run_fom.sh

case "$1" in
    serve) serve_role; exit ;;
    wait) wait_role; exit ;;
    client) client_role; exit ;;
esac

# ---- Driver (PBS head node) ----
if [[ -z "$PBS_NODEFILE" ]]; then
    echo "Error: PBS_NODEFILE not set; submit with qsub."
    exit 1
fi
if (( instances_per_node < 1 || instances_per_node * tp_size > tiles_per_node )); then
    echo "Error: instances_per_node=$instances_per_node x tp_size=$tp_size does not fit on $tiles_per_node tiles"
    exit 1
fi
for s in $scenarios; do
    if (( ${s%%:*} + ${s##*:} > context_length )); then
        echo "Error: scenario $s (input:output) exceeds context_length ($context_length)"
        exit 1
    fi
done

export num_alloc=$(sort -u $PBS_NODEFILE | wc -l)
job_id=${PBS_JOBID%%.*}
export job_log_dir=$base_dir/job_${job_id}
export healthy_dir=$job_log_dir/.healthy
export failed_dir=$job_log_dir/.serve_failed
export healthy_hosts=$job_log_dir/healthy_hosts.txt
mkdir -p $job_log_dir $healthy_dir $failed_dir

setup_environment
echo "Job $job_id, logs in $job_log_dir"
echo "Using vLLM $(python -c 'import vllm; print(vllm.__version__)')"
echo "Preset: $preset. Allocated nodes: $num_alloc, $instances_per_node instance(s) per node x TP=$tp_size, context_length=$context_length, enforce_eager=$enforce_eager, cpu_bind=$cpu_bind"
echo "Per-instance concurrencies: $concurrencies"
echo "Scenarios (input:output): $scenarios"

echo "$(date '+%F %T') Starting $instances_per_node vLLM server(s) per node..."
mpiexec -n $(( num_alloc * instances_per_node )) --ppn $instances_per_node \
    --cpu-bind $cpu_bind bash $script serve &
serve_pid=$!
cleanup(){
    kill $serve_pid 2> /dev/null
    # Make sure no server outlives the job step on any node.
    mpiexec -n $num_alloc --ppn 1 pkill -f "vllm serve" 2> /dev/null || true
}
trap cleanup EXIT

echo "$(date '+%F %T') Waiting for servers (timeout ${server_timeout}s)..."
mpiexec -n $(( num_alloc * instances_per_node )) --ppn $instances_per_node \
    bash $script wait > $job_log_dir/wait.log 2>&1
grep -v "ready after" $job_log_dir/wait.log | tail -40

# Hostnames in the node file are FQDNs; healthy markers use the short name
# (plus _r<rank> with several instances). A node takes part if any of its
# instances is healthy; clients of its unhealthy instances skip the run.
: > $healthy_hosts
for h in $(sort -u $PBS_NODEFILE); do
    s=${h%%.*}
    if [[ -e $healthy_dir/$s ]] || compgen -G "$healthy_dir/${s}_r*" > /dev/null; then
        echo $h >> $healthy_hosts
    fi
done
export num_nodes=$(wc -l < $healthy_hosts)
export num_instances=$(( num_nodes * instances_per_node ))
echo "$(date '+%F %T') Healthy servers: $(ls $healthy_dir | wc -l) of $(( num_alloc * instances_per_node )), on $num_nodes of $num_alloc nodes ($(ls $failed_dir | wc -l) exited during startup)"
if (( num_nodes == 0 )); then
    echo "FAILED: no vLLM server became healthy. Server logs in $job_log_dir"
    exit 1
fi

completed_runs=()
failed_runs=()
for c in $concurrencies; do
    for s in $scenarios; do
        run_one ${s%%:*} ${s##*:} $c
    done
done

cleanup
trap - EXIT

echo "$(date '+%F %T') Done. ${#completed_runs[@]} run(s) summarized, ${#failed_runs[@]} failed."
for t in "${failed_runs[@]}"; do echo "  failed: $t"; done
python make_fom_table.py $(for t in "${completed_runs[@]}"; do echo $job_log_dir/$t; done) || true
(( ${#failed_runs[@]} == 0 ))
