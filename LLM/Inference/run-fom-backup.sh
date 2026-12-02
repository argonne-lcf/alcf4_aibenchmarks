#!/bin/bash -l
#PBS -l select=1
#PBS -l walltime=0:60:00
#PBS -q debug
#PBS -l filesystems=flare
#PBS -A datascience

# BACKUP: original single-node script that measures the FOM with
# infr-bench.py. Kept for reference only; use run_fom.sh for FOM runs.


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
    # Keep traffic to the local vLLM server off the proxy, otherwise the
    # benchmark client's requests to localhost get 503s from the proxy.
    export NO_PROXY="localhost,127.0.0.1,::1"
    export no_proxy="$NO_PROXY"

    export ZE_FLAT_DEVICE_HIERARCHY=FLAT

    # Pre-downloaded shared weights. This directory is itself a hub cache
    # (models--org--name/...), so point HF_HUB_CACHE at it directly. Setting
    # HF_HOME to it instead makes HF look in .../hub/hub and re-download.
    export HF_HUB_CACHE=${HF_HUB_CACHE:-"/flare/datasets/model-weights/hub"}
    # Fail fast instead of silently downloading the model if it is missing.
    export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1}
    export TMPDIR="/tmp"

    if ! python -c "import vllm" &> /dev/null; then
        echo "Error: vllm not importable from $(which python). Check 'module load frameworks'."
        exit 1
    fi
    echo "Using vLLM $(python -c 'import vllm; print(vllm.__version__)')"
}

start_vllm_serve(){
    echo "Starting vLLM Serve..."
    log_file="vllm-serve.log"
    rm -f $log_file

    # Prefix caching is disabled because the benchmark repeats the same prompt,
    # which would otherwise skip the prefill phase after the first iteration.
    # enforce_eager=1 skips torch.compile / graph capture (debug only).
    local eager_arg=""
    [[ "$enforce_eager" == 1 ]] && eager_arg="--enforce-eager"
    echo "enforce_eager=$enforce_eager"
    vllm serve $1 --port 8000 --tensor-parallel-size $2 --dtype $dtype \
        --max-model-len $3 --gpu-memory-utilization $4 \
        --no-enable-prefix-caching $eager_arg &> $log_file &
    vllm_pid=$!

    until curl -sf http://localhost:8000/health > /dev/null; do
        if ! kill -0 $vllm_pid 2> /dev/null; then
            echo "vLLM serve exited unexpectedly:"
            tail -50 $log_file
            exit 1
        fi
        tail -5 $log_file
        echo "Checking if vLLM has started..."
        sleep 10
    done
    echo "vLLM Serving Successfully model: $1"
}


# Original gpt-oss-120b checkpoint (MXFP4 MoE weights), from the shared cache
export model_name=${model_name:-"openai/gpt-oss-120b"}
# Activation / non-quantized weight dtype passed to vLLM (--dtype).
export dtype="bfloat16"
# Precision label recorded with the results: MXFP4 MoE expert weights, BF16
# attention, router, embeddings, LM head and activations.
export precision="mxfp4+bf16"
# 1 (default) = --enforce-eager (no torch.compile or graph capture). Works around
# a worker segfault at startup in the compiled path. Set enforce_eager=0 to compile.
enforce_eager=${enforce_eager:-1}
export tp_size=8
export context_length=32768

cd ${PBS_O_WORKDIR:-$(dirname $0)}

setup_environment
start_vllm_serve $model_name $tp_size $context_length 0.9

# Run the benchmark
python infr-bench.py --input-length 8192 --output-length 8192 --batch-size 1
python infr-bench.py --input-length 8192 --output-length 1 --batch-size 1
python infr-bench.py --input-length 512 --output-length 8192 --batch-size 1

kill $vllm_pid
