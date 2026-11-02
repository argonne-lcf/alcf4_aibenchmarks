#!/bin/bash -l
#PBS -l select=1
#PBS -l walltime=0:60:00
#PBS -q debug
#PBS -l filesystems=flare
#PBS -A datascience


setup_environment(){
    module load frameworks

    export HTTP_PROXY="http://proxy.alcf.anl.gov:3128"
    export HTTPS_PROXY="http://proxy.alcf.anl.gov:3128"
    export http_proxy="http://proxy.alcf.anl.gov:3128"
    export https_proxy="http://proxy.alcf.anl.gov:3128"

    export ZE_FLAT_DEVICE_HIERARCHY=FLAT

    # Weights are downloaded here on first run if not already present
    export HF_HOME=${HF_HOME:-"/flare/datascience/model-weights/hub"}
    export HF_DATASETS_CACHE=$HF_HOME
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
    vllm serve $1 --port 8000 --tensor-parallel-size $2 --dtype $precision \
        --max-model-len $3 --gpu-memory-utilization $4 \
        --no-enable-prefix-caching &> $log_file &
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


# BF16 conversion of openai/gpt-oss-120b (the original ships MXFP4 weights)
export model_name=${model_name:-"unsloth/gpt-oss-120b-BF16"}
export precision="bfloat16"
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
