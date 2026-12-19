# LLM Inference Benchmarks

Status: **scaffold** — new home for inference benchmarks; nothing new added yet.

The 2025 vLLM / Llama-3.1-405B benchmark (`run-fom.sh`, `infr-bench.py`,
Llama-3.1-405B TP=8×PP=10 on Aurora) moved to [`../2025/Inference/`](../2025/Inference/README.md)
and is the reference for methodology and the FOM definition. Keep it working;
add new work here rather than editing `2025/`.

## Planned matrix

| Model | Serving stack | Machines | Notes |
|---|---|---|---|
| Llama-3.1-405B-Instruct | vLLM | Aurora | existing 2025 benchmark; re-baseline on current vLLM |
| Llama-3.1-8B / 70B | vLLM | Aurora, Polaris, Sirius | CUDA vs XPU comparison |
| AuroraGPT-2B / 20B | vLLM (+ fork's export path) | Aurora, Sunspot | exercises the AuroraGPT HF export (`experiments/ezpz/eval/`) |
| Muse Spark 816B-A42B | vLLM / vendor stack | Aurora | contingent on checkpoint access; largest target |
| GPT-OSS-20B | vLLM | Aurora, Polaris, Sirius | MXFP4, single-node-ish |
| Qwen3-32B / Qwen3-235B-A22B | vLLM | Aurora, Sirius | MoE serving |

## Metrics

Throughput (output tokens/s at fixed concurrency), TTFT, TPOT/ITL, end-to-end
latency at p50/p99, max concurrency at SLO, and MFU-equivalent utilization.
Report input/output length distributions; single-point "tokens/s" claims are not
comparable across setups.

## Open items

- [ ] Decide whether the 2025 vLLM scripts are ported here (updated for current
      vLLM) or kept as-is with a pointer.
- [ ] Pick the load generator (`vllm bench serve` vs `infr-bench.py`).
- [ ] AuroraXPU vLLM wheel source for the current framework stack.
