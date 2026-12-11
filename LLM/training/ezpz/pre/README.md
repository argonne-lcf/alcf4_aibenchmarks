# Pre-training Benchmarks (ezpz)

Status: **scaffold** — no runs recorded yet.

## Goal

Measure from-scratch training throughput through the ezpz path
(`ezpz launch` / `ezpz submit` → `ezpz.examples.fsdp_tp` or an equivalent
training script) on Aurora, Sunspot, Polaris, Sirius. This complements the
torchtitan track: same models, same metrics, different runtime — useful for
validating the launcher, the FSDP2/TP path, and cross-machine portability
rather than framework peak.

## Model matrix

`ezpz.examples.fsdp_tp` built-in presets (`--model`):

| Preset | Arch (approx) | Notes |
|---|---|---|
| `debug` | tiny | smoke only |
| `s` / `m` / `l` | ~125M / ~250M / ~500M, 2048 seq | single-node |
| `xl` | ~1.5B, seq 2048 | |
| `xxl` | ~7B (4096 dim, 32L), seq 4096 | Llama-7B-class |
| `xxxl` | ~13B (5120 dim, 40L), seq 4096 | |
| `agpt-2b` | 2048 dim, 12L, 16H/4KV, 256128 vocab, seq 8192 | matches `agpt_2b` in the torchtitan fork; A/B against it |
| `agpt-20b` | 5120 dim, 64L, 40H/8KV, 256128 vocab, seq 2048 (override to 8192 to match production) | matches `agpt_20b` |

The `agpt-*` presets exist specifically so the ezpz path can be A/B'd against
torchtitan on identical architectures. Use them at `--seq-len 8192` for
comparability with AuroraGPT production runs.

AuroraGPT-4B/10B (`5b_olmo2tok_dp12` / `10b_olmo2tok_dp12` geometry) are **not**
yet exposed as fsdp_tp presets — adding them is a prerequisite for those rows.
Muse Spark 816B-A42B is out of scope for the ezpz path (use torchtitan).

Reference architectures for cross-machine checks: Llama-3.1-8B-class (`xxl`)
and Llama-3.1-70B-class (multi-node `xxl` scaled out, or explicit dims).

## Machines and settings

| Machine | GPUs/node | Notes |
|---|---|---|
| Aurora | 12 XPU | `agpt-2b` single-node → multi-node scaling; compare vs torchtitan fork MFU |
| Sunspot | 12 XPU | 2-node validation before Aurora scale-out |
| Polaris | 4× A100 | CUDA reference; `agpt-2b` at 1–8 nodes |
| Sirius | 8× H100 | CUDA at scale; `agpt-2b`/`agpt-20b`; compare vs Polaris |

## Sweep

- Nodes: 1, 2, 4, 8, 16 (+ larger for agpt-20b)
- TP: 1, 2, 4 (TP>2 historically costly on XPU — measure, don't assume)
- Activation checkpointing on/off (`--activation-checkpoint`)
- Precision: bf16 default
- `torch.compile` on/off if exposed by the example
- `ezpz benchmark` example sweep as a regression gate before each run campaign

## Metrics

- tokens/s/GPU, aggregate tokens/s, step time, MFU (state peak-FLOPS assumption)
- peak memory per device
- launch overhead (queue → first step), time-to-first-checkpoint
- checkpoint save/load wall time and restart success (kill and resume once per config)
- loss at fixed step count (sanity, vs torchtitan reference)

## Reporting

`results/<machine>/<date>-<preset>.md` with the resolved command line, env
(`ezpz --version`, torch, driver), node list, and the metrics above. For A/B
against torchtitan, use identical global batch, seq len, and data.

## Open items

- [ ] Add `agpt-4b` / `agpt-10b` presets to `fsdp_tp` (dp12-compatible hidden dims).
- [ ] Confirm seq_len default for `agpt-20b` (2048 in the preset vs 8192 production) — benchmark at 8192.
- [ ] Decide dataset: real (OLMo-mix-1124 subset) vs. synthetic tokens for pure throughput.
- [ ] Checkpoint/restart protocol for the stability metric.
