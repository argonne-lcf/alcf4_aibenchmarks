# Figure of Merit — Definition

> Full derivation: [`LLM_Inference_FOM.pdf`](../LLM_Inference_FOM.pdf) §4–5. Implementation: [`infr-bench.py`](../infr-bench.py) `compute_fom()`, reused by [`run_fom.sh`](../run_fom.sh) for `summary_*.csv`.

## Concept

Inference has two phases with different bottlenecks: **prefill** (compute-bound) and **decode** (memory-bandwidth-bound). FOM reports total model FLOPs over end-to-end wall time:

```math
FOM = \frac{C_{prefill} + C_{decode}}{L}
```

`b` = number of completed requests, `L` = wall-clock duration of the slowest server (aggregate FOM = `total_work / max_duration`).

## MoE active parameters

For `gpt-oss-120b` only the routed experts do work per token. Per-layer active weights:

```math
P_{a} = d (2 d_{attn} + 2 d_{kv}) + d E + 3 A d d_{ff}
```

## Prefill and decode complexities

Half the 36 layers use full attention, half use 128-token sliding window:

```math
C_{prefill} = b \left[ 2 N P_{a} T_{in} + 2 N_{f} d_{attn} T_{in}^2 + 4 N_{s} d_{attn} w T_{in} \right]
```

```math
C_{decode} = b \left[ 2 N P_{a} T_{out} + 4 N_{f} d_{attn} \left( T_{in} T_{out} + \tfrac{T_{out}(T_{out}-1)}{2} \right) + 4 N_{s} d_{attn} w T_{out} \right]
```

| Symbol | Value | Meaning |
|---|---|---|
| `N` | 36 | layers |
| `N_f`, `N_s` | 18 / 18 | full / sliding-window layers |
| `d` | 2880 | hidden dim |
| `d_attn` | 64×64 = 4096 | query heads × head_dim |
| `d_kv` | 8×64 = 512 | KV heads × head_dim |
| `d_ff` | 2880 | expert intermediate dim |
| `E` | 128 | experts per layer |
| `A` | 4 | activated experts per token |
| `w` | 128 | sliding window |
| `P_a` | ~126.4M | active params per layer |
| `T_in`, `T_out` | — | input / output tokens **as reported by vLLM** (includes Harmony chat template) |
| `b` | — | completed requests |

`P_a` × 36 ≈ 4.55B weight params per forward pass; with attention terms this matches ~5.1B active per token quoted in the overview. Total model is ~117B, but FOM counts active work only.

## Notes

- **Token counts**: taken from `completion.usage.prompt_tokens` / `completion_tokens` in vLLM, so they include the chat template, not just `random-input-len`.
- **Embedding/LM head excluded**, same as the dense-model formulation.
- **Precision label** `mxfp4+bf16`: expert weights MXFP4, attention/router/embedding/LM head BF16, activations BF16 (`--dtype bfloat16`).
- **Eager mode** (`enforce_eager=1`) is the measured path on Aurora `frameworks/2026.1.0` vLLM 0.26; compiled path segfaults on startup (see `run_reference.md`). FOM must be reported with the `enforce_eager` value.
- **Dense baseline** (for `meta-llama/Llama-3.1-405B-Instruct` rows in `scaling_results.md`): `C_{prefill}=bN(6d^2 T_{in}+dT_{in}^2)`, `C_{decode}=bNT_{out}·6d^2` on vLLM 0.6.6 TP=8 PP=nodes; not directly comparable to MoE FOM.

## References

- [`infr-bench.py`](../infr-bench.py): `N_LAYERS`, `D_MODEL`, `TOP_K`, `SLIDING_WINDOW`, `P_ACTIVE`, `compute_fom()`
- [`make_fom_table.py`](../make_fom_table.py): aggregates per-server rows into the README tables (`FOM = work / duration`)
- [`LLM_Inference_FOM.pdf`](../LLM_Inference_FOM.pdf) Options 1/2 and simplified version
