# Figure of Merit for LLM Training Benchmarks

This document defines the figure of merit (FOM) for the LLM training benchmarks
under `LLM/training/`. It covers pre-training and the training phases of
post-training, including supervised fine-tuning and RL. Inference has separate
latency and throughput requirements.

The short version: use useful model FLOPs per measured optimizer step for the
compute FOM, and report MFU and tokens/s/accelerator alongside it. Use
time-to-fixed-token-count for end-to-end systems comparisons and time-to-quality
when convergence is part of the claim. Keep the 2025 formula only for
comparability with legacy results.

## 1. Why the 2025 definition is only partly suitable

The 2025 training benchmark defines FOM as model complexity divided by time to
solution:

```math
\mathrm{FOM}_{2025} = \frac{(6sd^2 + s^2d)bL}{T},
```

where $s$ is sequence length, $d$ is hidden dimension, $b$ is global batch size
in sequences, $L$ is the number of layers, and $T$ is time per training step.
The source is
[`2025/Training/README.md`](../2025/Training/README.md) and §5.2 of
[`LLM_modeling_and_projection-LLM.pdf`](../2025/Training/LLM_modeling_and_projection-LLM.pdf).

The underlying idea is sound: fix the useful work and measure how long the
system takes to perform it. Communication, exposed synchronization, kernel
inefficiency, input stalls, and other runtime overheads all increase $T$ and
therefore reduce the FOM. Communication does not need to appear explicitly in
the numerator.

There are four limitations for the current benchmark suite:

1. **The numerator does not match the accompanying compute model.** Equation
   (30) of the 2025 report models compute as
   $bL(36sd^2 + 6s^2d)$, while equation (31), the FOM, uses
   $bL(6sd^2 + s^2d)$. The FOM numerator is exactly one-sixth of the modeled
   work. A constant factor does not change rankings for a fixed shape, but the
   result is not the report's modeled training FLOP/s.
2. **The FLOP convention is implicit.** The report effectively counts a
   multiply-accumulate (MAC) as one FLOP. Much current MFU reporting counts a
   MAC as two FLOPs. Under that convention, the corresponding full-training
   expression for the report's original architecture is approximately
   $bL(72sd^2 + 12s^2d)$, before architecture-specific corrections.
3. **One dense-transformer expression does not describe the current model
   matrix.** GQA, different MLP ratios and activation functions, SwiGLU,
   MoE routing, hybrid attention, embeddings, vocabulary projections, and
   variable-length packed documents change the operation count.
4. **A training step is not time to solution.** Step time is a systems
   throughput measurement. Time to solution should refer to a fixed token
   budget or, when convergence matters, a target validation quality.

For these reasons, retain $\mathrm{FOM}_{2025}$ as a labeled legacy metric, not
as the sole FOM for new results.

## 2. Definitions for new results

### 2.1 Work and time per optimizer step

Let:

- $C_{\mathrm{step}}$ be the useful model FLOPs in one global optimizer step,
  including all microbatches and gradient-accumulation steps;
- $T_{\mathrm{step}}$ be the measured steady-state wall-clock time for that
  optimizer step, in seconds;
- $G$ be the number of accelerators used, with one XPU tile counted as one
  accelerator;
- $P_{\mathrm{peak}}$ be the dense, non-sparse peak FLOP/s per accelerator at
  the benchmark's compute precision;
- $B_{\mathrm{tokens}}$ be the number of tokens in the global optimizer step.

Then the aggregate model FLOP/s is

```math
R = \frac{C_{\mathrm{step}}}{T_{\mathrm{step}}}.
```

Report the following quantities:

```math
R_{\mathrm{acc}} = \frac{C_{\mathrm{step}}}{G\,T_{\mathrm{step}}},
\qquad
\mathrm{MFU} = \frac{C_{\mathrm{step}}}
{G\,T_{\mathrm{step}}\,P_{\mathrm{peak}}},
```

```math
Q = \frac{B_{\mathrm{tokens}}}{T_{\mathrm{step}}},
\qquad
Q_{\mathrm{acc}} = \frac{B_{\mathrm{tokens}}}{G\,T_{\mathrm{step}}},
```

where $R_{\mathrm{acc}}$ is model FLOP/s/accelerator, $Q$ is aggregate
tokens/s, and $Q_{\mathrm{acc}}$ is tokens/s/accelerator.

**The primary compute FOM is $R$, with $R_{\mathrm{acc}}$ and MFU as its
normalized forms.** MFU is the useful cross-system efficiency metric;
tokens/s/accelerator and step time are the most direct throughput metrics when
the model, sequence length, and global batch are fixed. Do not average these
metrics into one scalar across unlike models or workloads.

On systems with different accelerators per node, also report per-node
throughput:

```math
Q_{\mathrm{node}} = Q_{\mathrm{acc}} \times
\frac{G}{\text{number of nodes}}.
```

### 2.2 What counts as useful work

$C_{\mathrm{step}}$ is an analytical or validated model-FLOP count, not a
hardware counter measurement. Use these rules:

- Count one multiply and one add as **two FLOPs**, and state this convention in
  every report.
- Include the useful forward and backward operations for the model. Backward
  is commonly approximated as twice forward, but use a model-specific count
  where the distinction matters.
- Include all microbatches and gradient-accumulation steps in the global
  optimizer step.
- For attention, use the actual attention pattern and sequence lengths. Causal,
  full, sliding-window, packed-document, and hybrid attention are not
  interchangeable.
- For MoE, count the experts actually selected by the router and state the
  routing, capacity-factor, shared-expert, and load-balancing assumptions. Do
  not use total parameters as a proxy for active parameters.
- State the treatment of embeddings, tied weights, vocabulary projection,
  logits, and loss computation. Apply the same treatment to every system being
  compared.
- For padded inputs, distinguish raw processed tokens from non-padding tokens.
  Do not claim useful FLOPs for padding.
- **Exclude activation recomputation from $C_{\mathrm{step}}$**. Recomputation
  is extra work rather than useful model progress; its cost remains in
  $T_{\mathrm{step}}$ and lowers the FOM.
- Exclude communication, optimizer-state updates, data movement, and other
  non-model operations from the numerator. Their exposed cost remains in the
  measured denominator.

A convenient implementation is a model-specific FLOP function with unit tests.
Record its source, revision, and important assumptions with the result. The
frequently used dense-model approximation

```math
C_{\mathrm{step}} \approx 6N_{\mathrm{active}}B_{\mathrm{tokens}}
```

is acceptable for a clearly labeled screening estimate. It omits or
approximates attention and other architecture-dependent terms and should not be
the headline FOM when a validated model-specific count is available.

The 2025 expression can be written in the new framework as a special case. For
its original full-attention architecture, with two FLOPs per MAC,

```math
C_{\mathrm{step}} \approx bL(72sd^2 + 12s^2d).
```

Do not apply this expression unchanged to GQA, MoE, hybrid attention, or other
modern architectures.

### 2.3 Peak FLOP/s and MFU

MFU is only as well-defined as $P_{\mathrm{peak}}$. For each result, record:

- accelerator model and memory capacity;
- input and accumulation precision;
- dense or sparse peak convention—use dense peak for benchmark MFU;
- the numerical value of $P_{\mathrm{peak}}$ and its source or calculation.

Do not compare MFU values computed with different implicit peak assumptions
without normalizing them. On XPU, distinguish a tile from a package. On A100,
state the exact GPU variant and precision mode.

## 3. Measuring $T_{\mathrm{step}}$

Use a steady-state measurement window after compilation, autotuning, allocator
warmup, and initial startup transients. The report must state:

1. which iterations were discarded as warmup;
2. how many optimizer steps were measured;
3. whether the mean, median, or another statistic is tabulated;
4. the variability, preferably standard deviation or a confidence interval;
5. whether data loading, evaluation, checkpointing, or logging occurred in the
   measured window.

Measure wall-clock time between optimizer-step completions, or sum the per-step
times over the same window. Use the same window and statistic for every system
in a comparison. Do not silently remove slow steps; explain any excluded step.

The measured step should include the work required by normal training:
forward, backward, gradient reduction, optimizer update, communication, and the
production input path. Synthetic data is valid for a compute-throughput
benchmark, but it must be labeled as such and not presented as end-to-end data
pipeline performance.

At minimum, hold the following fixed within a comparison:

- model and tokenizer;
- global batch in sequences and tokens;
- sequence length and attention/packing convention;
- precision and optimizer;
- dataset or deterministic token stream;
- training-framework revision and relevant compiler settings.

Record node count, accelerators per node, DP/TP/PP/CP/EP settings,
microbatch and gradient accumulation, interconnect, software environment, and
the training-repository commit. A result without enough information to
reproduce $C_{\mathrm{step}}$ and $T_{\mathrm{step}}$ is incomplete.

## 4. Time to solution

### 4.1 Fixed token budget

For a fixed budget of $N_{\mathrm{tokens}}$, report end-to-end wall time. In the
steady-state approximation,

```math
T_{\mathrm{budget}} \approx
N_{\mathrm{tokens}}\,\frac{T_{\mathrm{step}}}{B_{\mathrm{tokens}}}.
```

For a whole-job claim, measure or include startup, compilation, warmup, data
loading, evaluation, and checkpointing as applicable. Keep this distinct from
the steady-state step-time FOM. Comparisons must use the same token budget and
data ordering requirements.

### 4.2 Fixed quality target

Throughput does not establish convergence. When the benchmark claims training
effectiveness, also report time to a predeclared validation target:

- validation dataset and metric;
- target value and evaluation protocol;
- evaluation frequency and whether evaluation time is included;
- data order, random seeds, and number of trials;
- total tokens and optimizer steps consumed.

Time-to-quality is the appropriate end-to-end FOM for claims about a training
recipe. MFU and tokens/s remain the systems diagnostics.

## 5. Scaling efficiency

For strong scaling, where the global model workload is fixed, define scaling
efficiency relative to a baseline allocation $G_0$:

```math
E_{\mathrm{scale}}(G) =
\frac{R(G)}{R(G_0)}\frac{G_0}{G}.
```

$E_{\mathrm{scale}}=1$ means ideal linear scaling. State whether a run is
strong-scaled or weak-scaled; do not compare their efficiencies directly.
Report per-accelerator and per-node throughput with the aggregate result.

## 6. Post-training and RL

SFT can use the same per-step definitions as pre-training, with the actual
fine-tuning token mix and masking rules documented.

For RL, a single training-only MFU does not describe the whole iteration.
Report separately:

- rollout/generation tokens/s;
- training tokens/s and training-step time;
- reward-model or verifier time;
- optimizer-step tokens/s;
- total wall time per RL iteration;
- reward, accuracy, or task-quality curves and time-to-quality.

Do not silently combine rollout tokens and training tokens into one throughput
number. DPO and other non-rollout methods should use their actual phases rather
than inheriting PPO/GRPO-specific metrics.

## 7. Legacy reporting

When a result must be compared with the 2025 benchmark, compute the legacy
metric from the same measured $T_{\mathrm{step}}$ and label it explicitly:

```math
\mathrm{FOM}_{2025} =
\frac{bL(6sd^2 + s^2d)}{T_{\mathrm{step}}}.
```

Label its units as **2025-model FLOP/s** or equivalent. Do not place unlabeled
legacy values beside values computed with the two-FLOPs-per-MAC convention.
The constant-factor difference does not affect within-shape rankings, but it
does affect absolute values and any MFU derived from them.

## 8. Required result fields

Every reported performance point should include:

| Field | Required content |
|---|---|
| Model | Architecture, parameter count, active parameter count for MoE |
| Work | $C_{\mathrm{step}}$, FLOP convention, counter source/revision, attention and routing assumptions |
| Data | Dataset or synthetic-token method, global batch, sequence length, tokens per step, padding/packing treatment |
| System | Machine, accelerator, node count, accelerators/node, interconnect |
| Parallelism | DP/TP/PP/CP/EP, microbatch, gradient accumulation |
| Precision | Parameter, activation, gradient, optimizer, and communication precision as relevant |
| Software | Framework, launcher, compiler, libraries, and commit SHAs |
| Timing | Warmup exclusions, measured steps, mean/median, variability, included phases |
| Peak | $P_{\mathrm{peak}}$, precision, dense/sparse convention, source |
| Metrics | Step time, aggregate and per-accelerator tokens/s, per-node tokens/s, model FLOP/s, MFU, peak memory |
| Solution metric | Fixed-token time and/or time-to-quality, when claimed |

The parent [`LLM/README.md`](../README.md) defines the common reporting context,
and [`training/README.md`](README.md) indexes the measured results. This
document defines the FOM calculation; individual result reports remain the
authoritative source for their measured numbers.