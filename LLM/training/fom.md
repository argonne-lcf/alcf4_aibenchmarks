# Figure of Merit for LLM Training Benchmarks

This document defines the figure of merit (FOM) for the LLM training benchmarks
under `LLM/training/`. It covers pre-training and the training phases of
post-training, including supervised fine-tuning and RL. Inference has separate
latency and throughput requirements.

The short version: use useful model FLOPs per measured optimizer step **at a
declared system scale** for the compute FOM, and report MFU and
tokens/s/accelerator alongside it. Every aggregate result is scale-qualified:
$R_W@N$ means workload $W$ measured on $N$ nodes. Strong-scaled training fixes
the global batch; capacity/weak-scaled runs fix the per-replica batch and report
the number of data-parallel streams (model replicas in conventional replicated
DP). Do not multiply an aggregate FOM by node or replica count again: in strong
scaling, extra nodes help only by reducing time; in capacity scaling, extra
streams help only by performing additional useful work. A required-scale rule
prevents a small high-memory system from standing in for a system-scale result.
Use time-to-fixed-token-count for end-to-end systems comparisons and
time-to-quality when convergence is part of the claim. Keep the 2025 formula only
for comparability with legacy results.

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
- $B_{\mathrm{tokens}}$ be the number of tokens in the global optimizer step;
- $N$ be the number of allocated nodes and $A$ be accelerators per node, so
  $G = NA$.

Then the aggregate model FLOP/s at the measured scale is

```math
R(N, W) = \frac{C_{\mathrm{step}}(W)}{T_{\mathrm{step}}(N, W)},
```

where $W$ identifies the workload: model, sequence length, precision, and the
applicable global or per-replica batch. In prose, write $R_W@N$ to make the
scale part of the reported metric. $R_W@N$ is a measured performance result, not
a node-count-weighted score. A node factor must not be applied again.

All scale comparisons use a fixed total $C_{\mathrm{step}}$ and
$B_{\mathrm{tokens}}$ for strong scaling, or a fixed per-replica workload for
capacity/weak scaling. A run at one node and a run at 100 nodes are different
operating points even if their model and per-accelerator batch are identical.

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

**The primary compute FOM is $R_W@N$, with $R_{\mathrm{acc}}$ and MFU as its
normalized forms.** MFU is the useful cross-system efficiency metric;
tokens/s/accelerator and step time are the most direct throughput metrics when
the model, sequence length, and global batch are fixed. Do not average these
metrics into one scalar across unlike models, workloads, or system scales.

On systems with different accelerators per node, also report per-node
throughput:

```math
Q_{\mathrm{node}} = Q_{\mathrm{acc}} \times \frac{G}{N}.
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
  optimizer step. Include every data-parallel replica's useful work in
  $C_{\mathrm{step}}$, but do not invent work for replicated model copies.
  Replicating the model without increasing the global batch or token count
  does not increase $C_{\mathrm{step}}$.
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

For a fixed budget of $N_{\mathrm{tokens}}$ at node count $N$, report
scale-qualified end-to-end wall time, $T_{\mathrm{budget}}@N$. In the
steady-state approximation,

```math
T_{\mathrm{budget}}@N \approx
N_{\mathrm{tokens}}\,\frac{T_{\mathrm{step}}(N, W)}
{B_{\mathrm{tokens}}}.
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

Time-to-quality at a declared scale, $T_{\mathrm{quality}}@N$, is the
appropriate end-to-end FOM for claims about a training recipe. MFU and tokens/s
remain the systems diagnostics. Comparisons must use the same quality target
and node class.

## 5. Scale-qualified FOM and scaling efficiency

### 5.1 Why node count must not be a multiplier

A fixed-workload FOM already contains scale in the measured denominator. If
adding nodes reduces $T_{\mathrm{step}}$, then
$R_W@N = C_{\mathrm{step}}/T_{\mathrm{step}}$ increases. Multiplying that
quantity by $N$ would count scale twice and would reward inefficient capacity
additions. As a limiting example, a system that uses twice as many nodes to do
the same work in the same time would double its score under a node multiplier
without delivering any more throughput.

Scale is therefore a required operating-point label and, for benchmark
eligibility, a required minimum or sweep dimension. The FOM is not a
node-count-weighted score.

### 5.2 Required scale classes and declarations

For each model and workload, the benchmark declaration must specify:

1. the workload identifier $W$;
2. the strong-scaling node set, including a minimum qualifying node count
   $N_{\mathrm{q}}$ where applicable;
3. whether capacity/weak scaling is allowed;
4. the baseline allocation $G_0$ or $N_0$ and baseline configuration;
5. the allowed range of accelerators per node and model-parallel topology.

Report results separately by model and node class. Do not compare a vendor's
one-node result against another system's required-scale result as though they
are equivalent. A result at $N < N_{\mathrm{q}}$ is a bring-up or diagnostic
result, not an official system-scale score. A high-memory single node can
report strong-scaled $R_W@1$, but it cannot satisfy a benchmark entry that
specifies $N_{\mathrm{q}} > 1$ nodes.

Do not let a vendor choose whichever scale makes its score look best. Either
run the common required scale, or publish the complete scaling curve and mark
the entry incomplete until the required point is present. The aggregate
comparison uses the same node class across systems.

### 5.3 Strong scaling

For strong scaling, fix $C_{\mathrm{step}}$ and $B_{\mathrm{tokens}}$ across
node counts. Increasing $N$ can only improve the result by reducing the
measured time. Define

```math
R_W^{\mathrm{strong}}@N =
\frac{C_{\mathrm{step}}}{T_{\mathrm{step}}(N, W)}.
```

Define strong-scaling efficiency relative to a declared baseline allocation
$N_0$:

```math
E_{\mathrm{strong}}(N) =
\frac{R_W^{\mathrm{strong}}@N}{R_W^{\mathrm{strong}}@N_0}
\frac{N_0}{N}.
```

$E_{\mathrm{strong}} = 1$ means ideal linear strong scaling. A system that
adds nodes without reducing step time gets the same $R$ and a lower
efficiency, not a larger score.

### 5.4 Capacity/weak scaling and model replicas

For capacity scaling, let
$W_r = (\text{model}, B_r, s, p)$ be the per-replica workload, fixed across
$D$. Let $B_r$ be the total batch processed by one data-parallel stream over
the entire optimizer step, including its gradient-accumulation microbatches.
Let $D$ be the data-parallel width: the number of data-parallel ranks or
model-parallel groups that consume distinct data streams. In conventional
replicated DP, each stream is a full model replica. In FSDP/HSDP, the model is
sharded, so $D$ is the number of data streams, not a count of complete resident
model copies. Report the actual topology rather than using "replica" as a
synonym for every accelerator.

Let $C_r$ be the useful model FLOPs for one data-parallel stream's work in the
optimizer step. The global workload is
$W = (W_r, D) = (\text{model}, B_{\mathrm{tokens}}, s, p)$ with
$B_{\mathrm{tokens}} = D B_r$. Then

```math
D = \frac{B_{\mathrm{tokens}}}{B_r}, \qquad
C_{\mathrm{step}} = D\,C_r,
```

```math
R_{W_r}^{\mathrm{capacity}}@(N,D) =
\frac{D\,C_r}{T_{\mathrm{step}}(N,D,W_r)}.
```

Gradient accumulation changes the work per stream; it does not reduce $D$. The
$D$ factor is the actual work decomposition, not a bonus. If each data stream
must consume distinct useful tokens, $B_r$ and $C_r$ must be measured or
computed from that stream's real token count. Report $D$, $B_r$, $C_r$, $N$, and
$G$ with every capacity result.

The expected ideal behavior is that $R^{\mathrm{capacity}}$ grows approximately
linearly with $D$ while $T_{\mathrm{step}}$ stays constant. Flat throughput at
larger $D$ is therefore not an ideal capacity result. What would game the FOM
is claiming duplicate or idle copies as additional replicas. Exclude standby
copies, streams that do not consume distinct tokens, and padding from $D$ and
$C_{\mathrm{step}}$.

Define capacity-scaling efficiency relative to a baseline replica count $D_0$:

```math
E_{\mathrm{capacity}}(D) =
\frac{R_{W_r}^{\mathrm{capacity}}@(N,D)}
{R_{W_r}^{\mathrm{capacity}}@(N_0,D_0)}
\frac{D_0}{D}.
```

For capacity scaling, $N$ and $D$ must be consistent with the topology, and
$N_0$ and $D_0$ must be declared. Strong and capacity results have different
meanings and must not be placed on one unlabeled axis.

### 5.5 Anti-gaming requirements

- Do not report $R_{\mathrm{acc}}\times N$ or another node-multiplied surrogate
  as the aggregate FOM. That double-counts scale.
- A one-node/high-memory result does not satisfy a multi-node scale requirement
  unless the benchmark explicitly defines a one-node class. Additional memory
  earns no standalone FOM credit: it must enable a declared workload or improve
  measured time. A single node with arbitrarily large memory is not a
  substitute for a required multi-node system-scale result.
- The same node count on systems with different accelerators per node is not
  automatically the same scale. Report $N$, $G$, and $G/N$, and compare
  accelerator-matched, node-matched, or declared system-class results
  separately.
- Data-parallel replication does not increase useful work if the global batch
  and token count are unchanged. Duplicate replicas are not a capacity score.
- Do not compare a capacity result at large $D$ against a strong-scaled result
  at fixed $B_{\mathrm{tokens}}$ without labeling the difference.
- A result without $N$, $G$, $D$, $W$, and the baseline scale is incomplete.

### 5.6 Worked example

Suppose one node processes $B_r = 8$ sequences per optimizer step in 2 seconds.
Its aggregate capacity throughput is $Q = 4$ sequences/s and its capacity FOM
is $R_{W_r}^{\mathrm{capacity}}@(1,1) = C_r/2$.

A second system uses two nodes with $D = 2$, the same $B_r$ and the same
2-second step time. It processes 16 useful sequences and has twice the
aggregate throughput and capacity FOM:
$R_{W_r}^{\mathrm{capacity}}@(2,2) = 2C_r/2 = C_r$. That increase comes from
doubling useful work per step, not from a node bonus.

A third system also uses two nodes but keeps the same global batch of 8
sequences and the same 2-second step time. It has $D = 2$ data streams of four
sequences each. Its $C_{\mathrm{step}}$ remains $C_r$, so its strong-scaled
$R_W@2 = C_r/2$ is unchanged from the one-node result. It also cannot be
reported as capacity scaling at $W_r$ with $D = 2$, because capacity scaling
requires each stream to keep $B_r = 8$ and therefore requires a global batch of
16. Conversely, the second system's $D = 2$ result is a different, larger global
workload and must not be plotted as a same-work strong-scaling speedup.

The extra node in the third system earns no score without additional useful
work or a measured time improvement.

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
| System | Machine, accelerator, node count $N$, accelerators/node $A$, total accelerators $G$, interconnect |
| Scale | Strong or capacity mode, workload $W$ or $W_r$, $D$, $B_r$, node class and $N_{\mathrm{q}}$, baseline $N_0$/$G_0$/$D_0$ |
| Parallelism | DP/TP/PP/CP/EP, microbatch, gradient accumulation, actual data-parallel topology |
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