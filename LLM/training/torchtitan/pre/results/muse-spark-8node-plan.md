# Muse Spark 8-node Aurora bring-up plan

Date: 2026-12-17

## Verdict

Eight Aurora nodes (96 PVC tiles) are a credible target for real-weight
Muse Spark 816B-A42B **forward/adapter/PEFT validation**, not full-parameter
Adam pretraining. The first milestone is a real-weight 8-node forward/LoRA
smoke with finite loss and bounded memory. Full pretraining needs a separate
optimizer-offload or larger-scale design.

The checkpoint is `meta-models/Muse-Spark-Open-816B-A42B`, **manually gated**.
It has 821,906,490,368 BF16 parameters plus 130,039,296 F32 parameters
(822,036,529,664 total), in 65 safetensors shards. Access must be proven
before staging the ~1.6 TB of BF16 weights.

## Why not the existing production recipes

`torchtitan_recipes/models/muse_spark.py` defines 64/256/512-GPU Dist-MoE
recipes. They require Blackwell + the optional `dist_moe` package and cannot
run on Aurora PVC. `_fake` variants validate geometry only and provide no
hardware evidence. Do not shrink those recipes and call the result Muse
Spark.

The model itself supports standard all-to-all EP, FSDP, TP, PP, CP, and
Flex/varlen attention. Production constraints require:

- `TP >= 1`, `EP >= TP`, EP divides the 256 experts and
  `dp_shard * CP * TP`.
- TP divides the 16 KV heads.
- Standard all-to-all EP requires accelerator graphs disabled.

## Proposed 8-node topology

| Axis | Degree | Placement |
|---|---:|---|
| PP | 8 | one stage per node |
| FSDP (`dp_shard`) | 8 | within one node; 8 ranks/node |
| EP | 4 | within one node; 32 experts/rank |
| TP | 1 | n/a |
| CP | 1 | n/a |
| DP replicate | 1 | n/a |

The smoke uses 8 x 8 = 64 ranks, keeping FSDP and EP collectives node-local
and sharding the 62-layer model across eight pipeline stages. Four tiles per
node are left idle because the full 12-way expert split is uneven: 256 is not
divisible by 12. FSDP=12/EP=4 reaches model initialization but fails in
`kaiming_uniform_` when flattening the unevenly sharded LoRA expert tensor.
Using 8 ranks per node makes the expert axis even; a proper 96-tile fix is a
separate upstream/sharding task. The first schedule
should be the conservative 1F1B path with activation remat, standard
all-to-all EP, FlexAttention, `CCL_OP_SYNC=1`, and accelerator graphs off.

The alternate valid HSDP geometry (`dp_replicate=8`, `dp_shard=12`, EP=4,
TP=1) is not the first choice: PP avoids replicating the full model's
training state across nodes and is the better starting point for a
near-1T model.

## Memory bound

Approximate architecture count from the production geometry (dim 8192, 62
layers, vocab 202,048, 256 experts, compressed/expert hidden dim 4096):

| State | Total | Per tile at 96 tiles |
|---|---:|---:|
| BF16 weights | 1.63 TB | 15.8 GiB |
| FP32 master weights | 3.26 TB | 31.7 GiB |
| FP32 gradients | 3.26 TB | 31.7 GiB |
| Adam moments | 6.53 TB | 63.3 GiB |
| Full Adam training state | ~14.7 TB | ~142 GiB/tile before activations |

Full Adam pretraining is therefore not an 8-node target. BF16 forward and
LoRA/PEFT work are plausible; full fine-tuning needs CPU optimizer offload
and/or a larger allocation.

## Bring-up gates

### Gate 0: access + config-only assets

**Current state: complete.** Access was granted and all 65 safetensors shards
are staged at
`/lus/flare/projects/datascience/foremans/torchtitan-modern-bench-2026-12-16/assets/hf/Muse-Spark-Open-816B-A42B`.
The staged shard set is 1,644,333,393,864 bytes, exactly matching Hugging
Face's 65 shard sizes. All 2,000 tensor keys match the safetensors headers
and index shard assignments. The real tokenizer and chat template load
successfully. Both `816B-A42B` and `816B-A42B_mm` adapter mappings validate
for keys, shapes, native targets, and pipeline components. Representative
full-tensor RoPE and expert pack/unpack checks pass. A full 1.6 TB
in-memory HF forward parity check has not been run.

The production `816B-A42B` config builds with PP=8, FSDP=8, EP=4 on the
validated Aurora torch 2.16 runtime. The first 96-rank attempt exposed an
uneven expert-sharding failure: with FSDP=12, 256 experts are distributed
across 12 ranks (21--22 experts per rank), and the resulting uneven DTensor
cannot be flattened for LoRA initialization. The smoke therefore uses 8
ranks per node (64 tiles total) with FSDP=8, EP=4, giving 32 experts per
rank. Four tiles per node are intentionally idle; restoring 12-rank
expert sharding is a separate follow-up, not a hidden part of this smoke. The benchmark-local recipe is
`torchtitan_recipes.benchmarks.aurora_muse_spark:muse_spark_816b_a42b_lora_8n_smoke`
in `/Users/sam/checkouts/modern-bench` (commit `bf10fa983`), staged to
`/lus/flare/projects/datascience/foremans/torchtitan-modern-bench-2026-12-16`.
The launcher is `LLM/training/torchtitan/pre/scripts/aurora_muse_spark_8n_lora_smoke.pbs`
(commit `0caee53`), staged as
`/lus/flare/projects/datascience/foremans/torchtitan-modern-bench-2026-12-16/aurora_muse_spark_8n_lora_smoke.pbs`.
It uses the standard all-to-all EP path, rank-8 LoRA adapters on attention
and routed-expert projections, 2K sequence length, and 2 steps on the local
C4 test corpus. The launcher starts 64 ranks (8 per node), not 96. The released 816B base is frozen; only ~2.63B adapter
parameters are trainable. The checkpointer is `load_only`, so the smoke does
not write a full checkpoint.

### Gate 1: real index and bounded tensor adapter check

- Validate `MuseSparkStateDictAdapter` against the real index and a bounded
  set of real tensors before loading the complete checkpoint.
- Do not claim parity from synthetic adapter tests.

### Gate 2: real checkpoint load + forward/PEFT smoke

- The 65 weight shards are staged and validated. Next run the 8-node
  real-weight LoRA smoke after explicit approval.
- Exact command from the staged benchmark root:
  `qsub aurora_muse_spark_8n_lora_smoke.pbs`.
- Success: checkpoint loads, finite loss/outputs, no OOM/hang, peak memory
  recorded per tile. This is not a full-pretraining throughput claim.

### Gate 3: full-training decision

Choose CPU optimizer offload or scale beyond 8 nodes based on measured
Gate-2 memory and communication. Do not start full pretraining without an
explicit plan and allocation decision.

## Explicit non-goals

- No random-init 8-node run presented as the 816B model.
- No Blackwell-only Dist-MoE recipe on PVC.
- No full-parameter Adam pretraining on 8 nodes.
- No large-queue allocation before the 1-node gates pass.
