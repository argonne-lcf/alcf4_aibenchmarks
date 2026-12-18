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
| FSDP (`dp_shard`) | 12 | within one node |
| EP | 4 | within one node |
| TP | 1 | n/a |
| CP | 1 | n/a |
| DP replicate | 1 | n/a |

This uses 8 x 12 = 96 ranks, keeps FSDP and EP collectives node-local, and
shards the 62-layer model across eight pipeline stages. The first schedule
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

**Current state: blocked.** The checkpoint is manually gated. The local
account and the Aurora `foremans` account both return HTTP 403 / `not in the
authorized list` for `config.json`, `generation_config.json`, and
`model.safetensors.index.json`. No 8-node job should be submitted until an
authorized account or an existing staged checkpoint is available.

- Prove this account's manual-gated access by downloading `config.json`,
  `generation_config.json`, and the safetensors index only.
- Stage metadata at
  `/lus/flare/projects/datascience/foremans/torchtitan-modern-bench-2026-12-16/assets/hf/Muse-Spark-Open-816B-A42B`.
- Build the production `816B-A42B` config with the proposed PP/FSDP/EP
  topology on 1 node; no 8-node job.

### Gate 1: real index and bounded tensor adapter check

- Validate `MuseSparkStateDictAdapter` against the real index and a bounded
  set of real tensors before loading the complete checkpoint.
- Do not claim parity from synthetic adapter tests.

### Gate 2: real checkpoint load + forward/PEFT smoke

- Stage the 65 weight shards only after Gate 0 access and Gate 1 pass.
- Run an 8-node real-weight forward/LoRA smoke after explicit approval.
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
