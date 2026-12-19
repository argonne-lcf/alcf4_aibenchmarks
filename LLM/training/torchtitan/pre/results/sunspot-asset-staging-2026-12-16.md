# HF tokenizer/config staging — Sunspot, 2026-12-16

## Scope

Stage tokenizer/config-only assets for every `hf_assets_path` used by
`torchtitan_recipes.benchmarks.modern_pretrain` on the Sunspot fork checkout.
No model weights were downloaded or are required by the random-init recipes.

- Report date: **2026-12-16** (America/Chicago, UTC-06:00).
- Remote staging time: **2026-12-17 01:47 UTC**, which is 2026-12-16
  19:47 CST. The remote Sunspot clock is UTC.
- Remote checkout: `/lus/tegu/projects/datascience/foremans/torchtitan-par-2026-12-14`
- Asset root: `/lus/tegu/projects/datascience/foremans/torchtitan-par-2026-12-14/assets/hf`
- Recipe source: `torchtitan_recipes/benchmarks/modern_pretrain.py` in the
  local `modern-bench` checkout (`732068897`); recipes use paths relative to
  the checkout working directory, e.g. `./assets/hf/Qwen3-8B`.
- Staging Python: `/lus/tegu/projects/datascience/foremans/venvs/xpu-torch216-sync-5a7a622f16/bin/python`
  with `huggingface_hub 1.31.0`.
- Reusable script (repo): `LLM/training/torchtitan/pre/scripts/stage_hf_tokenizer.py`
- Script copy used on Sunspot:
  `/lus/tegu/projects/datascience/foremans/torchtitan-par-2026-12-14/stage_hf_tokenizer.py`

The script allows `*.json`, `*.model`, `*.txt`, `tokenizer*`, and
`generation_config*`, and explicitly excludes `*.safetensors`,
`pytorch_model*`, `*.bin`, `*.pt`, `*.pth`, `*.ckpt`, and other weight
formats. It is idempotent (re-running reuses the `local_dir`) and fails with
a distinct message for missing, gated, or otherwise inaccessible repos.

## Recipe coverage

All 13 tokenizer-consuming recipes are covered by six asset directories.
`muse_spark_debugmodel_512` is random-init with no tokenizer/checkpoint
requirement and is intentionally excluded.

| Recipe(s) | Exact `hf_assets_path` on Sunspot | Status |
|---|---|---|
| `qwen3_0_6b_2k` | `/lus/tegu/projects/datascience/foremans/torchtitan-par-2026-12-14/assets/hf/Qwen3-0.6B` | Verified present |
| `qwen3_8b_2k`, `qwen3_8b_2k_flex`, `qwen3_8b_2k_flex_mb6`, `qwen3_8b_2k_flex_mb4`, `qwen3_8b_2k_flex_mb2`, `qwen3_8b_2k_flex_fullremat`, `qwen3_8b_2k_flex_fullremat_mb2`, `qwen3_8b_2k_tp2` | `/lus/tegu/projects/datascience/foremans/torchtitan-par-2026-12-14/assets/hf/Qwen3-8B` | Verified present |
| `qwen3_32b_2k` | `/lus/tegu/projects/datascience/foremans/torchtitan-par-2026-12-14/assets/hf/Qwen3-32B` | Staged 2026-12-16 |
| `qwen3_30b_a3b_2k` | `/lus/tegu/projects/datascience/foremans/torchtitan-par-2026-12-14/assets/hf/Qwen3-30B-A3B` | Staged 2026-12-16 |
| `qwen35_4b_2k` | `/lus/tegu/projects/datascience/foremans/torchtitan-par-2026-12-14/assets/hf/Qwen3.5-4B` | Staged 2026-12-16 |
| `qwen35_35b_a3b_2k` | `/lus/tegu/projects/datascience/foremans/torchtitan-par-2026-12-14/assets/hf/Qwen3.5-35B-A3B` | Staged 2026-12-16 |

There are **no blockers**: all six public `Qwen/*` repos were reachable from
Sunspot and all recipe paths now contain a tokenizer and config.

## What existed before

Only the two directories used by the completed 2026-12-14 smoke runs existed.
Both contained only `config.json`, `tokenizer.json`, and
`tokenizer_config.json`:

| Directory | Pre-existing bytes |
|---|---:|
| `.../assets/hf/Qwen3-0.6B` | 11,432,812 |
| `.../assets/hf/Qwen3-8B` | 11,432,814 |

`Qwen3-32B`, `Qwen3-30B-A3B`, `Qwen3.5-4B`, and `Qwen3.5-35B-A3B` were
absent. A search of other Sunspot staging areas found no copies to reuse:
`olmo3-lrf/assets/hf` contains only OLMo-2 assets, and no `Qwen3.5-*`,
`Qwen3-32B`, or `Qwen3-30B-A3B` directories existed elsewhere under
`/lus/tegu/projects/datascience/foremans`.

## What was staged

All sizes below are bytes from the post-staging remote `find` inventory.
`total` is the sum of top-level staged files (the script's reported total);
hub bookkeeping under each `.cache/huggingface` directory is excluded.

| Model directory | Files | Total bytes | Added on 2026-12-16 |
|---|---|---:|---|
| `Qwen3-0.6B` | `config.json` (726), `generation_config.json` (239), `merges.txt` (1,671,853), `tokenizer.json` (11,422,654), `tokenizer_config.json` (9,732), `vocab.json` (2,776,833) | 15,884,306 | `generation_config.json`, `merges.txt`, `vocab.json` |
| `Qwen3-8B` | `config.json` (728), `generation_config.json` (239), `merges.txt` (1,671,853), `tokenizer.json` (11,422,654), `tokenizer_config.json` (9,732), `vocab.json` (2,776,833) | 15,885,719 | `generation_config.json`, `merges.txt`, `vocab.json` |
| `Qwen3-32B` | `config.json` (728), `generation_config.json` (239), `merges.txt` (1,671,853), `tokenizer.json` (11,422,654), `tokenizer_config.json` (9,732), `vocab.json` (2,776,833) | 15,889,558 | Entire directory |
| `Qwen3-30B-A3B` | `config.json` (963), `generation_config.json` (239), `merges.txt` (1,671,853), `tokenizer.json` (11,422,654), `tokenizer_config.json` (9,732), `vocab.json` (2,776,833) | 15,889,476 | Entire directory |
| `Qwen3.5-4B` | `config.json` (3,161), `merges.txt` (3,353,259), `preprocessor_config.json` (390), `tokenizer.json` (12,807,982), `tokenizer_config.json` (16,710), `video_preprocessor_config.json` (385), `vocab.json` (6,722,759) | 22,907,714 | Entire directory |
| `Qwen3.5-35B-A3B` | `config.json` (3,544), `generation_config.json` (244), `merges.txt` (3,353,259), `preprocessor_config.json` (390), `tokenizer.json` (12,807,982), `tokenizer_config.json` (16,710), `video_preprocessor_config.json` (385), `vocab.json` (6,722,759) | 22,912,536 | Entire directory |

Notes:

- `Qwen/Qwen3.5-4B` does not publish `generation_config.json`; this is an
  upstream property, not a failed download. Its tokenizer, vocab, and config
  are present.
- The Qwen3.5 preprocessor JSONs are small metadata files picked up by the
  `*.json` allow rule; they do not pull vision/video weights.
- Verification found zero `*.safetensors`, `pytorch_model*`, or `*.bin` files
  under the asset root.
- Re-running the script for `Qwen3.5-35B-A3B` succeeded and reported the same
  22,912,536-byte payload, confirming idempotency.
- Post-staging `du -sh` on the asset directories reports 16M for each Qwen3
  directory (0.6B, 8B, 32B, 30B-A3B) and 22M for each Qwen3.5 directory,
  consistent with the top-level byte totals above (Lustre rounds allocation
  upward).

## Recommendation for production-data recipes

1. **Keep production data as a separate recipe**, as `pre/README.md` already
   requires. Do not change the smoke recipes' `ConcatThenSplitPackingConfig`
   / `c4_test` dataloader, and do not report C4-test smoke numbers as
   production throughput.
2. **Reuse these exact tokenizer paths** for the matching model so production
   tokenization is identical to the smoke runs. Set `hf_assets_path` to the
   absolute path in the table above (or launch from the checkout root so the
   existing `./assets/hf/<repo>` values resolve). This avoids dependence on
   the job's working directory.
3. **Do not re-download or duplicate tokenizers per job.** The staged files
   live on shared Lustre and are read-only inputs for training. Re-run
   `stage_hf_tokenizer.py --repo Qwen/<model> --dest <path>` only when
   refreshing assets; it is safe to run repeatedly.
4. **Production-data recipes need no weights** while they remain random-init
   throughput runs: only tokenizer/config are read from `hf_assets_path`.
   If a production recipe later loads pretrained weights, that is a separate
   staging task with explicit weight downloads, capacity checks, and
   checkpoint-format validation.
5. **Pin data and tokenizer provenance together** in the production report:
   record the canonical dataset/version, tokenizer directory, and tokenizer
   file hashes alongside throughput. A tokenizer change silently changes the
   token stream and invalidates comparisons with the 2026-12-14 smoke data.

## Reproduction

```bash
PY=/lus/tegu/projects/datascience/foremans/venvs/xpu-torch216-sync-5a7a622f16/bin/python
cd /lus/tegu/projects/datascience/foremans/torchtitan-par-2026-12-14
"$PY" stage_hf_tokenizer.py --repo Qwen/Qwen3-8B \
  --dest ./assets/hf/Qwen3-8B
# Add --dry-run to list selected files without downloading.
```