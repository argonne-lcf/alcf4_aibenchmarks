#!/usr/bin/env python3
"""Stage tokenizer/config-only assets from a Hugging Face model repo.

Downloads only small metadata/tokenizer files into a local directory, never
model weights. Intended for torchtitan recipes that read a local
``hf_assets_path`` (tokenizer + config) but initialize weights randomly.

Requires: Python 3.9+ and ``huggingface_hub`` (``pip install huggingface_hub``).
Private or gated repos require a token via ``HF_TOKEN`` or ``hf auth login``.

Examples:
    python stage_hf_tokenizer.py --repo Qwen/Qwen3-0.6B \
        --dest ./assets/hf/Qwen3-0.6B
    python stage_hf_tokenizer.py --repo Qwen/Qwen3-8B \
        --dest /lus/.../assets/hf/Qwen3-8B --dry-run
"""

import argparse
import sys
from pathlib import Path

if sys.version_info < (3, 9):
    sys.exit(
        "error: Python 3.9 or newer is required "
        f"(this interpreter is {sys.version.split()[0]}).\n"
        "Rerun with a newer venv python, e.g. the Sunspot XPU venv."
    )

try:
    from huggingface_hub import snapshot_download
    from huggingface_hub.utils import (
        GatedRepoError,
        HfHubHTTPError,
        RepositoryNotFoundError,
    )
except ImportError:
    sys.exit(
        "error: huggingface_hub is not installed in this Python environment.\n"
        "Install it with: python -m pip install huggingface_hub\n"
        "Then rerun with the same interpreter."
    )

# Allow only tokenizer/config metadata. Keep in sync with tokenizer-only staging.
ALLOW_PATTERNS = [
    "*.json",
    "*.model",
    "*.txt",
    "tokenizer*",
    "generation_config*",
]
# Explicit denylist as a second line of defense against accidental weight pulls.
IGNORE_PATTERNS = [
    "*.safetensors",
    "*.safetensors.index.json",
    "pytorch_model*",
    "*.bin",
    "*.pt",
    "*.pth",
    "*.ckpt",
    "*.h5",
    "*.msgpack",
    "*.onnx",
    "*.gguf",
    "*.tflite",
    "consolidated*",
    "original/**",
]
# Files a tokenizer/config consumer should find; used for post-download validation.
EXPECTED_ANY = ("tokenizer.json", "tokenizer.model", "spiece.model", "vocab.json")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download tokenizer/config-only files for a Hugging Face repo.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--repo",
        required=True,
        help="Hugging Face repo id, e.g. Qwen/Qwen3-8B (or org/model).",
    )
    parser.add_argument(
        "--dest",
        required=True,
        type=Path,
        help="Local destination directory (created if missing).",
    )
    parser.add_argument(
        "--revision",
        default=None,
        help="Optional branch, tag, or commit SHA (default: repo default branch).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="List files that would be downloaded, then exit.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    dest: Path = args.dest.expanduser().resolve()
    dest.mkdir(parents=True, exist_ok=True)

    common = dict(
        repo_id=args.repo,
        revision=args.revision,
        allow_patterns=ALLOW_PATTERNS,
        ignore_patterns=IGNORE_PATTERNS,
    )
    try:
        if args.dry_run:
            from huggingface_hub import HfApi

            files = HfApi().list_repo_files(args.repo, revision=args.revision)
            selected = [
                f
                for f in files
                if any(Path(f).match(pat) for pat in ALLOW_PATTERNS)
                and not any(Path(f).match(pat) for pat in IGNORE_PATTERNS)
            ]
            print(f"[dry-run] {args.repo} -> {dest}")
            for name in sorted(selected):
                print(f"  {name}")
            if not selected:
                print("  (no matching tokenizer/config files)", file=sys.stderr)
                return 2
            return 0

        snapshot_download(
            **common,
            local_dir=str(dest),
        )
    except GatedRepoError:
        # GatedRepoError subclasses RepositoryNotFoundError, so it must be
        # caught first.
        print(
            f"error: repo '{args.repo}' is gated. Accept its license on the Hub "
            "and provide an authorized token (HF_TOKEN or `hf auth login`).",
            file=sys.stderr,
        )
        return 2
    except RepositoryNotFoundError:
        print(
            f"error: repo '{args.repo}' not found (or private without access).\\n"
            "Check the repo id, or authenticate with HF_TOKEN / `hf auth login`.",
            file=sys.stderr,
        )
        return 2
    except HfHubHTTPError as exc:
        print(f"error: Hugging Face Hub request failed for '{args.repo}': {exc}", file=sys.stderr)
        return 2
    except OSError as exc:
        print(f"error: cannot write to '{dest}': {exc}", file=sys.stderr)
        return 2

    present = sorted(p.name for p in dest.iterdir() if p.is_file())
    if not any(name in present for name in EXPECTED_ANY):
        print(
            f"error: no tokenizer file found in '{dest}' after staging "
            f"(expected one of {', '.join(EXPECTED_ANY)}).\n"
            f"Files present: {', '.join(present) or '(none)'}",
            file=sys.stderr,
        )
        return 3

    # local_dir creates a .cache/huggingface metadata directory; report only
    # the staged payload at the top level, not hub bookkeeping.
    total = sum(p.stat().st_size for p in dest.iterdir() if p.is_file())
    print(f"staged {args.repo} -> {dest}")
    print(f"files ({len(present)}): {', '.join(present)}")
    print(f"total size: {total:,} bytes")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())