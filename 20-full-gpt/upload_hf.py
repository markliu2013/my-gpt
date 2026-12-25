"""Upload export/ (GGUF + tokenizer + model card) to Hugging Face Hub.

Usage:
    set HF_TOKEN=hf_xxx            (or: hf auth login)
    python upload_hf.py --repo-id <user>/tiny-gpt
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from huggingface_hub import HfApi


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--repo-id", default=os.environ.get("HF_REPO_ID", ""))
    p.add_argument("--export-dir", default="export")
    p.add_argument("--private", action="store_true")
    args = p.parse_args()

    if not args.repo_id:
        raise SystemExit("missing --repo-id (or set HF_REPO_ID), e.g. your-name/tiny-gpt")
    export_dir = Path(args.export_dir)
    if not (export_dir / "tiny-gpt.gguf").exists():
        raise SystemExit("export/tiny-gpt.gguf not found, run export_gguf.py first")

    api = HfApi(token=os.environ.get("HF_TOKEN"))
    api.create_repo(repo_id=args.repo_id, repo_type="model", exist_ok=True, private=args.private)
    api.upload_folder(
        folder_path=str(export_dir),
        repo_id=args.repo_id,
        repo_type="model",
        commit_message="Upload tiny-gpt GGUF (from-scratch char-level GPT)",
    )
    print(f"uploaded: https://huggingface.co/{args.repo_id}")


if __name__ == "__main__":
    main()
