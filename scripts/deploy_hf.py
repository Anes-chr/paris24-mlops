"""Deploy the Paris 2024 Gradio app to a Hugging Face Space (Gradio SDK).

Requires HF_TOKEN in the environment (or .env) when not using --dry-run.
Refuses to fake deployment if credentials are missing.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent

# Keep Space uploads clean: exclude secrets, local envs, raw Kaggle dumps, and logs.
IGNORE_PATTERNS = [
    ".git",
    ".git/**",
    ".venv",
    ".venv/**",
    ".env",
    ".env.*",
    "__pycache__",
    "**/__pycache__/**",
    "*.pyc",
    ".pytest_cache",
    ".pytest_cache/**",
    ".ruff_cache",
    ".ruff_cache/**",
    "wandb",
    "wandb/**",
    "logs",
    "logs/**",
    "data/raw",
    "data/raw/**",
    "reports/alerts",
    "reports/alerts/**",
    "models/challenger_medals_bundle.joblib",
    "*_backup.ipynb",
    "*.log",
]


def load_dotenv_if_available() -> None:
    try:
        from dotenv import load_dotenv
    except ImportError:
        return
    load_dotenv(ROOT_DIR / ".env")


def collect_upload_files(root: Path) -> list[str]:
    """Return relative paths that would be synced, skipping ignored entries."""
    from fnmatch import fnmatch

    selected: list[str] = []
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(root).as_posix()
        if any(fnmatch(rel, pat) or fnmatch(path.name, pat) for pat in IGNORE_PATTERNS):
            continue
        selected.append(rel)
    return selected


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Upload paris24-mlops to Hugging Face Spaces.")
    parser.add_argument(
        "--space-id",
        default=os.environ.get("HF_SPACE_REPO", ""),
        help="Target Space repo id (e.g. username/paris24-mlops). Defaults to HF_SPACE_REPO.",
    )
    parser.add_argument(
        "--private",
        action="store_true",
        help="Create the Space as private if it does not already exist.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="List files that would be uploaded without making network calls.",
    )
    parser.add_argument(
        "--commit-message",
        default="deploy paris24-mlops dashboard",
        help="Commit message used in the Space repository.",
    )
    return parser.parse_args()


def main() -> int:
    load_dotenv_if_available()
    args = parse_args()

    space_id = args.space_id.strip()
    if args.dry_run:
        files = collect_upload_files(ROOT_DIR)
        target = space_id or "<unset HF_SPACE_REPO>"
        print(f"Dry run for Space: {target}")
        print(f"Files selected for upload ({len(files)}):")
        for rel in files:
            print(f"  {rel}")
        print("No network calls made.")
        return 0

    token = os.environ.get("HF_TOKEN", "").strip()
    if not token:
        print(
            "Error: HF_TOKEN is not set. Export HF_TOKEN (with write scope) or add it to .env. "
            "Use --dry-run to preview upload files locally.",
            file=sys.stderr,
        )
        return 1

    if not space_id or "/" not in space_id:
        print(
            "Error: provide a valid --space-id (format: username/space-name) "
            "or set HF_SPACE_REPO in your environment.",
            file=sys.stderr,
        )
        return 1

    try:
        from huggingface_hub import HfApi
    except ImportError:
        print("Error: huggingface_hub is not installed. Run: pip install huggingface_hub", file=sys.stderr)
        return 1

    api = HfApi(token=token)
    api.create_repo(
        repo_id=space_id,
        repo_type="space",
        space_sdk="gradio",
        private=args.private,
        exist_ok=True,
    )
    url = f"https://huggingface.co/spaces/{space_id}"
    print(f"Uploading {ROOT_DIR} to {url} ...")
    api.upload_folder(
        folder_path=str(ROOT_DIR),
        repo_id=space_id,
        repo_type="space",
        commit_message=args.commit_message,
        ignore_patterns=IGNORE_PATTERNS,
    )
    print(f"Upload complete: {url}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
