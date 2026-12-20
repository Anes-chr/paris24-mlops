"""Download Paris 2024 data and copy cached Olympic history CSVs with SHA-256 manifest."""

from __future__ import annotations

import csv
import hashlib
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

import kagglehub

from src.data import PROJECT_ROOT, load_config

HISTORY_FILES = ("athlete_events.csv", "noc_regions.csv")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def count_csv_rows(path: Path) -> int:
    with path.open("r", encoding="utf-8", errors="replace", newline="") as fh:
        reader = csv.reader(fh)
        next(reader, None)  # skip header
        return sum(1 for _ in reader)


def _copy_csvs(src_dir: Path, dst_dir: Path, expected: tuple[str, ...] | None = None) -> list[Path]:
    dst_dir.mkdir(parents=True, exist_ok=True)
    copied: list[Path] = []
    if expected is not None:
        for name in expected:
            src = src_dir / name
            if not src.exists():
                raise FileNotFoundError(f"Expected file missing: {src}")
            dst = dst_dir / name
            if not dst.exists() or dst.stat().st_size != src.stat().st_size:
                shutil.copy2(src, dst)
            copied.append(dst)
    else:
        for src in sorted(src_dir.rglob("*.csv")):
            rel = src.relative_to(src_dir)
            dst = dst_dir / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            if not dst.exists() or dst.stat().st_size != src.stat().st_size:
                shutil.copy2(src, dst)
            copied.append(dst)
    return copied


def run_ingest(config_path: Path | str | None = None) -> dict:
    cfg = load_config(config_path)
    paths = cfg["paths"]
    ds_cfg = cfg["datasets"]

    paris_dir = PROJECT_ROOT / paths["raw_paris2024_dir"]
    history_dir = PROJECT_ROOT / paths["raw_history_dir"]
    manifest_path = PROJECT_ROOT / paths["manifest_path"]

    paris_cache = Path(kagglehub.dataset_download(ds_cfg["paris2024_kaggle"]))
    print(f"Paris 2024 source: {paris_cache}")
    paris_files = _copy_csvs(paris_cache, paris_dir)

    history_cache = Path(ds_cfg["history_cache_dir"])
    if not history_cache.exists():
        history_cache = Path(kagglehub.dataset_download(ds_cfg["history_kaggle"]))
    print(f"History source: {history_cache}")
    history_files = _copy_csvs(history_cache, history_dir, expected=HISTORY_FILES)

    entries = []
    for group, files in (("paris2024", paris_files), ("history", history_files)):
        for f in sorted(files):
            rel = f.relative_to(PROJECT_ROOT).as_posix()
            entries.append(
                {
                    "group": group,
                    "path": rel,
                    "filename": f.name,
                    "size_bytes": f.stat().st_size,
                    "rows": count_csv_rows(f),
                    "sha256": sha256_file(f),
                }
            )

    manifest = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "sources": {
            "paris2024": ds_cfg["paris2024_kaggle"],
            "history": ds_cfg["history_kaggle"],
        },
        "file_count": len(entries),
        "files": entries,
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with manifest_path.open("w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2)

    print(f"Wrote manifest with {len(entries)} files to {manifest_path}")
    return manifest


if __name__ == "__main__":
    run_ingest()
