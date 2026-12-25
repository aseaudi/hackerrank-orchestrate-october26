#!/usr/bin/env python3
"""Package the submission as code.zip at the repository root.

Includes the runnable solution, prompts, config template, tests, and the evaluation
reports. Excludes the dataset, virtualenvs, caches, logs, secrets, generated run
artifacts, and nested archives (per AGENTS.md §6.9).
"""
from __future__ import annotations

import argparse
import fnmatch
import os
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent          # .../code
REPO_ROOT = HERE.parent

# Directories under code/ to include wholesale (minus EXCLUDE_PATTERNS).
INCLUDE_DIRS = ["src", "prompts", "tests", "evaluation"]
# Standalone files under code/ to include.
INCLUDE_FILES = ["main.py", "README.md", "requirements.txt", ".env.example", "pytest.ini"]

EXCLUDE_DIR_NAMES = {"__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache",
                     ".ipynb_checkpoints", ".venv", "venv", ".cache", "logs",
                     "sample_evidence"}
EXCLUDE_FILE_PATTERNS = ["*.pyc", "*.pyo", "*.pyd", ".DS_Store", ".env", ".env.*",
                         "*.zip", "*.tar", "*.gz", "*.tgz", "*.7z",
                         # generated run artifacts (not part of the submission)
                         "sample_results.jsonl", "sample_diagnostics.jsonl",
                         "results.json", "usage_ledger.jsonl", "*.log"]


def _excluded_dir(name: str) -> bool:
    return name in EXCLUDE_DIR_NAMES or fnmatch.fnmatch(name, "*.egg-info")


def _excluded_file(name: str) -> bool:
    return any(fnmatch.fnmatch(name, pat) for pat in EXCLUDE_FILE_PATTERNS)


def collect_files() -> list[Path]:
    files: list[Path] = []
    for d in INCLUDE_DIRS:
        base = HERE / d
        if not base.exists():
            continue
        for root, dirnames, filenames in os.walk(base):
            dirnames[:] = [x for x in dirnames if not _excluded_dir(x)]
            for fn in filenames:
                if _excluded_file(fn):
                    continue
                files.append(Path(root) / fn)
    for f in INCLUDE_FILES:
        p = HERE / f
        if p.exists():
            files.append(p)
    return sorted(files)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=REPO_ROOT / "code.zip")
    ap.add_argument("--dry-run", action="store_true", help="list files without writing")
    args = ap.parse_args()

    files = collect_files()
    if args.dry_run:
        for p in files:
            print(p.relative_to(REPO_ROOT))
        print(f"-- {len(files)} files, would write {args.out}")
        return 0

    # Safety: refuse to package secrets.
    for p in files:
        if p.name in {".env"} or p.suffix == ".pem":
            raise SystemExit(f"refusing to package secret file: {p}")

    with zipfile.ZipFile(args.out, "w", zipfile.ZIP_DEFLATED) as zf:
        for p in files:
            # archive path keeps the top-level `code/` folder
            arc = Path("code") / p.relative_to(HERE)
            zf.write(p, arc.as_posix())

    size = args.out.stat().st_size
    print(f"wrote {args.out} ({len(files)} files, {size/1024:.1f} KiB)")
    # print top-level manifest summary
    by_dir: dict[str, int] = {}
    for p in files:
        rel = p.relative_to(HERE)
        key = rel.parts[0] if len(rel.parts) > 1 else "(root)"
        by_dir[key] = by_dir.get(key, 0) + 1
    for k in sorted(by_dir):
        print(f"  code/{k}: {by_dir[k]} files")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())