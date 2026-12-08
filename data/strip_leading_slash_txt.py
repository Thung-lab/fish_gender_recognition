#!/usr/bin/env python3
"""
Strip a leading '/' from each line in every *.txt under a directory tree.

Example:
  /dataset/Fish_Delta_Smelt/...  ->  dataset/Fish_Delta_Smelt/...

Usage:
  python data/strip_leading_slash_txt.py --dry-run
  python data/strip_leading_slash_txt.py
"""
from __future__ import annotations

import argparse
from pathlib import Path


def process_file(path: Path, dry_run: bool) -> int:
    """Returns number of lines changed. Writes in place unless dry_run."""
    text = path.read_text(encoding="utf-8", errors="replace")
    lines = text.splitlines(keepends=True)
    new_lines: list[str] = []
    changed = 0
    for line in lines:
        if line.startswith("/"):
            new_lines.append(line[1:])
            changed += 1
        else:
            new_lines.append(line)

    new_text = "".join(new_lines)
    if not dry_run and changed:
        path.write_text(new_text, encoding="utf-8")
    return changed


def main() -> None:
    root = Path(__file__).resolve().parent / "data_path"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        type=Path,
        default=root,
        help=f"Directory to scan (default: {root})",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Report changes without writing files",
    )
    args = parser.parse_args()
    base: Path = args.root.resolve()
    if not base.is_dir():
        raise SystemExit(f"Not a directory: {base}")

    txt_files = sorted(base.rglob("*.txt"))
    total_changed = 0
    files_touched = 0

    for f in txt_files:
        changed = process_file(f, dry_run=args.dry_run)
        if changed:
            files_touched += 1
            total_changed += changed
            rel = f.relative_to(base)
            print(f"{rel}: {changed} line(s)")

    print(
        f"\nDone: {files_touched} file(s), {total_changed} line(s) "
        f"{'(dry-run, no changes written)' if args.dry_run else 'updated.'}"
    )


if __name__ == "__main__":
    main()
