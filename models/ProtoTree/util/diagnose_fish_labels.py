"""
Diagnostics for Fish_Folder label rules: parent folder token (split by '_') must match
class names (default Female=0, Male=1). Cross-checks path structure independently.

Run standalone:
  python scripts/diagnose_fish_txt_labels.py data/txt_path_full/train_val_data.txt
"""
from __future__ import annotations

import argparse
import os
import re
import sys
from typing import List, Optional, Sequence, Tuple

# Default class order must match Fish_Folder / training code
DEFAULT_CLASSES: Tuple[str, ...] = ("Female", "Male")


def resolve_image_path(path: str, repo_root: str = "") -> Tuple[str, bool]:
    """
    Paths in txt are often relative to the process cwd (e.g. dataset/...).
    Try ``path`` as-is, then ``os.path.join(repo_root, path)`` if repo_root is set.
    Returns (resolved_path_used_for_check, exists).
    """
    path = path.strip()
    candidates = [path]
    if repo_root:
        root = repo_root.rstrip(os.sep)
        candidates.append(os.path.join(root, path))
    for c in candidates:
        if os.path.isfile(c):
            return c, True
    return candidates[0], False


def parse_parent_gender_token(path: str) -> Tuple[str, str]:
    """
    Same rule as Fish_Folder.path_to_labelids: parent dir name, then token = split('_')[1].
    Returns (parent_dir_name, token).
    """
    norm = path.replace("\\", "/").strip()
    parts = [p for p in norm.split("/") if p]
    if len(parts) < 2:
        raise ValueError(f"path has no parent directory: {path!r}")
    parent = parts[-2]
    segs = parent.split("_")
    if len(segs) < 2:
        raise ValueError(
            f"parent folder {parent!r} has no second underscore segment "
            f"(expected e.g. 2014_Female_Session_1)"
        )
    return parent, segs[1]


def path_to_class_id_from_fish_path(path: str, classes: Sequence[str]) -> int:
    """
    Resolve integer label the same way as Fish_Folder.path_to_labelids (strict).
    """
    _, token = parse_parent_gender_token(path)
    for i, c in enumerate(classes):
        if token == c:
            return i
    raise ValueError(
        f"gender token {token!r} from path is not in classes {list(classes)} "
        f"(check folder naming vs class names)"
    )


def infer_gender_from_path_independent(path: str) -> Optional[str]:
    """
    Second opinion: scan path segments for _Female_ / _Male_ session-style folders.
    Returns 'Female', 'Male', or None if not found.
    """
    norm = path.replace("\\", "/")
    for segment in norm.split("/"):
        if not segment:
            continue
        m = re.search(r"_(Female|Male)(?:_|$)", segment, re.IGNORECASE)
        if m:
            return "Female" if m.group(1).lower() == "female" else "Male"
    return None


def _parse_txt_line(line: str) -> Optional[Tuple[str, Optional[int]]]:
    """
    Supported formats:
      - path only
      - path,0  path,1  (comma-separated numeric label)
      - path 0  path 1  (last token integer, path has no spaces)
    Lines starting with # are skipped.
    """
    s = line.strip()
    if not s or s.startswith("#"):
        return None
    if "," in s:
        left, right = s.rsplit(",", 1)
        right_st = right.strip()
        if right_st.isdigit():
            return left.strip(), int(right_st)
    parts = s.split()
    if len(parts) >= 2 and parts[-1].isdigit():
        return " ".join(parts[:-1]), int(parts[-1])
    return s, None


def verify_txt_file(
    txt_path: str,
    classes: Sequence[str] = DEFAULT_CLASSES,
    max_print: int = 80,
    check_files: bool = False,
    repo_root: str = "",
) -> bool:
    """
    Label consistency + optional disk check. ``repo_root`` helps resolve relative paths
    (e.g. prepend project root when txt lines are ``dataset/...``).
    """
    if not os.path.isfile(txt_path):
        print(f"[verify_fish_labels] SKIP (not a file): {txt_path}", file=sys.stderr)
        return False

    print(f"\n=== verify_fish_labels: {txt_path} ===", flush=True)
    if check_files and repo_root:
        print(f"  repo_root: {os.path.abspath(repo_root)}", flush=True)

    n_ok = 0
    n_bad_parse = 0
    n_mismatch_structure = 0
    n_mismatch_explicit = 0
    n_missing_file = 0
    n_blank_lines = 0
    class_counts = {classes[i]: 0 for i in range(len(classes))}

    errors_parse: List[str] = []
    errors_struct: List[str] = []
    errors_explicit: List[str] = []

    with open(txt_path, "r") as f:
        lines = f.readlines()

    n_total_lines = len(lines)
    for lineno, line in enumerate(lines, start=1):
        if line.strip() == "":
            n_blank_lines += 1
        parsed = _parse_txt_line(line)
        if parsed is None:
            continue
        path, explicit = parsed
        if not path:
            continue

        try:
            cid = path_to_class_id_from_fish_path(path, classes)
        except Exception as e:
            n_bad_parse += 1
            msg = f"line {lineno}: {e!s} | path={path!r}"
            errors_parse.append(msg)
            if len(errors_parse) <= max_print:
                print(f"  [PARSE ERROR] {msg}", flush=True)
            continue

        name = classes[cid]

        exp = infer_gender_from_path_independent(path)
        if exp is not None and exp != name:
            n_mismatch_structure += 1
            msg = (
                f"line {lineno}: structure says {exp!r} but folder-token label is {name!r} "
                f"(class_id={cid}) | {path!r}"
            )
            errors_struct.append(msg)
            if len(errors_struct) <= max_print:
                print(f"  [STRUCT MISMATCH] {msg}", flush=True)
            continue

        if explicit is not None and explicit != cid:
            n_mismatch_explicit += 1
            msg = (
                f"line {lineno}: explicit label {explicit} != derived class_id {cid} ({name}) | {path!r}"
            )
            errors_explicit.append(msg)
            if len(errors_explicit) <= max_print:
                print(f"  [EXPLICIT MISMATCH] {msg}", flush=True)
            continue

        if check_files:
            _, exists = resolve_image_path(path, repo_root=repo_root)
            if not exists:
                n_missing_file += 1
                msg = f"line {lineno}: file not found | {path!r}"
                if n_missing_file <= max_print:
                    print(f"  [MISSING FILE] {msg}", flush=True)
                continue

        class_counts[name] = class_counts.get(name, 0) + 1
        n_ok += 1

    print(
        f"  File stats: total_lines={n_total_lines}, blank_lines={n_blank_lines}",
        flush=True,
    )
    print(
        f"  Summary: ok={n_ok}, parse_errors={n_bad_parse}, "
        f"structure_mismatch={n_mismatch_structure}, explicit_mismatch={n_mismatch_explicit}, "
        f"missing_file={n_missing_file if check_files else 'n/a'}",
        flush=True,
    )
    print(f"  Class counts (ok rows): {class_counts}", flush=True)
    if n_blank_lines:
        print(
            "  [WARN] Blank lines in txt: Fish_Folder still reads them as empty paths — remove them.",
            flush=True,
        )

    total_bad = (
        n_bad_parse
        + n_mismatch_structure
        + n_mismatch_explicit
        + (n_missing_file if check_files else 0)
    )
    if total_bad == 0:
        print(f"  OK — {txt_path!r}", flush=True)
        return True

    print(f"  FAILED — {total_bad} problem(s).", flush=True)
    return False


def verify_txt_files(
    paths: Sequence[str],
    classes: Sequence[str] = DEFAULT_CLASSES,
    max_print: int = 80,
    check_files: bool = False,
    repo_root: str = "",
) -> bool:
    ok_all = True
    for p in paths:
        if not p:
            continue
        if not verify_txt_file(
            p,
            classes=classes,
            max_print=max_print,
            check_files=check_files,
            repo_root=repo_root,
        ):
            ok_all = False
    return ok_all


def main_cli(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Verify Fish txt manifests: parent-folder gender token vs path structure "
        "(Female/Male) and optional numeric column."
    )
    parser.add_argument(
        "txt_files",
        nargs="+",
        help="One or more train_val_data.txt / test_data.txt paths",
    )
    parser.add_argument(
        "--max-print",
        type=int,
        default=100,
        help="Max error lines to print per category (default 100)",
    )
    parser.add_argument(
        "--check-files",
        action="store_true",
        help="Verify each image path exists (use --repo-root if paths are relative)",
    )
    parser.add_argument(
        "--repo-root",
        type=str,
        default="",
        help="Prepend this directory for relative paths (e.g. project root)",
    )
    args = parser.parse_args(argv)
    ok = verify_txt_files(
        args.txt_files,
        max_print=args.max_print,
        check_files=args.check_files,
        repo_root=args.repo_root or "",
    )
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main_cli())
