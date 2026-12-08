#!/usr/bin/env python3
"""CLI wrapper: verify Fish gender labels in txt manifests (no training)."""
import os
import sys

_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_PROTOTREE = os.path.join(_REPO, "models", "ProtoTree")
if _PROTOTREE not in sys.path:
    sys.path.insert(0, _PROTOTREE)

from util.diagnose_fish_labels import main_cli  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main_cli())
