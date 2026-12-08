"""Save Accuracy / Precision / Recall / F1 to each ProtoTree run folder.

Walks log/prototree/<run>/confusion_matrix_<variant>.npy, computes per-class
+ macro + weighted metrics for every variant present, and writes them to
log/prototree/<run>/test_metrics.txt.

Also appends a [trainable_params] block derived from args.json (classifier_fish)
or metadata/args.pickle (prototree) — no model reload needed.

No model re-run for metrics. Round-half-up (四舍五入) to 6 decimals.
Class index: 0=Female, 1=Male (Fish_Folder convention).
"""

import os
import sys
from decimal import Decimal, ROUND_HALF_UP

import numpy as np

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

try:
    from metrics.trainable_params import count_classifier_fish, count_prototree
    _TRAINABLE_PARAMS_AVAILABLE = True
except Exception as _tp_err:
    _TRAINABLE_PARAMS_AVAILABLE = False
    _TP_ERR_MSG = str(_tp_err)

LOG_ROOTS = ["log/prototree", "log/classifier_fish"]
OUT_NAME = "test_metrics.txt"
VARIANTS = [
    "best_cv",
    "pruned",
    "pruned_and_projected",
    "pruned_and_projected_greedy",
    "pruned_and_projected_sample_max",
    "forward_test",
]
NDIGITS = 6
_QUANT = Decimal(10) ** -NDIGITS


def rhu(x):
    return float(Decimal(repr(float(x))).quantize(_QUANT, rounding=ROUND_HALF_UP))


def fmt(x):
    return f"{rhu(x):.{NDIGITS}f}"


def metrics_from_cm(cm):
    cm = np.asarray(cm, dtype=np.float64)
    n = cm.sum()
    tp = np.diag(cm)
    sup = cm.sum(axis=1)
    pt = cm.sum(axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        P = np.where(pt > 0, tp / np.maximum(pt, 1), 0.0)
        R = np.where(sup > 0, tp / np.maximum(sup, 1), 0.0)
        F = np.where(P + R > 0, 2 * P * R / np.maximum(P + R, 1e-12), 0.0)
    acc = float(tp.sum() / n) if n else 0.0
    if sup.sum() > 0:
        w = sup / sup.sum()
        wP, wR, wF = float((P * w).sum()), float((R * w).sum()), float((F * w).sum())
    else:
        wP = wR = wF = 0.0
    return {
        "n_samples": int(n),
        "support_female": int(sup[0]),
        "support_male": int(sup[1]),
        "accuracy": acc,
        "precision_female": float(P[0]),
        "precision_male": float(P[1]),
        "recall_female": float(R[0]),
        "recall_male": float(R[1]),
        "f1_female": float(F[0]),
        "f1_male": float(F[1]),
        "macro_precision": float(P.mean()),
        "macro_recall": float(R.mean()),
        "macro_f1": float(F.mean()),
        "weighted_precision": wP,
        "weighted_recall": wR,
        "weighted_f1": wF,
    }


def render_block(variant, m):
    lines = [f"[{variant}]"]
    int_keys = {"n_samples", "support_female", "support_male"}
    for k, v in m.items():
        if k in int_keys:
            lines.append(f"{k}: {v}")
        else:
            lines.append(f"{k}: {fmt(v)}")
    return "\n".join(lines)


def _render_trainable_classifier_fish(info: dict) -> str:
    lines = ["[trainable_params]"]
    lines.append(f"backbone: {info['backbone']}")
    lines.append(f"train_head_only: {info['train_head_only']}")
    lines.append(f"total_params: {info['total_params']}")
    lines.append(f"trainable_params: {info['trainable_params']}")
    lines.append(f"trainable_pct: {fmt(info['trainable_pct'])}")
    lines.append(f"trainable_modules: {', '.join(info['trainable_modules'])}")
    return "\n".join(lines)


def _render_trainable_prototree(phases: list) -> str:
    lines = ["[trainable_params]"]
    for ph in phases:
        prefix = ph["label"]
        lines.append(f"{prefix}_trainable_params: {ph['trainable_params']}")
        lines.append(f"{prefix}_trainable_modules: {', '.join(ph['trainable_modules'])}")
    return "\n".join(lines)


def _get_trainable_block(run_dir: str, log_root: str) -> str:
    if not _TRAINABLE_PARAMS_AVAILABLE:
        return f"[trainable_params]\nERROR: trainable_params module unavailable: {_TP_ERR_MSG}"
    try:
        if "classifier_fish" in log_root:
            return _render_trainable_classifier_fish(count_classifier_fish(run_dir))
        else:
            return _render_trainable_prototree(count_prototree(run_dir))
    except Exception as exc:
        return f"[trainable_params]\nERROR: {exc}"


def main():
    n_runs = 0
    n_written = 0
    for log_root in LOG_ROOTS:
        if not os.path.isdir(log_root):
            print(f"log_root not found (skipping): {log_root}")
            continue
        for run in sorted(os.listdir(log_root)):
            rd = os.path.join(log_root, run)
            if not os.path.isdir(rd):
                continue
            n_runs += 1
            blocks = []
            for v in VARIANTS:
                p = os.path.join(rd, f"confusion_matrix_{v}.npy")
                if not os.path.exists(p):
                    continue
                try:
                    cm = np.load(p)
                except Exception as exc:
                    blocks.append(f"[{v}]\nERROR loading {p}: {exc}")
                    continue
                if cm.shape != (2, 2):
                    blocks.append(f"[{v}]\nSKIP shape={cm.shape}")
                    continue
                blocks.append(render_block(v, metrics_from_cm(cm)))
            if not blocks:
                continue
            blocks.append(_get_trainable_block(rd, log_root))
            out_path = os.path.join(rd, OUT_NAME)
            header = (
                f"# test_metrics for {run}\n"
                f"# computed from confusion_matrix_<variant>.npy (no model re-run)\n"
                f"# class index: 0=Female, 1=Male\n"
                f"# rounding: round-half-up (四舍五入) to {NDIGITS} decimals\n"
            )
            with open(out_path, "w") as f:
                f.write(header)
                f.write("\n\n".join(blocks))
                f.write("\n")
            n_written += 1
            print(f"wrote {out_path}  ({len(blocks)} variant(s))")
    print(f"\nTotal: scanned {n_runs} run(s), wrote {n_written} {OUT_NAME} file(s).")


if __name__ == "__main__":
    main()
