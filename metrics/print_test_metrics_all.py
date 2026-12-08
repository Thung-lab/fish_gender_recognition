"""Print Accuracy / Precision / Recall / F1 across all CM variants of all runs.

Walks log/prototree/<run>/confusion_matrix_<variant>.npy, computes per-class
and macro metrics for every variant present, prints one row per (run, variant).
Round-half-up (四舍五入) to 4 decimals.
Class index: 0=Female, 1=Male.
"""

import os
from decimal import Decimal, ROUND_HALF_UP

import numpy as np

LOG_ROOT = "log/prototree"
VARIANTS = [
    "best_cv",
    "pruned",
    "pruned_and_projected",
    "pruned_and_projected_greedy",
    "pruned_and_projected_sample_max",
]
NDIGITS = 4
_QUANT = Decimal(10) ** -NDIGITS


def rhu(x):
    return float(Decimal(repr(float(x))).quantize(_QUANT, rounding=ROUND_HALF_UP))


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
    return n, acc, P, R, F


def main():
    header = (
        f"{'run_id':<32} {'variant':<32} {'n':>4}  {'acc':>6}  "
        f"{'P_F':>6} {'R_F':>6} {'F1_F':>6}  "
        f"{'P_M':>6} {'R_M':>6} {'F1_M':>6}  "
        f"{'macroP':>6} {'macroR':>6} {'macroF1':>7}"
    )
    print(header)
    print("-" * len(header))
    if not os.path.isdir(LOG_ROOT):
        print(f"log_root not found: {LOG_ROOT}")
        return
    for run in sorted(os.listdir(LOG_ROOT)):
        rd = os.path.join(LOG_ROOT, run)
        if not os.path.isdir(rd):
            continue
        for v in VARIANTS:
            p = os.path.join(rd, f"confusion_matrix_{v}.npy")
            if not os.path.exists(p):
                continue
            try:
                cm = np.load(p)
            except Exception:
                continue
            if cm.shape != (2, 2):
                continue
            n, acc, P, R, F = metrics_from_cm(cm)
            print(
                f"{run:<32} {v:<32} {int(n):>4}  "
                f"{rhu(acc):>6.4f}  "
                f"{rhu(P[0]):>6.4f} {rhu(R[0]):>6.4f} {rhu(F[0]):>6.4f}  "
                f"{rhu(P[1]):>6.4f} {rhu(R[1]):>6.4f} {rhu(F[1]):>6.4f}  "
                f"{rhu(P.mean()):>6.4f} {rhu(R.mean()):>6.4f} {rhu(F.mean()):>7.4f}"
            )


if __name__ == "__main__":
    main()
