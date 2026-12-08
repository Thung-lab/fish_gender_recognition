"""Print Accuracy / Precision / Recall / F1 from saved test confusion matrices.

No re-run required. Reads <run>/confusion_matrix_best_cv.npy under log/prototree/.
Class index: 0=Female, 1=Male (Fish_Folder convention).
Values are rounded with round-half-up (四舍五入) to NDIGITS decimals.
"""

import os
from decimal import Decimal, ROUND_HALF_UP

import numpy as np

LOG_ROOT = "log/prototree"
CM_NAME = "confusion_matrix_best_cv.npy"
CLASSES = ["Female", "Male"]
NDIGITS = 6
_QUANT = Decimal(10) ** -NDIGITS


def round_half_up(x):
    return float(Decimal(repr(float(x))).quantize(_QUANT, rounding=ROUND_HALF_UP))


def fmt(x):
    return f"{round_half_up(x):.{NDIGITS}f}"


def metrics_from_cm(cm):
    cm = np.asarray(cm, dtype=np.float64)
    n = cm.sum()
    tp = np.diag(cm)
    support = cm.sum(axis=1)            # per-true-class
    pred_tot = cm.sum(axis=0)           # per-predicted-class
    with np.errstate(divide="ignore", invalid="ignore"):
        precision = np.where(pred_tot > 0, tp / np.maximum(pred_tot, 1), 0.0)
        recall = np.where(support > 0, tp / np.maximum(support, 1), 0.0)
        denom = precision + recall
        f1 = np.where(denom > 0, 2 * precision * recall / np.maximum(denom, 1e-12), 0.0)
    accuracy = float(tp.sum() / n) if n else 0.0
    return accuracy, precision, recall, f1


def main():
    runs = sorted(os.listdir(LOG_ROOT)) if os.path.isdir(LOG_ROOT) else []
    found = 0
    for name in runs:
        cm_path = os.path.join(LOG_ROOT, name, CM_NAME)
        if not os.path.exists(cm_path):
            continue
        cm = np.load(cm_path)
        if cm.shape != (2, 2):
            continue
        acc, p, r, f1 = metrics_from_cm(cm)
        found += 1
        print(f"\n[{name}]   n={int(cm.sum())}")
        print(f"  accuracy        : {fmt(acc)}")
        for i, c in enumerate(CLASSES):
            print(f"  {c:<7} P/R/F1   : {fmt(p[i])}  {fmt(r[i])}  {fmt(f1[i])}")
        print(f"  macro    P/R/F1 : {fmt(p.mean())}  {fmt(r.mean())}  {fmt(f1.mean())}")
    if not found:
        print(f"No {CM_NAME} found under {LOG_ROOT}/")


if __name__ == "__main__":
    main()
