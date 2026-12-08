"""
Publication-style train / validation curves from `log_epoch_overview.csv`.

In K-fold training, the ``test_acc`` / ``valid_acc`` column is the mean validation
accuracy across folds (not the held-out test set).

For a fair train vs validation comparison, the primary **train** curve uses
``mean_train_acc_evalmode`` (eval mode + deterministic eval transforms on the
training fold). The optional dashed line shows ``mean_train_acc`` (augmented,
train mode), which is not directly comparable to validation.
"""
from __future__ import annotations

import csv
import os
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Tuple

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


# Okabe–Ito (colorblind-friendly)
_COLOR_VALID = "#0072B2"  # blue
_COLOR_TRAIN_EVAL = "#D55E00"  # vermillion — primary train (comparable to val)
_COLOR_TRAIN_AUG = "#CC79A7"  # reddish purple — augmented train (reference only)
_COLOR_LOSS = "#009E73"  # bluish green


def _conference_rcparams() -> Dict[str, Any]:
    return {
        "figure.dpi": 120,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif", "Nimbus Roman", "Bitstream Charter", "serif"],
        "mathtext.fontset": "dejavuserif",
        "axes.labelsize": 9,
        "axes.titlesize": 10,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 7.5,
        "axes.linewidth": 0.8,
        "lines.linewidth": 1.35,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.35,
        "grid.linewidth": 0.4,
        "grid.linestyle": "-",
    }


def _to_float(x: str) -> float:
    try:
        return float(x)
    except (TypeError, ValueError):
        return float("nan")


def _cell(row: Mapping[str, str], *keys: str) -> str:
    """First non-empty value among keys, else 'nan'."""
    for k in keys:
        if k not in row:
            continue
        v = row[k]
        if v is not None and str(v).strip() != "":
            return str(v)
    return "nan"


@dataclass
class EpochOverviewSeries:
    """Arrays aligned by epoch row from ``log_epoch_overview.csv``."""

    epoch: np.ndarray
    valid_acc: np.ndarray
    train_acc_eval: np.ndarray
    train_acc_aug: np.ndarray
    train_loss: np.ndarray


def load_log_epoch_overview_csv(csv_path: str) -> EpochOverviewSeries:
    """
    Load metrics from ``log_epoch_overview.csv``.

    Supports column names from K-fold scripts:

    - Validation: ``valid_acc`` or legacy ``test_acc``
    - Train (eval, comparable to val): ``train_acc_eval`` or ``mean_train_acc_evalmode``
    - Train (augmented): ``train_acc_augmented`` or ``mean_train_acc``
    - Loss: ``train_loss`` or ``mean_train_crossentropy_loss_during_epoch``
    """
    epochs: List[int] = []
    valid: List[float] = []
    train_eval: List[float] = []
    train_aug: List[float] = []
    train_loss: List[float] = []

    with open(csv_path, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            epochs.append(int(row["epoch"]))
            valid.append(_to_float(_cell(row, "valid_acc", "test_acc")))
            train_eval.append(_to_float(_cell(row, "train_acc_eval", "mean_train_acc_evalmode")))
            train_aug.append(_to_float(_cell(row, "train_acc_augmented", "mean_train_acc")))
            train_loss.append(_to_float(_cell(row, "train_loss", "mean_train_crossentropy_loss_during_epoch")))

    return EpochOverviewSeries(
        epoch=np.asarray(epochs, dtype=np.float64),
        valid_acc=np.asarray(valid, dtype=np.float64),
        train_acc_eval=np.asarray(train_eval, dtype=np.float64),
        train_acc_aug=np.asarray(train_aug, dtype=np.float64),
        train_loss=np.asarray(train_loss, dtype=np.float64),
    )


def load_log_epoch_overview_csv_legacy(
    csv_path: str,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Backward-compatible: returns (epoch, valid_acc, train_acc_primary, train_loss)
    where ``train_acc_primary`` prefers eval-mode train accuracy when present.
    """
    s = load_log_epoch_overview_csv(csv_path)
    primary = np.where(np.isfinite(s.train_acc_eval), s.train_acc_eval, s.train_acc_aug)
    return s.epoch, s.valid_acc, primary, s.train_loss


def _build_accuracy_figure(
    series: EpochOverviewSeries,
    *,
    valid_column_label: str = "Validation (K-fold mean)",
    title: Optional[str] = None,
    figsize_inches: Tuple[float, float] = (3.45, 2.6),
) -> Tuple[plt.Figure, plt.Axes]:
    """Accuracy only: valid vs train (eval) and optional train (augmented)."""
    m_valid = np.isfinite(series.valid_acc)
    m_te = np.isfinite(series.train_acc_eval)
    m_ta = np.isfinite(series.train_acc_aug)
    has_eval = np.any(m_te)
    has_aug = np.any(m_ta)

    fig, ax_acc = plt.subplots(1, 1, figsize=figsize_inches, constrained_layout=True)

    if has_eval:
        ax_acc.plot(
            series.epoch[m_te],
            series.train_acc_eval[m_te],
            color=_COLOR_TRAIN_EVAL,
            label="Train acc. (eval, same preprocessing as val)",
            marker="o",
            markersize=2.5,
            linestyle="-",
        )
    elif has_aug:
        ax_acc.plot(
            series.epoch[m_ta],
            series.train_acc_aug[m_ta],
            color=_COLOR_TRAIN_EVAL,
            label="Train acc.",
            marker="o",
            markersize=2.5,
            linestyle="-",
        )

    if has_eval and has_aug and np.any(m_te & m_ta):
        ax_acc.plot(
            series.epoch[m_ta],
            series.train_acc_aug[m_ta],
            color=_COLOR_TRAIN_AUG,
            label="Train acc. (augmented, train mode)",
            marker=".",
            markersize=2.0,
            linestyle="--",
            alpha=0.9,
        )

    if np.any(m_valid):
        ax_acc.plot(
            series.epoch[m_valid],
            series.valid_acc[m_valid],
            color=_COLOR_VALID,
            label=valid_column_label,
            marker="s",
            markersize=2.5,
            linestyle="-",
        )

    ax_acc.set_ylabel("Accuracy")
    ax_acc.set_xlabel("Epoch")
    ax_acc.set_ylim(0.0, 1.02)
    ax_acc.legend(loc="lower right", framealpha=0.95)
    if title:
        ax_acc.set_title(title)
    return fig, ax_acc


def _build_train_valid_figure(
    series: EpochOverviewSeries,
    *,
    valid_column_label: str = "Validation (K-fold mean)",
    title: Optional[str] = None,
    figsize_inches: Tuple[float, float] = (3.45, 4.0),
) -> Tuple[plt.Figure, plt.Axes, plt.Axes]:
    """Stacked: accuracy panel + loss panel."""
    m_valid = np.isfinite(series.valid_acc)
    m_te = np.isfinite(series.train_acc_eval)
    m_ta = np.isfinite(series.train_acc_aug)
    m_loss = np.isfinite(series.train_loss)
    has_eval = np.any(m_te)
    has_aug = np.any(m_ta)

    fig, (ax_acc, ax_loss) = plt.subplots(
        2, 1, figsize=figsize_inches, sharex=True, constrained_layout=True
    )

    if has_eval:
        ax_acc.plot(
            series.epoch[m_te],
            series.train_acc_eval[m_te],
            color=_COLOR_TRAIN_EVAL,
            label="Train acc. (eval, same preprocessing as val)",
            marker="o",
            markersize=2.5,
            linestyle="-",
        )
    elif has_aug:
        ax_acc.plot(
            series.epoch[m_ta],
            series.train_acc_aug[m_ta],
            color=_COLOR_TRAIN_EVAL,
            label="Train acc.",
            marker="o",
            markersize=2.5,
            linestyle="-",
        )

    if has_eval and has_aug and np.any(m_te & m_ta):
        ax_acc.plot(
            series.epoch[m_ta],
            series.train_acc_aug[m_ta],
            color=_COLOR_TRAIN_AUG,
            label="Train acc. (augmented, train mode)",
            marker=".",
            markersize=2.0,
            linestyle="--",
            alpha=0.9,
        )

    if np.any(m_valid):
        ax_acc.plot(
            series.epoch[m_valid],
            series.valid_acc[m_valid],
            color=_COLOR_VALID,
            label=valid_column_label,
            marker="s",
            markersize=2.5,
            linestyle="-",
        )

    ax_acc.set_ylabel("Accuracy")
    ax_acc.set_ylim(0.0, 1.02)
    ax_acc.legend(loc="lower right", framealpha=0.95)
    if title:
        ax_acc.set_title(title)

    if np.any(m_loss):
        ax_loss.plot(
            series.epoch[m_loss],
            series.train_loss[m_loss],
            color=_COLOR_LOSS,
            label="Train loss (mean)",
            marker="o",
            markersize=2.5,
            linestyle="-",
        )
    ax_loss.set_xlabel("Epoch")
    ax_loss.set_ylabel("Cross-entropy loss")
    ax_loss.legend(loc="upper right", framealpha=0.95)

    fig.align_ylabels([ax_acc, ax_loss])
    return fig, ax_acc, ax_loss


def plot_prototree_training_curves(
    log_epoch_overview_csv: str,
    out_path: Optional[str] = None,
    *,
    valid_column_label: str = "Validation (K-fold mean)",
    title: Optional[str] = None,
    figsize_inches: Tuple[float, float] = (3.45, 4.0),
) -> str:
    """
    Plot train accuracy, validation accuracy, and train loss vs epoch (two stacked panels).

    Parameters
    ----------
    log_epoch_overview_csv
        Path to `log_epoch_overview.csv` under a run directory.
    out_path
        Output file path (.pdf or .png). If None, writes alongside CSV as
        ``train_valid_curves.pdf``.

    Returns
    -------
    str
        Path to the saved figure (PDF preferred for papers).
    """
    if not os.path.isfile(log_epoch_overview_csv):
        raise FileNotFoundError(log_epoch_overview_csv)

    series = load_log_epoch_overview_csv(log_epoch_overview_csv)

    if out_path is None:
        base = os.path.dirname(os.path.abspath(log_epoch_overview_csv))
        out_path = os.path.join(base, "train_valid_curves.pdf")

    parent = os.path.dirname(os.path.abspath(out_path))
    if parent:
        os.makedirs(parent, exist_ok=True)

    with mpl.rc_context(_conference_rcparams()):
        fig, _, _ = _build_train_valid_figure(
            series,
            valid_column_label=valid_column_label,
            title=title,
            figsize_inches=figsize_inches,
        )
        ext = os.path.splitext(out_path)[1].lower()
        if ext == ".pdf":
            fig.savefig(out_path, format="pdf")
        elif ext in (".png", ".svg", ".eps"):
            fig.savefig(out_path, format=ext[1:])
        else:
            fig.savefig(out_path)
        plt.close(fig)

    return out_path


def save_train_valid_curves_for_run(
    log_dir: str,
    *,
    out_pdf: Optional[str] = None,
    out_png: Optional[str] = None,
    out_accuracy_pdf: Optional[str] = None,
    out_accuracy_png: Optional[str] = None,
    valid_column_label: str = "Validation (K-fold mean)",
    title: Optional[str] = None,
    figsize_inches: Tuple[float, float] = (3.45, 4.0),
    figsize_accuracy_inches: Tuple[float, float] = (3.45, 2.6),
) -> Tuple[str, str, str, str]:
    """
    Build figures and save PDF + PNG for train/valid/loss, and accuracy-only curves.

    Reads ``<log_dir>/log_epoch_overview.csv``. Default outputs:

    - ``train_valid_curves.pdf`` / ``train_valid_curves.png`` — accuracy + loss
    - ``accuracy_curves.pdf`` / ``accuracy_curves.png`` — accuracy only (comparable metrics)

    Returns
    -------
    (pdf_path, png_path, acc_pdf_path, acc_png_path)
    """
    csv_path = os.path.join(log_dir, "log_epoch_overview.csv")
    if not os.path.isfile(csv_path):
        raise FileNotFoundError(csv_path)

    series = load_log_epoch_overview_csv(csv_path)
    pdf_path = out_pdf or os.path.join(log_dir, "train_valid_curves.pdf")
    png_path = out_png or os.path.join(log_dir, "train_valid_curves.png")
    acc_pdf = out_accuracy_pdf or os.path.join(log_dir, "accuracy_curves.pdf")
    acc_png = out_accuracy_png or os.path.join(log_dir, "accuracy_curves.png")

    with mpl.rc_context(_conference_rcparams()):
        fig, _, _ = _build_train_valid_figure(
            series,
            valid_column_label=valid_column_label,
            title=title,
            figsize_inches=figsize_inches,
        )
        fig.savefig(pdf_path, format="pdf")
        fig.savefig(png_path, format="png")
        plt.close(fig)

        fig_a, _ = _build_accuracy_figure(
            series,
            valid_column_label=valid_column_label,
            title=title,
            figsize_inches=figsize_accuracy_inches,
        )
        fig_a.savefig(acc_pdf, format="pdf")
        fig_a.savefig(acc_png, format="png")
        plt.close(fig_a)

    return pdf_path, png_path, acc_pdf, acc_png


def plot_prototree_training_curves_dual(
    log_epoch_overview_csv: str,
    out_pdf: Optional[str] = None,
    out_png: Optional[str] = None,
    **kwargs: Any,
) -> Tuple[str, str]:
    """
    Save both vector (PDF) and raster (PNG) next to the CSV (or at custom paths).

    Returns (pdf_path, png_path).
    """
    log_dir = os.path.dirname(os.path.abspath(log_epoch_overview_csv))
    p1, p2, _, _ = save_train_valid_curves_for_run(log_dir, out_pdf=out_pdf, out_png=out_png, **kwargs)
    return p1, p2


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Plot ProtoTree train/valid curves from log_epoch_overview.csv")
    parser.add_argument("csv", help="Path to log_epoch_overview.csv")
    parser.add_argument("-o", "--out", default="", help="Output path (.pdf or .png); default: next to CSV")
    parser.add_argument("--both", action="store_true", help="Write both PDF and PNG")
    args = parser.parse_args()

    if args.both:
        log_dir = os.path.dirname(os.path.abspath(args.csv)) or "."
        p1, p2, p3, p4 = save_train_valid_curves_for_run(log_dir)
        print(f"Wrote {p1}\n{p2}\n{p3}\n{p4}")
    else:
        out = args.out or None
        p = plot_prototree_training_curves(args.csv, out)
        print(f"Wrote {p}")


if __name__ == "__main__":
    main()
