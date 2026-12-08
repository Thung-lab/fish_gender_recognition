"""Compute and save classifier head parameter breakdown for all 7 classifier_fish backbones.

Outputs:
  metrics/classifier_head_params.csv  — one row per backbone
  stdout                              — aligned text table

Columns: backbone, head_attr, backbone_params, head_params, total_params,
         head_linear_breakdown
"""

import csv
import os
import sys

import torch.nn as nn

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from main_classifier_fish import _convnext_cls_attr_name, build_model  # noqa: E402

BACKBONES = [
    "vgg16",
    "alexnet",
    "resnet50",
    "densenet121",
    "efficientnet_b0",
    "googlenet",
    "convnext_base",
]
NUM_CLASSES = 2
OUT_CSV = os.path.join(_REPO_ROOT, "metrics", "classifier_head_params.csv")
FIELDNAMES = [
    "backbone",
    "head_attr",
    "backbone_params",
    "head_params",
    "total_params",
    "head_linear_breakdown",
]


def _get_head(model: nn.Module, backbone: str):
    """Return (attr_name, head_module)."""
    if backbone in ("resnet50", "googlenet"):
        return "fc", model.fc
    if backbone == "convnext_base":
        name = _convnext_cls_attr_name(model)
        return name, getattr(model, name)
    return "classifier", model.classifier


def _linear_breakdown(head: nn.Module) -> str:
    parts = []
    for _, m in head.named_modules():
        if isinstance(m, nn.Linear):
            w = m.in_features * m.out_features
            b = m.out_features if m.bias is not None else 0
            parts.append(
                f"Linear({m.in_features},{m.out_features}):{w}+{b}={w + b}"
            )
    return "; ".join(parts)


def process_backbone(backbone: str) -> dict:
    model = build_model(backbone, NUM_CLASSES, pretrained=False)
    model.eval()

    head_attr, head = _get_head(model, backbone)

    head_params = sum(p.numel() for p in head.parameters())
    total_params = sum(p.numel() for p in model.parameters())
    backbone_params = total_params - head_params

    return {
        "backbone": backbone,
        "head_attr": head_attr,
        "backbone_params": backbone_params,
        "head_params": head_params,
        "total_params": total_params,
        "head_linear_breakdown": _linear_breakdown(head),
    }


def main():
    rows = []
    for bb in BACKBONES:
        print(f"processing {bb} ...", flush=True)
        rows.append(process_backbone(bb))

    with open(OUT_CSV, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nwrote {OUT_CSV}\n")

    # Print aligned table
    formatted = [
        {
            "backbone": r["backbone"],
            "head_attr": r["head_attr"],
            "backbone_params": f"{r['backbone_params']:,}",
            "head_params": f"{r['head_params']:,}",
            "total_params": f"{r['total_params']:,}",
            "head_linear_breakdown": r["head_linear_breakdown"],
        }
        for r in rows
    ]
    keys = FIELDNAMES[:5]
    col_w = [max(len(FIELDNAMES[i]), max(len(fr[keys[i]]) for fr in formatted)) for i in range(5)]
    header = "  ".join(f"{FIELDNAMES[i]:<{col_w[i]}}" for i in range(5))
    sep = "  ".join("-" * col_w[i] for i in range(5))
    print(header)
    print(sep)
    for fr in formatted:
        print("  ".join(f"{fr[keys[i]]:<{col_w[i]}}" for i in range(5)))
        print(f"    {fr['head_linear_breakdown']}")
        print()


if __name__ == "__main__":
    main()
