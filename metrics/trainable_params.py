"""Post-hoc trainable-parameter accounting for classifier_fish and prototree runs.

No model weights are downloaded or loaded — architecture is sufficient for counts.

Public API:
    count_classifier_fish(run_dir) -> dict
    count_prototree(run_dir)       -> list[dict]  (1 item normally, 2 for two-phase schedule)
"""

import json
import os
import pickle
import sys

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

# Last Conv2d out_channels that feeds into the ProtoTree _add_on (kernel=1, bias=False)
_PROTOTREE_IN_CHANNELS = {
    "resnet50": 2048,
    "resnet50_inat": 2048,
    "densenet121": 1024,
    "vgg16": 512,
}

# ResNet50 layer4.2 (Bottleneck): params trainable in phase-1 of two-phase schedule.
# Convs have bias=False; BN has weight + bias.
# conv1(2048→512) bn1(512) conv2(512→512,3x3) bn2(512) conv3(512→2048) bn3(2048)
_RESNET50_LAYER4_2_PARAMS = (
    512 * 2048          # conv1 weight
    + 512 + 512         # bn1 weight + bias
    + 512 * 512 * 9     # conv2 weight
    + 512 + 512         # bn2 weight + bias
    + 2048 * 512        # conv3 weight
    + 2048 + 2048       # bn3 weight + bias
)  # = 4,462,592


def count_classifier_fish(run_dir: str) -> dict:
    """
    Read args.json, build the torchvision backbone with random weights (no download),
    apply --train_head_only freezing, and count total + trainable parameters.
    """
    args_path = os.path.join(run_dir, "args.json")
    if not os.path.exists(args_path):
        raise FileNotFoundError(f"args.json not found: {args_path}")

    with open(args_path) as f:
        a = json.load(f)

    backbone = a["backbone"]
    train_head_only = bool(a.get("train_head_only", False))

    from main_classifier_fish import apply_train_head_only, build_model

    model = build_model(backbone, 2, pretrained=False)
    if train_head_only:
        apply_train_head_only(model, backbone)

    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)

    # Leaf-level module names where every direct param is trainable
    trainable_mods = [
        name
        for name, m in model.named_modules()
        if (
            list(m.parameters(recurse=False))
            and all(p.requires_grad for p in m.parameters(recurse=False))
        )
    ]

    return {
        "backbone": backbone,
        "train_head_only": train_head_only,
        "total_params": total,
        "trainable_params": trainable,
        "trainable_pct": trainable / total if total else 0.0,
        "trainable_modules": trainable_mods if total != trainable else ["all"],
    }


def count_prototree(run_dir: str) -> list:
    """
    Compute trainable params analytically from metadata/args.pickle.

    Returns a list of phase dicts.  Keys per dict:
        label           str   short identifier for the phase
        trainable_params int
        trainable_modules list[str]

    Normally one dict (prototree_only); two dicts when schedule_last_conv_then_prototree
    is active and freeze_epochs > 0.
    """
    pickle_path = os.path.join(run_dir, "metadata", "args.pickle")
    if not os.path.exists(pickle_path):
        raise FileNotFoundError(f"args.pickle not found: {pickle_path}")

    with open(pickle_path, "rb") as f:
        args = pickle.load(f)

    net_name = str(getattr(args, "net", "resnet50"))
    num_features = int(getattr(args, "num_features", 256))
    depth = int(getattr(args, "depth", 9))
    W1 = int(getattr(args, "W1", 1))
    H1 = int(getattr(args, "H1", 1))
    freeze_epochs = int(getattr(args, "freeze_epochs", 100))
    schedule = bool(getattr(args, "schedule_last_conv_then_prototree", False))
    disable_df = bool(getattr(args, "disable_derivative_free_leaf_optim", False))
    num_classes = int(getattr(args, "num_classes", 2))

    in_ch = _PROTOTREE_IN_CHANNELS.get(net_name)
    if in_ch is None:
        raise ValueError(f"Unknown backbone '{net_name}' — add to _PROTOTREE_IN_CHANNELS")

    # _add_on: Conv2d(in_ch, num_features, kernel_size=1, bias=False)
    add_on_params = in_ch * num_features
    # prototype_layer: num_prototypes × num_features × W1 × H1
    num_prototypes = (2 ** depth) - 1
    prototype_params = num_prototypes * num_features * W1 * H1
    # leaf dist_params (only when derivative-free optim is disabled)
    num_leaves = 2 ** depth
    dist_params_count = num_leaves * num_classes if disable_df else 0

    prototree_head_total = add_on_params + prototype_params + dist_params_count
    prototree_head_mods = ["_add_on", "prototype_layer"] + (
        ["leaves._dist_params"] if disable_df else []
    )

    results = []

    if schedule and ("resnet50" in net_name) and freeze_epochs > 0:
        results.append({
            "label": "phase1_layer4_2_only",
            "trainable_params": _RESNET50_LAYER4_2_PARAMS,
            "trainable_modules": ["_net.layer4.2"],
        })

    label = "phase2_prototree_head" if results else "prototree_head_only"
    results.append({
        "label": label,
        "trainable_params": prototree_head_total,
        "trainable_modules": prototree_head_mods,
    })

    return results
