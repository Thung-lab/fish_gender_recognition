"""
Delta Smelt gender (Female / Male) — standard CNN classifier (torchvision).

实验与论文讨论中对齐的设定 (design aligned with manuscript / reviewer discussion)
---------------------------------------------------------------------------
- 与 ProtoTree / FishProtoNet 对比时：本脚本为「纯分类基线」，无原型树、无可解释性分支。
- 与 LangSAM / 掩膜输入对比时：数据管线使用 Fish_Folder + use_lang_sam=False，仅原图 RGB，
  不读 segmentation JSON，便于写「原图端到端分类」基线。
- 与「经典 ResNet 骨干」讨论时：可用 efficientnet_b0 或 convnext_tiny / convnext_base 作为较新
  ImageNet 预训练骨干的对比实验（审稿人常问 modern backbone）。
- 全量微调 vs 线性探测：默认优化整个网络；加 --train_head_only 时冻结 features、只训练
  最后一层 Linear，用于报告 linear probe 或减小过拟合时的对照。

Outputs: train → log_epoch.csv, args.json, run.log, discussion_notes.txt under log_dir.
          test → test_metrics.txt (accuracy, F1) next to best_model.pth.

Run from repository root:

  python main_classifier_fish.py --process train --backbone efficientnet_b0 \\
    --data_txt full --data_root data/txt_path_full --epochs 50 --batch_size 16

  # Linear probe (final FC only; backbone frozen)
  python main_classifier_fish.py --process train --backbone efficientnet_b0 \\
    --data_txt full --data_root data/txt_path_full --train_head_only

  python main_classifier_fish.py --process test --backbone efficientnet_b0 \\
    --data_txt full --data_root data/txt_path_full \\
    --checkpoint log/classifier_fish/<run_id>/best_model.pth
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.utils.data as Data
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
import torchvision.transforms as transforms

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_PROTOTREE_ROOT = os.path.join(_THIS_DIR, "models", "ProtoTree")
if _PROTOTREE_ROOT not in sys.path:
    sys.path.insert(0, _PROTOTREE_ROOT)

from util.load_fishdata_for_protontree_lang_sam import Fish_Folder  # noqa: E402
from util.seed import dataloader_worker_init_fn, set_seed  # noqa: E402


def _resolve_data_dir(repo_root: str, data_txt: str, data_root: str = "") -> str:
    if data_root:
        requested = data_root if os.path.isabs(data_root) else os.path.join(repo_root, data_root)
        if os.path.isdir(requested):
            return requested
        print(f"[WARN] data_root not found: {requested}. Falling back to auto-discovery.")
    candidates = [
        os.path.join(repo_root, "data", "data_path", f"txt_path_{data_txt}"),
        os.path.join(repo_root, "data", f"txt_path_{data_txt}"),
    ]
    for p in candidates:
        if os.path.isdir(p):
            return p
    raise FileNotFoundError(
        f"Could not locate data directory for data_txt='{data_txt}'. Tried: {candidates}."
    )


def _build_transforms() -> Tuple[transforms.Compose, transforms.Compose, transforms.Compose]:
    """Same preprocessing scale as fish_dataset_kfold (224, ImageNet norm)."""
    target_size = 224
    crop_rate = 0.8
    crop_size = int(crop_rate * target_size)
    means = [0.485, 0.456, 0.406]
    stds = [0.229, 0.224, 0.225]

    train_tf = transforms.Compose(
        [
            transforms.RandomRotation(15),
            transforms.RandomHorizontalFlip(0.5),
            transforms.RandomCrop(crop_size, padding=10),
            transforms.ToTensor(),
            transforms.Normalize(mean=means, std=stds),
            transforms.RandomErasing(p=0.5, scale=(0.01, 0.1), ratio=(0.1, 1), value=0, inplace=False),
        ]
    )
    val_tf = transforms.Compose(
        [
            transforms.CenterCrop(crop_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=means, std=stds),
        ]
    )
    test_tf = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(mean=means, std=stds),
        ]
    )
    return train_tf, val_tf, test_tf


def _make_fish_folder(path_file: str, transform, img_size: int = 224) -> Fish_Folder:
    return Fish_Folder(
        path_file=path_file,
        classes=["Female", "Male"],
        transform=transform,
        img_size=img_size,
        padding_color=(0, 0, 0),
        lang_sam_json_path=None,
        use_lang_sam=False,
        input_mode="original",
        blend_alpha=0.5,
        transform_rgba=None,
    )


def build_model(backbone: str, num_classes: int, pretrained: bool) -> nn.Module:
    if backbone == "efficientnet_b0":
        from torchvision.models import EfficientNet_B0_Weights, efficientnet_b0

        w = EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
        model = efficientnet_b0(weights=w)
        in_f = model.classifier[1].in_features
        model.classifier[1] = nn.Linear(in_f, num_classes)
        return model
    if backbone == "vgg16":
        from torchvision.models import VGG16_Weights, vgg16

        w = VGG16_Weights.IMAGENET1K_V1 if pretrained else None
        model = vgg16(weights=w)
        in_f = model.classifier[6].in_features
        model.classifier[6] = nn.Linear(in_f, num_classes)
        return model
    if backbone == "resnet50":
        from torchvision.models import ResNet50_Weights, resnet50

        w = ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
        model = resnet50(weights=w)
        in_f = model.fc.in_features
        model.fc = nn.Linear(in_f, num_classes)
        return model
    if backbone == "densenet121":
        from torchvision.models import DenseNet121_Weights, densenet121

        w = DenseNet121_Weights.IMAGENET1K_V1 if pretrained else None
        model = densenet121(weights=w)
        in_f = model.classifier.in_features
        model.classifier = nn.Linear(in_f, num_classes)
        return model
    if backbone == "alexnet":
        from torchvision.models import AlexNet_Weights, alexnet

        w = AlexNet_Weights.IMAGENET1K_V1 if pretrained else None
        model = alexnet(weights=w)
        in_f = model.classifier[6].in_features
        model.classifier[6] = nn.Linear(in_f, num_classes)
        return model
    if backbone == "googlenet":
        from torchvision.models import GoogLeNet_Weights, googlenet

        w = GoogLeNet_Weights.IMAGENET1K_V1 if pretrained else None
        model = googlenet(weights=w, aux_logits=False)
        in_f = model.fc.in_features
        model.fc = nn.Linear(in_f, num_classes)
        return model
    if backbone == "convnext_tiny":
        from torchvision.models import ConvNeXt_Tiny_Weights, convnext_tiny

        w = ConvNeXt_Tiny_Weights.IMAGENET1K_V1 if pretrained else None
        model = convnext_tiny(weights=w)
    elif backbone == "convnext_base":
        from torchvision.models import ConvNeXt_Base_Weights, convnext_base

        w = ConvNeXt_Base_Weights.IMAGENET1K_V1 if pretrained else None
        model = convnext_base(weights=w)
    else:
        raise ValueError(f"Unknown backbone: {backbone}")

    if backbone in ("convnext_tiny", "convnext_base"):
        _replace_convnext_final_linear(model, num_classes)
        return model


def _convnext_cls_attr_name(convnext: nn.Module) -> str:
    """torchvision ConvNeXt uses .head in some releases and .classifier in others."""
    if hasattr(convnext, "head") and convnext.head is not None:
        return "head"
    if hasattr(convnext, "classifier") and convnext.classifier is not None:
        return "classifier"
    raise RuntimeError(
        "ConvNeXt has neither .head nor .classifier; cannot replace final linear."
    )


def _replace_convnext_final_linear(model: nn.Module, num_classes: int) -> None:
    name = _convnext_cls_attr_name(model)
    parent = getattr(model, name)
    if isinstance(parent, nn.Linear):
        in_f = parent.in_features
        setattr(model, name, nn.Linear(in_f, num_classes))
        return
    last = parent[-1]
    if not isinstance(last, nn.Linear):
        raise RuntimeError("Unexpected ConvNeXt: final layer is not nn.Linear")
    in_f = last.in_features
    parent[-1] = nn.Linear(in_f, num_classes)


def _freeze_convnext_train_last_linear(model: nn.Module) -> None:
    for p in model.features.parameters():
        p.requires_grad = False
    name = _convnext_cls_attr_name(model)
    top = getattr(model, name)
    if isinstance(top, nn.Linear):
        for p in top.parameters():
            p.requires_grad = True
        return
    for p in top.parameters():
        p.requires_grad = False
    for p in top[-1].parameters():
        p.requires_grad = True


def apply_train_head_only(model: nn.Module, backbone: str) -> None:
    """Freeze convolutional trunk; train only the final Linear (Female/Male logits)."""
    if backbone == "efficientnet_b0":
        for p in model.features.parameters():
            p.requires_grad = False
        for p in model.classifier.parameters():
            p.requires_grad = False
        for p in model.classifier[1].parameters():
            p.requires_grad = True
        return
    if backbone == "vgg16":
        for p in model.parameters():
            p.requires_grad = False
        for p in model.classifier[6].parameters():
            p.requires_grad = True
        return
    if backbone == "resnet50":
        for p in model.parameters():
            p.requires_grad = False
        for p in model.fc.parameters():
            p.requires_grad = True
        return
    if backbone == "densenet121":
        for p in model.features.parameters():
            p.requires_grad = False
        for p in model.classifier.parameters():
            p.requires_grad = True
        return
    if backbone == "alexnet":
        for p in model.parameters():
            p.requires_grad = False
        for p in model.classifier[6].parameters():
            p.requires_grad = True
        return
    if backbone == "googlenet":
        for p in model.parameters():
            p.requires_grad = False
        for p in model.fc.parameters():
            p.requires_grad = True
        return
    if backbone in ("convnext_tiny", "convnext_base"):
        _freeze_convnext_train_last_linear(model)
        return
    raise ValueError(f"Unknown backbone: {backbone}")


def _iter_trainable_params(model: nn.Module):
    for p in model.parameters():
        if p.requires_grad:
            yield p


def train_one_epoch(
    model: nn.Module,
    loader: Data.DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> Tuple[float, float]:
    model.train()
    total_loss = 0.0
    n = 0
    correct = 0
    total = 0
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        logits = model(x)
        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()
        bs = x.size(0)
        total_loss += loss.item() * bs
        n += bs
        correct += (logits.argmax(1) == y).sum().item()
        total += bs
    return total_loss / max(n, 1), correct / max(total, 1)


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: Data.DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> Tuple[float, float]:
    model.eval()
    total_loss = 0.0
    n = 0
    correct = 0
    total = 0
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        logits = model(x)
        loss = criterion(logits, y)
        bs = x.size(0)
        total_loss += loss.item() * bs
        n += bs
        correct += (logits.argmax(1) == y).sum().item()
        total += bs
    return total_loss / max(n, 1), correct / max(total, 1)


def _write_run_log(log_dir: str, argv: List[str]) -> None:
    path = os.path.join(log_dir, "run.log")
    with open(path, "w") as f:
        f.write("command: " + " ".join([sys.executable] + argv) + "\n")


def _write_discussion_notes(log_dir: str, args: argparse.Namespace) -> None:
    """Short text for Methods / supplementary: what this run is comparable to."""
    path = os.path.join(log_dir, "discussion_notes.txt")
    head = "linear probe (train final FC only; ImageNet backbone frozen)" if getattr(
        args, "train_head_only", False
    ) else "full fine-tuning (all trainable layers updated)"
    lines = [
        "Fish gender baseline classifier (main_classifier_fish.py)",
        "",
        "Purpose (paper discussion):",
        "- Black-box CNN baseline vs interpretable ProtoTree / prototype methods.",
        "- Original RGB only vs LangSAM-masked or ROI pipelines (this run: original RGB, no JSON).",
        "- Modern ImageNet backbone (efficientnet_b0 / convnext_tiny / convnext_base) vs classical ResNet in other scripts.",
        f"- Training regime: {head}.",
        "",
        "Validation: stratified hold-out from train_val_data.txt (val_ratio).",
        "Test (after training): use --process test with best_model.pth on test_data.txt.",
        "",
        f"backbone={args.backbone}",
        f"data_txt={args.data_txt}",
        f"seed={args.seed}",
        f"pretrained={not getattr(args, 'disable_pretrained', False)}",
    ]
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def train(args: argparse.Namespace) -> None:
    set_seed(args.seed)
    data_dir = _resolve_data_dir(_THIS_DIR, args.data_txt, args.data_root)
    train_val_path = os.path.join(data_dir, "train_val_data.txt")
    test_path = os.path.join(data_dir, "test_data.txt")
    if not os.path.isfile(train_val_path):
        raise FileNotFoundError(train_val_path)
    if not os.path.isfile(test_path):
        raise FileNotFoundError(test_path)

    train_tf, val_tf, _test_tf = _build_transforms()
    train_val_aug = _make_fish_folder(train_val_path, train_tf)
    train_val_eval = _make_fish_folder(train_val_path, val_tf)

    n = len(train_val_aug)
    indices = torch.arange(n).numpy()
    labels = torch.tensor([train_val_aug.path_to_labelids(train_val_aug.imgs_path[i]) for i in range(n)])
    train_idx, val_idx = train_test_split(
        indices,
        test_size=args.val_ratio,
        stratify=labels.numpy(),
        random_state=args.seed,
        shuffle=True,
    )

    train_ds = Data.Subset(train_val_aug, train_idx.tolist())
    val_ds = Data.Subset(train_val_eval, val_idx.tolist())

    pin = torch.cuda.is_available() and not args.disable_cuda
    loader_kw: Dict = {
        "num_workers": args.num_workers,
        "pin_memory": pin,
        "worker_init_fn": dataloader_worker_init_fn(args.seed),
    }
    train_loader = Data.DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True, drop_last=False, **loader_kw
    )
    val_loader = Data.DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False, **loader_kw
    )

    cuda_ok = torch.cuda.is_available() and not args.disable_cuda
    device = torch.device("cuda:0" if cuda_ok else "cpu")

    model = build_model(args.backbone, num_classes=2, pretrained=not args.disable_pretrained)
    model = model.to(device)

    if getattr(args, "train_head_only", False):
        apply_train_head_only(model, args.backbone)
        n_train = sum(1 for _ in _iter_trainable_params(model))
        n_total = sum(1 for _ in model.parameters())
        print(
            f"[train_head_only] backbone frozen; {n_train} tensors trainable "
            f"(of {n_total} total parameter tensors).",
            flush=True,
        )

    criterion = nn.CrossEntropyLoss()
    train_params = (
        list(_iter_trainable_params(model))
        if getattr(args, "train_head_only", False)
        else list(model.parameters())
    )
    if not train_params:
        raise RuntimeError("No trainable parameters (check --train_head_only / model).")
    if args.optimizer.lower() == "adamw":
        optimizer = torch.optim.AdamW(
            train_params, lr=args.lr, weight_decay=args.weight_decay
        )
    else:
        optimizer = torch.optim.SGD(
            train_params,
            lr=args.lr,
            momentum=args.momentum,
            weight_decay=args.weight_decay,
        )

    os.makedirs(args.log_dir, exist_ok=True)
    _write_run_log(args.log_dir, sys.argv)
    with open(os.path.join(args.log_dir, "args.json"), "w") as f:
        json.dump({k: str(v) if not isinstance(v, (int, float, bool, str, list, type(None))) else v for k, v in vars(args).items()}, f, indent=2)
    _write_discussion_notes(args.log_dir, args)

    best_val_acc = -1.0
    best_path = os.path.join(args.log_dir, "best_model.pth")

    log_csv = os.path.join(args.log_dir, "log_epoch.csv")
    with open(log_csv, "w") as f:
        f.write("epoch,train_loss,train_acc,val_loss,val_acc\n")

    for epoch in range(1, args.epochs + 1):
        tr_loss, tr_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        va_loss, va_acc = evaluate(model, val_loader, criterion, device)
        line = f"{epoch},{tr_loss:.6f},{tr_acc:.6f},{va_loss:.6f},{va_acc:.6f}\n"
        with open(log_csv, "a") as f:
            f.write(line)
        print(
            f"Epoch {epoch}/{args.epochs}  train_loss={tr_loss:.4f} train_acc={tr_acc:.4f}  "
            f"val_loss={va_loss:.4f} val_acc={va_acc:.4f}",
            flush=True,
        )
        if va_acc > best_val_acc:
            best_val_acc = va_acc
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "val_acc": va_acc,
                    "backbone": args.backbone,
                    "args": vars(args),
                },
                best_path,
            )
            print(f"  saved best checkpoint (val_acc={va_acc:.4f}) -> {best_path}", flush=True)

    notes_path = os.path.join(args.log_dir, "discussion_notes.txt")
    print(
        f"Training done. Best val_acc={best_val_acc:.4f}. Checkpoint: {best_path}\n"
        f"Discussion notes for paper/supplement: {notes_path}",
        flush=True,
    )


@torch.no_grad()
def run_test(args: argparse.Namespace) -> None:
    set_seed(args.seed)
    data_dir = _resolve_data_dir(_THIS_DIR, args.data_txt, args.data_root)
    test_path = os.path.join(data_dir, "test_data.txt")
    _, _, test_tf = _build_transforms()
    test_ds = _make_fish_folder(test_path, test_tf)

    cuda_ok = torch.cuda.is_available() and not args.disable_cuda
    device = torch.device("cuda:0" if cuda_ok else "cpu")

    model = build_model(args.backbone, num_classes=2, pretrained=False)
    ckpt = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)
    model.eval()

    loader_kw = {
        "num_workers": args.num_workers,
        "pin_memory": cuda_ok,
        "worker_init_fn": dataloader_worker_init_fn(args.seed),
    }
    loader = Data.DataLoader(
        test_ds, batch_size=args.batch_size, shuffle=False, **loader_kw
    )

    all_y: List[int] = []
    all_p: List[int] = []
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        logits = model(x)
        pred = logits.argmax(dim=1).cpu().numpy().tolist()
        all_p.extend(pred)
        all_y.extend(y.numpy().tolist())

    acc = accuracy_score(all_y, all_p)
    f1_macro = f1_score(all_y, all_p, average="macro", zero_division=0)
    f1_weighted = f1_score(all_y, all_p, average="weighted", zero_division=0)

    out_dir = os.path.dirname(os.path.abspath(args.checkpoint))
    metrics_path = os.path.join(out_dir, "test_metrics.txt")
    lines = [
        f"checkpoint: {args.checkpoint}",
        f"data_txt: {args.data_txt}  data_root: {args.data_root}",
        f"test_data.txt: {test_path}",
        f"n_samples: {len(all_y)}",
        f"accuracy: {acc:.6f}",
        f"f1_macro: {f1_macro:.6f}",
        f"f1_weighted: {f1_weighted:.6f}",
        "",
        "Class indices: 0=Female, 1=Male (Fish_Folder).",
        "f1_macro: unweighted mean of per-class F1; f1_weighted: support-weighted mean.",
    ]
    with open(metrics_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    print(
        f"Test accuracy: {acc:.6f}  f1_macro: {f1_macro:.6f}  f1_weighted: {f1_weighted:.6f}  (n={len(all_y)})",
        flush=True,
    )
    print(f"Metrics saved to: {metrics_path}", flush=True)


def parse_args() -> argparse.Namespace:
    epilog = """
Examples — paper / ablation alignment:
  Full fine-tune:  omit --train_head_only (default).
  Linear probe:    --train_head_only (freeze backbone, train 2-class head only).
  Backbone swap:   --backbone convnext_tiny|convnext_base vs efficientnet_b0 (same txt, same seed).

Test (after train):
  python main_classifier_fish.py --process test --backbone <same as train> \\
    --data_txt full --data_root data/txt_path_full --checkpoint <run>/best_model.pth
"""
    p = argparse.ArgumentParser(
        "Fish gender classifier (EfficientNet / ConvNeXt, no ProtoTree)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=epilog,
    )
    p.add_argument("--process", type=str, choices=["train", "test"], required=True)
    p.add_argument(
        "--backbone",
        type=str,
        choices=[
            "efficientnet_b0",
            "convnext_tiny",
            "convnext_base",
            "vgg16",
            "resnet50",
            "densenet121",
            "alexnet",
            "googlenet",
        ],
        default="efficientnet_b0",
    )
    p.add_argument("--data_txt", type=str, required=True, help="e.g. full, phase1, phase2, phase3")
    p.add_argument("--data_root", type=str, default="", help="Folder with train_val_data.txt and test_data.txt")
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--momentum", type=float, default=0.9, help="SGD only")
    p.add_argument("--optimizer", type=str, choices=["adamw", "sgd"], default="adamw")
    p.add_argument("--val_ratio", type=float, default=0.2)
    p.add_argument("--seed", type=int, default=36)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--disable_cuda", action="store_true")
    p.add_argument("--disable_pretrained", action="store_true", help="Random-init backbone (train only)")
    p.add_argument(
        "--train_head_only",
        action="store_true",
        help="Freeze backbone (features); train only the final Linear on Female/Male.",
    )
    p.add_argument("--log_dir", type=str, default="", help="Training log dir (default: auto under log/classifier_fish/)")
    p.add_argument(
        "--checkpoint",
        type=str,
        default="",
        help="Path to best_model.pth for --process test",
    )
    args = p.parse_args()
    if args.process == "test" and not args.checkpoint:
        p.error("--checkpoint is required for --process test")
    return args


def main() -> None:
    args = parse_args()
    if args.process == "train":
        if not args.log_dir:
            from datetime import datetime

            ts = datetime.now().strftime("%Y%m%d_%H_%M_%S")
            suffix = "_head" if getattr(args, "train_head_only", False) else ""
            args.log_dir = os.path.join(_THIS_DIR, "log", "classifier_fish", f"{args.backbone}{suffix}_{ts}")
        train(args)
    else:
        run_test(args)


if __name__ == "__main__":
    main()
