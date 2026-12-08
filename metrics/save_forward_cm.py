"""Forward-inference only: walk log/classifier_fish/, load each best_model.pth,
run the test set, and save confusion_matrix_forward_test.npy (2×2 int64).

After this, run metrics/save_test_metrics.py to derive test_metrics.txt from the CM.
No training, no gradients. GPU auto-detected.
"""

import json
import os
import sys

import numpy as np
import torch

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from main_classifier_fish import (  # noqa: E402
    _build_transforms,
    _make_fish_folder,
    _resolve_data_dir,
    build_model,
)
from util.seed import dataloader_worker_init_fn, set_seed  # noqa: E402

LOG_ROOT = os.path.join(_REPO_ROOT, "log", "classifier_fish")
CM_NAME = "confusion_matrix_forward_test.npy"
NUM_CLASSES = 2


def run_one(run_dir: str, device: torch.device) -> None:
    ckpt_path = os.path.join(run_dir, "best_model.pth")
    args_path = os.path.join(run_dir, "args.json")
    if not (os.path.exists(ckpt_path) and os.path.exists(args_path)):
        print(f"  SKIP (missing best_model.pth or args.json): {run_dir}")
        return

    with open(args_path) as f:
        a = json.load(f)

    seed = int(a.get("seed", 36))
    set_seed(seed)

    data_root = _resolve_data_dir(_REPO_ROOT, a["data_txt"], a.get("data_root", ""))
    test_txt = os.path.join(data_root, "test_data.txt")
    if not os.path.exists(test_txt):
        print(f"  SKIP (test_data.txt not found at {test_txt})")
        return

    _, _, test_tf = _build_transforms()
    test_ds = _make_fish_folder(test_txt, test_tf)
    test_loader = torch.utils.data.DataLoader(
        test_ds,
        batch_size=int(a.get("batch_size", 16)),
        shuffle=False,
        num_workers=int(a.get("num_workers", 4)),
        worker_init_fn=lambda wid: dataloader_worker_init_fn(seed),
        pin_memory=device.type == "cuda",
    )

    model = build_model(a["backbone"], NUM_CLASSES, pretrained=False)
    ckpt = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)
    model.eval()

    all_y, all_p = [], []
    with torch.no_grad():
        for x, y in test_loader:
            x = x.to(device, non_blocking=True)
            pred = model(x).argmax(dim=1).cpu().numpy().tolist()
            all_p.extend(pred)
            all_y.extend(y.numpy().tolist())

    cm = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)
    for yt, yp in zip(all_y, all_p):
        cm[yt, yp] += 1

    out_path = os.path.join(run_dir, CM_NAME)
    np.save(out_path, cm)
    n = cm.sum()
    acc = cm.diagonal().sum() / n if n else 0.0
    print(f"  wrote {out_path}  n={n}  acc={acc:.6f}")
    print(f"  CM:\n{cm}")


def main():
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run",
        type=str,
        default=None,
        help="Folder name under log/classifier_fish/ to process. "
             "If omitted, walk all subdirs (default).",
    )
    args = parser.parse_args()

    if not os.path.isdir(LOG_ROOT):
        print(f"log_root not found: {LOG_ROOT}")
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}")

    if args.run is not None:
        rd = os.path.join(LOG_ROOT, args.run)
        if not os.path.isdir(rd):
            print(f"--run target not found: {rd}")
            sys.exit(1)
        print(f"\n[{args.run}]")
        run_one(rd, device)
        return

    for run in sorted(os.listdir(LOG_ROOT)):
        rd = os.path.join(LOG_ROOT, run)
        if not os.path.isdir(rd):
            continue
        print(f"\n[{run}]")
        run_one(rd, device)


if __name__ == "__main__":
    main()
