"""
Evaluate a saved ProtoTree checkpoint on the fish test split (test_data.txt).
Run from repository root, e.g.:

  python main_tree_test_fish.py \\
    --prototree log/prototree/prototree20260403_03_03_15/checkpoints/best_test_model \\
    --data_txt full \\
    --data_root data/txt_path_full \\
    --input_mode masked --seed 42
"""
import os
import sys

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_PROTOTREE_ROOT = os.path.join(_THIS_DIR, "models", "ProtoTree")
if _PROTOTREE_ROOT not in sys.path:
    sys.path.insert(0, _PROTOTREE_ROOT)

from prototree.prototree import ProtoTree  # noqa: E402
import argparse  # noqa: E402
import torch  # noqa: E402

from util.load_fishdata_for_protontree_lang_sam import fish_test_dataset  # noqa: E402
from util.seed import set_seed, dataloader_worker_init_fn  # noqa: E402
import torch.utils.data as Data  # noqa: E402
from prototree.test import eval_fish  # noqa: E402


def _resolve_input_mode(args) -> str:
    """Match training script `main_tree_fish_kfold._resolve_input_mode`."""
    mode = args.input_mode
    if mode == "auto":
        mode = "original" if args.disable_lang_sam else "masked"
    elif args.disable_lang_sam and mode != "original":
        print(
            f"[WARN] --disable_lang_sam set: overriding input_mode '{mode}' -> 'original'"
        )
        mode = "original"
    return mode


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
        f"Could not locate data directory for data_txt='{data_txt}'. "
        f"Tried: {candidates}. "
        "Please pass a valid --data_root."
    )


def _resolve_lang_sam_json_path(repo_root: str, data_dir: str, data_txt: str, explicit_json: str = "") -> str:
    if explicit_json:
        return explicit_json if os.path.isabs(explicit_json) else os.path.join(repo_root, explicit_json)

    candidates = [
        os.path.join(data_dir, f"data_{data_txt}.json"),
    ]
    if data_txt.startswith("phase") and len(data_txt) >= 6 and data_txt[-1].isdigit():
        candidates.append(os.path.join(data_dir, f"data_phase{data_txt[-1]}.json"))
    candidates.append(os.path.join(data_dir, "data.json"))

    for p in candidates:
        if os.path.exists(p):
            return p
    return candidates[0]


def get_test_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser("Evaluate a trained ProtoTree on fish test_data.txt")
    parser.add_argument(
        "--prototree",
        type=str,
        required=True,
        help="Directory containing model.pth (e.g. log/prototree/.../checkpoints/best_test_model)",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="Delta_Smelt",
        help="Dataset name (informational)",
    )
    parser.add_argument(
        "--save_log",
        type=str,
        default="test_best_model.txt",
        help="Filename written under --prototree for metrics",
    )
    parser.add_argument(
        "--disable_cuda",
        action="store_true",
        help="Force CPU even if CUDA is available",
    )
    parser.add_argument(
        "--data_txt",
        type=str,
        required=True,
        help="Split tag: phase1, phase2, phase3, full, ...",
    )
    parser.add_argument(
        "--data_root",
        type=str,
        default="",
        help="Folder with test_data.txt (and optional JSON), e.g. data/txt_path_full",
    )
    parser.add_argument(
        "--lang_sam_json_path",
        type=str,
        default="",
        help="Explicit path to LangSAM / LabelMe JSON (overrides auto-discovery)",
    )
    parser.add_argument(
        "--disable_lang_sam",
        action="store_true",
        help="Do not load LangSAM JSON; use original images (same idea as training)",
    )
    parser.add_argument(
        "--enable_lang_sam",
        "--able_lang_sam",
        action="store_true",
        help="Explicitly use LangSAM JSON masks when present (default unless --disable_lang_sam). "
        "(--able_lang_sam is an alias.)",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=16,
        help="Batch size for evaluation",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed (must match training for comparable runs; affects dataloader workers if any)",
    )
    parser.add_argument(
        "--input_mode",
        type=str,
        default="auto",
        choices=["auto", "original", "masked", "blend", "concat", "attention"],
        help=(
            "Must match the checkpoint's training mode: original / masked / blend / concat / attention; "
            "auto = original if --disable_lang_sam else masked"
        ),
    )
    parser.add_argument(
        "--blend_alpha",
        type=float,
        default=0.5,
        help="For input_mode=blend: weight on original (same as training).",
    )
    args = parser.parse_args()

    if args.disable_lang_sam and args.enable_lang_sam:
        parser.error("Use only one of --disable_lang_sam or --enable_lang_sam")

    return args


def test_main(args):
    set_seed(args.seed)
    resolved_mode = _resolve_input_mode(args)

    cuda_available = torch.cuda.is_available()
    if not args.disable_cuda and cuda_available:
        device = torch.device("cuda:{}".format(torch.cuda.current_device()))
    else:
        device = torch.device("cpu")

    print("Device used:", str(device))
    print(f"resolved_input_mode: {resolved_mode} (seed={args.seed})")
    if not args.disable_cuda and not cuda_available:
        print(
            "CUDA requested but unavailable. "
            f"torch.version.cuda={torch.version.cuda}, "
            f"cuda_device_count={torch.cuda.device_count()}"
        )

    prototree_dir = os.path.abspath(
        args.prototree if os.path.isabs(args.prototree) else os.path.join(os.getcwd(), args.prototree)
    )
    model_pth = os.path.join(prototree_dir, "model.pth")
    if not os.path.isdir(prototree_dir):
        raise FileNotFoundError(f"--prototree is not a directory: {prototree_dir}")
    if not os.path.isfile(model_pth):
        raise FileNotFoundError(
            f"Missing model file: {model_pth}\n"
            "Pass the directory that contains model.pth (e.g. .../checkpoints/best_test_model)."
        )

    tree = ProtoTree.load(prototree_dir).to(device=device)

    data_dir = _resolve_data_dir(_THIS_DIR, args.data_txt, args.data_root)
    args.test_path = os.path.join(data_dir, "test_data.txt")
    if not os.path.isfile(args.test_path):
        raise FileNotFoundError(f"Test manifest not found: {args.test_path}")

    if resolved_mode == "original":
        use_lang_sam = False
        lang_json = None
    else:
        use_lang_sam = True
        lang_json = _resolve_lang_sam_json_path(_THIS_DIR, data_dir, args.data_txt, args.lang_sam_json_path)

    args.batch_size = args.batch_size
    args.augment = False
    args.save_log_path = os.path.join(prototree_dir, args.save_log)

    test_dataset = fish_test_dataset(
        args.test_path,
        lang_sam_json_path=lang_json,
        use_lang_sam=use_lang_sam,
        input_mode=resolved_mode,
        blend_alpha=args.blend_alpha,
    )
    _loader_kw = {
        "batch_size": args.batch_size,
        "shuffle": False,
        "worker_init_fn": dataloader_worker_init_fn(args.seed),
    }
    testloader = Data.DataLoader(test_dataset, **_loader_kw)

    epoch_label = "test_eval"
    eval_info = eval_fish(tree, testloader, epoch_label, device, args)
    print(f"test_accuracy: {eval_info['test_accuracy']}")
    print(f"Metrics written to: {args.save_log_path}")


if __name__ == "__main__":
    test_main(get_test_args())
