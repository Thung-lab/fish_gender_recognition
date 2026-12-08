import os
import sys

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_PROTOTREE_ROOT = os.path.join(_THIS_DIR, "models", "ProtoTree")
if _PROTOTREE_ROOT not in sys.path:
    sys.path.insert(0, _PROTOTREE_ROOT)

from prototree.prototree import ProtoTree
from util.log import Log

from util.args import get_args, save_args, get_optimizer
from util.data import get_dataloaders
from util.init import init_tree
from util.net import get_network, freeze
from util.visualize import gen_vis
from util.analyse import *
from util.save import *
from prototree.train import train_epoch, train_epoch_kontschieder
from prototree.test import eval, eval_fidelity
from prototree.prune import prune
from prototree.project import project, project_with_class_constraints
from prototree.upsample import upsample

import torch
from shutil import copy
from copy import deepcopy
import numpy as np
import matplotlib.pyplot as plt
import torchvision.utils as vutils

from util.load_fishdata_for_protontree_lang_sam import fish_dataset_kfold, fish_test_dataset
from util.seed import set_seed, dataloader_worker_init_fn
from util.plot_training_curves import save_train_valid_curves_for_run
from sklearn.model_selection import KFold
from sklearn.metrics import ConfusionMatrixDisplay
import torch.utils.data as Data


def _resolve_input_mode(args) -> str:
    mode = args.input_mode
    if mode == "auto":
        mode = "original" if args.disable_lang_sam else "masked"
    elif args.disable_lang_sam and mode != "original":
        print(
            f"[WARN] --disable_lang_sam set: overriding input_mode '{mode}' -> 'original'"
        )
        mode = "original"
    return mode


def plot_dataset(dataloader, device, save_path='runs/data_batch'):
    data_batch = next(iter(dataloader))
    plt.figure(figsize=(8, 8))
    plt.axis("off")
    plt.title("Training Images")
    plt.imshow(np.transpose(
        vutils.make_grid(data_batch[0].to(device)[:64], padding=2, normalize=True).cpu(),
        (1, 2, 0)
    ))
    if not os.path.exists(save_path):
        os.makedirs(save_path)
    plt.savefig(os.path.join(save_path, "data_batch.png"))


def _safe_filename(s: str) -> str:
    return "".join(c if (c.isalnum() or c in ("-", "_")) else "_" for c in str(s))


def save_confusion_matrix_artifacts(
    cm: np.ndarray, classes, save_dir: str, name: str, normalize: bool = False
) -> None:
    if cm is None:
        return
    os.makedirs(save_dir, exist_ok=True)
    tag = _safe_filename(name)
    np.save(os.path.join(save_dir, f"confusion_matrix_{tag}.npy"), cm)
    cm = np.asarray(cm)
    if normalize:
        cm_plot = cm.astype(float)
        row_sums = cm_plot.sum(axis=1, keepdims=True)
        cm_plot = np.divide(cm_plot, row_sums, out=np.zeros_like(cm_plot), where=row_sums != 0)
        values_format = ".2f"
        plot_title = f"Confusion Matrix Normalized ({name})"
    else:
        cm_plot = np.rint(cm).astype(np.int64)
        values_format = "d"
        plot_title = f"Confusion Matrix ({name})"
    disp = ConfusionMatrixDisplay(confusion_matrix=cm_plot, display_labels=classes)
    fig, ax = plt.subplots(figsize=(5.5, 5.0))
    disp.plot(ax=ax, cmap="Blues", values_format=values_format, colorbar=normalize)
    ax.set_title(plot_title)
    fig.tight_layout()
    suffix = "normalized" if normalize else "counts"
    fig.savefig(os.path.join(save_dir, f"confusion_matrix_{tag}_{suffix}.png"), dpi=200)
    plt.close(fig)


def _resolve_data_dir(this_dir: str, data_txt: str, data_root: str = "") -> str:
    if data_root:
        requested = data_root if os.path.isabs(data_root) else os.path.join(this_dir, data_root)
        if os.path.isdir(requested):
            return requested
        print(f"[WARN] data_root not found: {requested}. Falling back to auto-discovery.")
    candidates = [
        os.path.join(this_dir, "data", "data_path", f"txt_path_{data_txt}"),
        os.path.join(this_dir, "data", f"txt_path_{data_txt}"),
    ]
    for p in candidates:
        if os.path.isdir(p):
            return p
    raise FileNotFoundError(
        f"Could not locate data directory for data_txt='{data_txt}'. "
        f"Tried: {candidates}. "
        "Please pass a valid --data_root."
    )


def _resolve_lang_sam_json_path(data_dir: str, data_txt: str, explicit_json: str = "") -> str:
    if explicit_json:
        return explicit_json if os.path.isabs(explicit_json) else os.path.join(_THIS_DIR, explicit_json)
    candidates = [
        os.path.join(data_dir, f"data_{data_txt}.json"),
    ]
    if data_txt.startswith("phase") and data_txt[-1].isdigit():
        candidates.append(os.path.join(data_dir, f"data_phase{data_txt[-1]}.json"))
    candidates.append(os.path.join(data_dir, "data.json"))
    for p in candidates:
        if os.path.exists(p):
            return p
    return candidates[0]


def run_tree(args=None):
    args = args or get_args()
    set_seed(args.seed)
    mode = getattr(args, "resolved_input_mode", None) or _resolve_input_mode(args)
    args.resolved_input_mode = mode
    _n = str(args.net).lower()
    if mode == "concat" and not (
        _n.startswith("resnet") or _n.startswith("efficientnet") or _n.startswith("convnext")
    ):
        raise ValueError(
            "input_mode=concat requires a backbone with adapted first conv, e.g. "
            "--net resnet50, efficientnet_b0, or convnext_tiny"
        )

    log = Log(args.log_dir)
    print("Log dir: ", args.log_dir, flush=True)
    log.create_log(
        'log_epoch_overview',
        'epoch',
        'valid_acc',
        'train_acc_augmented',
        'train_acc_eval',
        'train_loss',
    )
    save_args(args, log.metadata_dir)

    cuda_available = torch.cuda.is_available()
    if not args.disable_cuda and cuda_available:
        device = torch.device('cuda:0')
    else:
        device = torch.device('cpu')
    log.log_message('Device used: ' + str(device))
    if not args.disable_cuda and not cuda_available:
        log.log_message(
            'CUDA requested but unavailable. '
            f'torch.version.cuda={torch.version.cuda}, '
            f'cuda_device_count={torch.cuda.device_count()}'
        )

    log_prefix = 'log_train_epochs'
    log_loss = log_prefix + '_losses'
    log.create_log(log_loss, 'epoch', 'batch', 'loss', 'batch_train_acc')

    k = 5
    kf = KFold(n_splits=k, shuffle=True, random_state=args.seed)
    skip_fold_train_eval = bool(getattr(args, "kfold_skip_train_eval", False))

    # ── CHANGE 1 of 3 ─────────────────────────────────────────────────────────
    # fish_dataset_kfold now returns (train_val_data, val_data_eval).
    # train_val_data : Fish_Folder with random augmentation  → train subsets
    # val_data_eval  : Fish_Folder with deterministic transform (CenterCrop)
    #                  → val subsets AND train-eval subsets
    # Both share the same image files and lang_sam_json (loaded once each).
    train_val_data, val_data_eval = fish_dataset_kfold(
        args.train_val_path,
        args.datetime,
        args.lang_sam_json_path,
        use_lang_sam=(mode != "original"),
        input_mode=mode,
        blend_alpha=args.blend_alpha,
    )
    # ── end CHANGE 1 ──────────────────────────────────────────────────────────
    log.log_message(
        f"K-fold data: n_samples={len(train_val_data)}, k={k}, seed={args.seed}. "
        f"Each sample appears in exactly one val fold per epoch; full txt is used (no extra subsampling). "
        f"kfold_skip_train_eval={skip_fold_train_eval}."
    )

    test_dataset = fish_test_dataset(
        args.test_path,
        args.lang_sam_json_path,
        use_lang_sam=(mode != "original"),
        input_mode=mode,
        blend_alpha=args.blend_alpha,
    )
    _loader_kw = {
        "num_workers": args.num_workers,
        "worker_init_fn": dataloader_worker_init_fn(args.seed),
    }
    projectloader = Data.DataLoader(
        train_val_data, batch_size=args.batch_size, shuffle=False, **_loader_kw
    )
    testloader = Data.DataLoader(
        test_dataset, batch_size=args.batch_size, shuffle=False, **_loader_kw
    )
    classes = ["Female", "Male"]
    num_channels = 4 if mode == "concat" else 3

    features_net, add_on_layers = get_network(num_channels, args)

    tree = ProtoTree(
        num_classes=len(classes),
        feature_net=features_net,
        args=args,
        add_on_layers=add_on_layers,
    )
    tree = tree.to(device=device)
    optimizer, params_to_freeze, params_to_train = get_optimizer(tree, args)
    print("params_to_train:{params_to_train}")
    scheduler = torch.optim.lr_scheduler.MultiStepLR(
        optimizer=optimizer, milestones=args.milestones, gamma=args.gamma
    )
    tree, epoch = init_tree(tree, optimizer, scheduler, device, args)

    tree.save(f'{log.checkpoint_dir}/tree_init')
    log.log_message(
        "Max depth %s, so %s internal nodes and %s leaves"
        % (args.depth, tree.num_branches, tree.num_leaves)
    )

    leaf_labels = dict()
    best_train_acc = 0.
    best_test_acc = 0.

    if epoch < args.epochs + 1:
        for epoch in range(epoch, args.epochs + 1):

            valid_acc_current_sum = 0
            train_acc_current_sum = 0
            train_acc_evalmode_sum = 0
            train_loss_current_sum = 0

            log.log_message("\nEpoch %s" % str(epoch))
            freeze(tree, epoch, params_to_freeze, params_to_train, args, log)
            log_learning_rates(optimizer, args, log)

            for train_index, val_index in kf.split(train_val_data):

                # ── CHANGE 2 of 3 ─────────────────────────────────────────────
                # val_dataset and train_dataset_eval both come from val_data_eval
                # (deterministic CenterCrop transform), so val_acc and
                # train_acc_evalmode use identical preprocessing and are directly
                # comparable.  train_dataset still uses train_val_data (random
                # augmentation) for the actual training step.
                train_dataset      = torch.utils.data.Subset(train_val_data, train_index)
                val_dataset        = torch.utils.data.Subset(val_data_eval,  val_index)
                train_dataset_eval = torch.utils.data.Subset(val_data_eval,  train_index)
                # ── end CHANGE 2 ──────────────────────────────────────────────

                g = torch.Generator()
                g.manual_seed(args.seed)
                trainloader = Data.DataLoader(
                    train_dataset,
                    batch_size=args.batch_size,
                    shuffle=True,
                    generator=g,
                    **_loader_kw,
                )
                if not skip_fold_train_eval:
                    trainloader_eval = Data.DataLoader(
                        train_dataset_eval,
                        batch_size=args.batch_size,
                        shuffle=False,
                        **_loader_kw,
                    )
                valloader = Data.DataLoader(
                    val_dataset, batch_size=args.batch_size, shuffle=False, **_loader_kw
                )

                analyse_output_shape(tree, trainloader, log, device)

                if tree._kontschieder_train:
                    train_info = train_epoch_kontschieder(
                        tree, trainloader, optimizer, epoch,
                        args.disable_derivative_free_leaf_optim, device, log, log_prefix,
                    )
                else:
                    train_info = train_epoch(
                        tree, trainloader, optimizer, epoch,
                        args.disable_derivative_free_leaf_optim, device, log, log_prefix,
                    )
                save_tree(tree, optimizer, scheduler, epoch, log, args)
                best_train_acc = save_best_train_tree(
                    tree, optimizer, scheduler, best_train_acc, train_info['train_accuracy'], log
                )
                leaf_labels = analyse_leafs(
                    tree, epoch, len(classes), leaf_labels, args.pruning_threshold_leaves, log
                )

                if not skip_fold_train_eval:
                    train_eval_info = eval(
                        tree, trainloader_eval, f"train_evalmode_e{epoch}", device, log
                    )
                    train_acc_evalmode_sum += train_eval_info["test_accuracy"]
                eval_info = eval(tree, valloader, epoch, device, log)

                train_loss_current_sum += train_info["loss"]
                train_acc_current_sum += train_info["train_accuracy"]
                valid_acc_current_sum += eval_info["test_accuracy"]

            # ── CHANGE 3 of 3 ─────────────────────────────────────────────────
            # scheduler.step() moved outside the fold loop.
            # Previously called k=5 times per epoch → LR decayed 5× too fast.
            scheduler.step()
            # ── end CHANGE 3 ──────────────────────────────────────────────────

            train_loss_current = train_loss_current_sum / k
            train_acc_current = train_acc_current_sum / k
            if skip_fold_train_eval:
                train_acc_evalmode = float("nan")
            else:
                train_acc_evalmode = train_acc_evalmode_sum / k
            valid_acc_current = valid_acc_current_sum / k

            original_test_acc = valid_acc_current
            best_test_acc = save_best_test_tree(
                tree, optimizer, scheduler, best_test_acc, valid_acc_current, log
            )
            log.log_values(
                'log_epoch_overview',
                epoch,
                valid_acc_current,
                train_acc_current,
                train_acc_evalmode,
                train_loss_current,
            )
            log.log_message(
                "Epoch %s metrics (K-fold means): valid_acc=%s, train_acc_eval=%s, "
                "train_acc_augmented=%s, train_loss=%s"
                % (
                    epoch,
                    valid_acc_current,
                    train_acc_evalmode,
                    train_acc_current,
                    train_loss_current,
                )
            )
            try:
                save_train_valid_curves_for_run(log.log_dir)
            except Exception as e:
                log.log_message(f"Could not refresh train/valid curves (epoch {epoch}): {e}\n")

    else:
        eval_info = eval(tree, testloader, epoch, device, log)
        original_test_acc = eval_info['test_accuracy']
        best_test_acc = save_best_test_tree(
            tree, optimizer, scheduler, best_test_acc, eval_info['test_accuracy'], log
        )
        log.log_values('log_epoch_overview', epoch, eval_info['test_accuracy'], "n.a.", "n.a.", "n.a.")
        log.log_message(
            "Epoch %s metrics: valid_acc=%s (single eval); train columns n/a."
            % (epoch, eval_info["test_accuracy"])
        )
        try:
            save_train_valid_curves_for_run(log.log_dir)
        except Exception as e:
            log.log_message(f"Could not refresh train/valid curves (epoch {epoch}): {e}\n")

    log.log_message(
        "Training Finished. Best training accuracy was %s, best test accuracy was %s\n"
        % (str(best_train_acc), str(best_test_acc))
    )
    try:
        pdf_c, png_c, acc_pdf, acc_png = save_train_valid_curves_for_run(log.log_dir)
        log.log_message(
            f"Saved train/valid curves: {pdf_c} , {png_c}\n"
            f"Saved accuracy curves (eval vs valid): {acc_pdf} , {acc_png}\n"
        )
    except Exception as e:
        log.log_message(f"Could not save train/valid curves: {e}\n")

    trained_tree = deepcopy(tree)
    leaf_labels = analyse_leafs(
        tree, epoch + 1, len(classes), leaf_labels, args.pruning_threshold_leaves, log
    )
    analyse_leaf_distributions(tree, log)

    pruned = prune(tree, args.pruning_threshold_leaves, log)
    name = "pruned"
    save_tree_description(tree, optimizer, scheduler, name, log)
    pruned_tree = deepcopy(tree)
    leaf_labels = analyse_leafs(
        tree, epoch + 2, len(classes), leaf_labels, args.pruning_threshold_leaves, log
    )
    analyse_leaf_distributions(tree, log)
    eval_info = eval(tree, testloader, name, device, log)
    pruned_test_acc = eval_info['test_accuracy']
    save_confusion_matrix_artifacts(eval_info.get("confusion_matrix"), classes, log.log_dir, name, normalize=False)
    save_confusion_matrix_artifacts(eval_info.get("confusion_matrix"), classes, log.log_dir, name, normalize=True)
    pruned_tree = tree

    project_info, tree = project_with_class_constraints(
        deepcopy(pruned_tree), projectloader, device, args, log
    )
    name = "pruned_and_projected"
    save_tree_description(tree, optimizer, scheduler, name, log)
    pruned_projected_tree = deepcopy(tree)
    average_distance_nearest_image(project_info, tree, log)
    leaf_labels = analyse_leafs(
        tree, epoch + 3, len(classes), leaf_labels, args.pruning_threshold_leaves, log
    )
    analyse_leaf_distributions(tree, log)
    eval_info = eval(tree, testloader, name, device, log)
    pruned_projected_test_acc = eval_info['test_accuracy']
    save_confusion_matrix_artifacts(eval_info.get("confusion_matrix"), classes, log.log_dir, name, normalize=False)
    save_confusion_matrix_artifacts(eval_info.get("confusion_matrix"), classes, log.log_dir, name, normalize=True)
    eval_info_samplemax = eval(tree, testloader, name, device, log, 'sample_max')
    save_confusion_matrix_artifacts(eval_info_samplemax.get("confusion_matrix"), classes, log.log_dir, f"{name}_sample_max", normalize=False)
    save_confusion_matrix_artifacts(eval_info_samplemax.get("confusion_matrix"), classes, log.log_dir, f"{name}_sample_max", normalize=True)
    get_avg_path_length(tree, eval_info_samplemax, log)
    eval_info_greedy = eval(tree, testloader, name, device, log, 'greedy')
    save_confusion_matrix_artifacts(eval_info_greedy.get("confusion_matrix"), classes, log.log_dir, f"{name}_greedy", normalize=False)
    save_confusion_matrix_artifacts(eval_info_greedy.get("confusion_matrix"), classes, log.log_dir, f"{name}_greedy", normalize=True)
    get_avg_path_length(tree, eval_info_greedy, log)
    fidelity_info = eval_fidelity(tree, testloader, device, log)

    project_info = upsample(tree, project_info, projectloader, name, args, log)
    gen_vis(tree, name, args, classes)

    return (
        trained_tree.to('cpu'),
        pruned_tree.to('cpu'),
        pruned_projected_tree.to('cpu'),
        original_test_acc,
        pruned_test_acc,
        pruned_projected_test_acc,
        project_info,
        eval_info_samplemax,
        eval_info_greedy,
        fidelity_info,
    )


import datetime
import pytz


def _write_run_command_log(log_dir: str) -> None:
    os.makedirs(log_dir, exist_ok=True)
    run_log_path = os.path.join(log_dir, "run.log")
    cmd = " ".join([sys.executable] + sys.argv)
    cuda_visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    with open(run_log_path, "w") as f:
        f.write(f"timestamp: {datetime.datetime.now().isoformat()}\n")
        f.write(f"cwd: {os.getcwd()}\n")
        if cuda_visible:
            f.write(f"CUDA_VISIBLE_DEVICES: {cuda_visible}\n")
        f.write(f"command: {cmd}\n")


def datatime(timezone='America/Los_Angeles'):
    pacific_tz = pytz.timezone(timezone)
    current_datetime = datetime.datetime.now(pacific_tz)
    return current_datetime.strftime("%Y%m%d_%H_%M_%S")


if __name__ == '__main__':
    args = get_args()
    args.datetime = datatime()
    args.log_dir = os.path.join(_THIS_DIR, "log", "prototree", f"prototree{args.datetime}")
    _write_run_command_log(args.log_dir)
    data_dir = _resolve_data_dir(_THIS_DIR, args.data_txt, args.data_root)
    args.train_val_path = os.path.join(data_dir, "train_val_data.txt")
    args.test_path      = os.path.join(data_dir, "test_data.txt")
    args.resolved_input_mode = _resolve_input_mode(args)
    if args.resolved_input_mode != "original":
        args.lang_sam_json_path = _resolve_lang_sam_json_path(
            data_dir, args.data_txt, args.lang_sam_json_path
        )
    else:
        args.lang_sam_json_path = ""
    if getattr(args, "verify_fish_labels", False):
        from util.diagnose_fish_labels import verify_txt_files

        print("[verify_fish_labels] Checking train_val_data.txt and test_data.txt ...", flush=True)
        if not verify_txt_files([args.train_val_path, args.test_path]):
            sys.exit(1)
        print("[verify_fish_labels] OK — continuing to training.", flush=True)
    run_tree(args)