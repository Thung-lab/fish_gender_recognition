import torchvision.transforms as transforms
# from data import random_erasing
import torchvision.datasets as datasets
import torch.utils.data as Data
import copy
import cv2
import sys
import os

from . import vis
from .vis import plot_images_augmentation, plot_images

import numpy as np
from pathlib import Path
import glob

from typing import Any, Callable, cast, Dict, List, Optional, Tuple, Union
from PIL import Image
import pdb

import pytz
import datetime

from torchvision.datasets.folder import make_dataset, IMG_EXTENSIONS

from .get_img_with_lang_sam import get_img_mask, get_processed_image_array, load_json
from .diagnose_fish_labels import path_to_class_id_from_fish_path

img_formats = ['bmp', 'jpg', 'jpeg', 'png', 'tif', 'tiff', 'dng', 'webp', 'mpo']
vid_formats = ['mov', 'avi', 'mp4', 'mpg', 'mpeg', 'm4v', 'wmv', 'mkv']
IMG_EXTENSIONS = (".jpg", ".jpeg", ".png", ".ppm", ".bmp", ".pgm", ".tif", ".tiff", ".webp")


def letterbox(img, new_shape=(640, 640), color=(255, 255, 255), auto=False, scaleFill=False, scaleup=True, stride=4):
    shape = img.shape[:2]
    if isinstance(new_shape, int):
        new_shape = (new_shape, new_shape)

    r = min(new_shape[0] / shape[0], new_shape[1] / shape[1])
    if not scaleup:
        r = min(r, 1.0)

    ratio = r, r
    new_unpad = int(round(shape[1] * r)), int(round(shape[0] * r))
    dw, dh = new_shape[1] - new_unpad[0], new_shape[0] - new_unpad[1]
    if auto:
        dw, dh = np.mod(dw, stride), np.mod(dh, stride)
    elif scaleFill:
        dw, dh = 0.0, 0.0
        new_unpad = (new_shape[1], new_shape[0])
        ratio = new_shape[1] / shape[1], new_shape[0] / shape[0]

    dw /= 2
    dh /= 2

    if shape[::-1] != new_unpad:
        img = cv2.resize(img, new_unpad, interpolation=cv2.INTER_LINEAR)
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    img = cv2.copyMakeBorder(img, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color)
    return img


def resize_letterbox_numpy(arr: np.ndarray, img_size: int, padding_color: Tuple[int, ...]) -> np.ndarray:
    if arr.ndim != 3 or arr.shape[2] not in (3, 4):
        raise ValueError(f"Expected HxWx3 or HxWx4, got {arr.shape}")

    if arr.shape[2] == 3:
        bgr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
        pad = tuple(padding_color[:3]) if len(padding_color) >= 3 else (0, 0, 0)
        out_bgr = letterbox(bgr, new_shape=img_size, color=pad)
        return cv2.cvtColor(out_bgr, cv2.COLOR_BGR2RGB)

    bgra = cv2.cvtColor(arr, cv2.COLOR_RGBA2BGRA)
    if len(padding_color) >= 4:
        pad = (padding_color[2], padding_color[1], padding_color[0], padding_color[3])
    elif len(padding_color) == 3:
        pad = (padding_color[2], padding_color[1], padding_color[0], 0)
    else:
        pad = (0, 0, 0, 0)
    out_bgra = letterbox(bgra, new_shape=img_size, color=pad)
    return cv2.cvtColor(out_bgra, cv2.COLOR_BGRA2RGBA)


def load_img_multimode(
    path: str,
    img_size: int,
    padding_color: Tuple[int, ...],
    lang_sam_json,
    save_dir: str,
    input_mode: str,
    blend_alpha: float,
):
    if input_mode == "original":
        return load_image(path, img_size, padding_color)

    arr, _nch = get_processed_image_array(
        lang_sam_json,
        path,
        input_mode,
        blend_alpha,
        save_dir,
        write_debug_pair=input_mode != "concat",
    )
    out = resize_letterbox_numpy(arr, img_size, padding_color)
    if out.shape[2] == 4:
        return Image.fromarray(out, mode="RGBA")
    return Image.fromarray(out, mode="RGB")


def load_image(path, img_size, padding_color):
    img = cv2.imread(path)  # BGR
    assert img is not None, 'Image Not Found ' + path
    h0, w0 = img.shape[:2]
    r = img_size / max(h0, w0)
    if r != 1:
        img = cv2.resize(img, (int(w0 * r), int(h0 * r)), cv2.INTER_LINEAR)
        img = letterbox(img, new_shape=img_size, color=padding_color)
    cv2_image_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    pil_image = Image.fromarray(cv2_image_rgb)
    return pil_image


def load_img_from_lang_sam(path, img_size, padding_color, lang_sam_masks, save_dir):
    img = get_img_mask(lang_sam_masks, path, save_dir)

    assert img is not None, 'Image Not Found ' + path
    h0, w0 = img.shape[:2]
    r = img_size / max(h0, w0)
    if r != 1:
        img = cv2.resize(img, (int(w0 * r), int(h0 * r)), cv2.INTER_LINEAR)
        img = letterbox(img, new_shape=img_size, color=padding_color)
    cv2_image_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    pil_image = Image.fromarray(cv2_image_rgb)

    save_path = os.path.join(save_dir, 'merge_img_with_mask.png')
    if not os.path.exists(os.path.dirname(save_path)):
        os.makedirs(os.path.dirname(save_path))
    return pil_image


def load_img_with_mask(path, img_size, padding_color):
    img0 = cv2.imread(path)  # BGR
    mask_path = path.replace("Fish_Delta_Smelt", "Fish_Delta_Smelt_lang_sam")
    mask = cv2.imread(mask_path)
    img = np.where(mask != 0, img0, 0)

    assert img is not None, 'Image Not Found ' + path
    h0, w0 = img.shape[:2]
    r = img_size / max(h0, w0)
    if r != 1:
        img = cv2.resize(img, (int(w0 * r), int(h0 * r)), cv2.INTER_LINEAR)
        img = letterbox(img, new_shape=img_size, color=padding_color)
        cv2_image_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        pil_image = Image.fromarray(cv2_image_rgb)

    save_path = 'results/demo/merge_img_with_mask.png'
    if not os.path.exists(os.path.dirname(save_path)):
        os.makedirs(os.path.dirname(save_path))
    pil_image.save(save_path)
    return pil_image


def load_img_with_mask_and_mark(path, img_size):
    img0 = cv2.imread(path)  # BGR
    mask_path = path.replace("Fish_Delta_Smelt", "Fish_Delta_Smelt_Mask").replace(".JPG", "_mask.png")
    mask = cv2.imread(mask_path)
    mark_mask = mask_mark(img0)
    img1 = np.where(mask != 0, img0, 0)
    img = np.where(mark_mask != 0, 0, img1)
    assert img is not None, 'Image Not Found ' + path
    h0, w0 = img.shape[:2]
    r = img_size / max(h0, w0)
    if r != 1:
        img = cv2.resize(img, (int(w0 * r), int(h0 * r)), cv2.INTER_LINEAR)
        img = letterbox(img)
        cv2_image_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        pil_image = Image.fromarray(cv2_image_rgb)
    pil_image.save('merge_img_with_mask.jpg')
    return pil_image


def mask_mark(img):
    img_height, img_width = img.shape[:2]
    mark_mask = np.zeros(img.shape, np.uint8)
    mark_bbox = np.array([
        [0.3 * img_width,  0.2 * img_height],
        [0.3 * img_width,  0.5 * img_height],
        [0.4 * img_width,  0.5 * img_height],
        [0.4 * img_width,  0.2 * img_height],
    ], dtype=np.int32)
    cv2.fillPoly(mark_mask, [mark_bbox], (255, 255, 255))
    cv2.imwrite('mark.jpg', mark_mask)
    return mark_mask


class Fish_Folder(datasets.VisionDataset):
    """An abstract Dataset class wrapped around Pytorch Dataset class."""

    def __init__(
        self,
        path_file,
        classes,
        root=None,
        transform: Optional[Callable] = None,
        target_transform: Optional[Callable] = None,
        img_size=None,
        padding_color=(0, 0, 0),
        lang_sam_json_path: Optional[Union[str, List[str]]] = None,
        use_lang_sam: bool = True,
        input_mode: str = "masked",
        blend_alpha: float = 0.5,
        transform_rgba: Optional[Callable] = None,
    ):
        super().__init__(root, transform=transform, target_transform=target_transform)
        self.path_file = path_file
        self.img_size = img_size
        self.padding_color = padding_color

        imgs_path = self.__getpaths__()
        self.imgs_path = [path.strip() for path in imgs_path]
        self.save_dir = "results/input_data"

        if not use_lang_sam:
            input_mode = "original"
        self.input_mode = input_mode
        self.blend_alpha = blend_alpha
        self.transform_rgba = transform_rgba
        self.use_lang_sam = use_lang_sam and input_mode != "original"

        if self.input_mode == "original":
            self.lang_sam_json_path = None
            self.lang_sam_json = None
        else:
            self.lang_sam_json_path = self._resolve_lang_sam_json_path(lang_sam_json_path)
            print(f"lang_sam_json:{self.lang_sam_json_path}")
            print(f"input_mode:{self.input_mode} blend_alpha:{self.blend_alpha}")
            self.lang_sam_json = load_json(self.lang_sam_json_path)

        self.classes = classes
        self.class_to_idx = {cls_name: idx for idx, cls_name in enumerate(classes)}
        self.imgs = self.make_dataset(self.imgs_path, self.class_to_idx)

    def _resolve_lang_sam_json_path(self, override_path):
        if override_path:
            return override_path

        data_dir = os.path.dirname(self.path_file)
        dirname = os.path.basename(data_dir)

        candidates = []
        if dirname.startswith("txt_path_"):
            suffix = dirname[len("txt_path_"):]
            candidates.append(os.path.join(data_dir, f"data_{suffix}.json"))

        if dirname and dirname[-1].isdigit():
            candidates.append(os.path.join(data_dir, f"data_phase{dirname[-1]}.json"))

        candidates.append(os.path.join(data_dir, "data.json"))

        for p in candidates:
            if os.path.exists(p):
                return p

        phase_candidates = sorted(glob.glob(
            os.path.join(os.path.dirname(data_dir), "txt_path_phase*", "data_phase*.json")
        ))
        if phase_candidates:
            return phase_candidates

        return candidates[0]

    def make_dataset(self, img_paths, class_to_idx):
        dataset = []
        for path in img_paths:
            class_id = self.path_to_labelids(path)
            dataset.append((path, class_id))
        return dataset

    def __getpaths__(self):
        if not self.path_file or not os.path.exists(self.path_file):
            raise FileNotFoundError(f"Path file not found: {self.path_file}")
        try:
            imgs_path = open(self.path_file).readlines()
        except Exception as e:
            raise RuntimeError(f"Failed to read path file: {self.path_file}") from e
        if not imgs_path:
            raise ValueError(f"Path file is empty: {self.path_file}")
        return imgs_path

    def path_to_labelids(self, path):
        return path_to_class_id_from_fish_path(path, self.classes)

    def __getitem__(self, index: int) -> Tuple[Any, Any]:
        img_path = self.imgs_path[index]
        target = self.path_to_labelids(img_path)

        if not os.path.exists(img_path):
            raise FileNotFoundError(f"Image path listed in txt but not found on disk: {img_path}")

        if self.input_mode == "original":
            original_img = load_image(img_path, self.img_size, self.padding_color)
        elif self.input_mode == "masked":
            original_img = load_img_from_lang_sam(
                img_path, self.img_size, self.padding_color, self.lang_sam_json, self.save_dir
            )
        else:
            original_img = load_img_multimode(
                img_path,
                self.img_size,
                self.padding_color,
                self.lang_sam_json,
                self.save_dir,
                self.input_mode,
                self.blend_alpha,
            )

        if self.transform is not None:
            if (
                isinstance(original_img, Image.Image)
                and original_img.mode == "RGBA"
                and self.transform_rgba is not None
            ):
                transformed_img = self.transform_rgba(original_img)
            else:
                transformed_img = self.transform(original_img)
        else:
            transformed_img = original_img

        if self.target_transform is not None:
            target = self.target_transform(target)

        return transformed_img, target

    def __len__(self) -> int:
        return len(self.imgs_path)


def fish_dataset_kfold(
    train_val_path,
    datatime,
    lang_sam_json_path: Optional[Union[str, List[str]]] = None,
    use_lang_sam: bool = True,
    input_mode: str = "masked",
    blend_alpha: float = 0.5,
):
    classes = ["Female", "Male"]
    padding_color_specific = (0, 0, 0)  # black
    target_size = 224

    crop_rate = 0.8
    crop_size = int(crop_rate * target_size)  # 179

    pretrained_means   = [0.485, 0.456, 0.406]
    pretrained_stds    = [0.229, 0.224, 0.225]
    pretrained_means_4 = pretrained_means + [0.5]
    pretrained_stds_4  = pretrained_stds  + [0.25]

    # ── train transform (random augmentation) ─────────────────────────────────
    train_transforms = transforms.Compose([
        transforms.RandomRotation(15),
        transforms.RandomHorizontalFlip(0.5),
        transforms.RandomCrop(crop_size, padding=10),
        transforms.ToTensor(),
        transforms.Normalize(mean=pretrained_means, std=pretrained_stds),
        transforms.RandomErasing(p=0.5, scale=(0.01, 0.1), ratio=(0.1, 1), value=0, inplace=False),
    ])

    train_transforms_rgba = transforms.Compose([
        transforms.RandomRotation(15),
        transforms.RandomHorizontalFlip(0.5),
        transforms.RandomCrop(crop_size, padding=10),
        transforms.ToTensor(),
        transforms.Normalize(mean=pretrained_means_4, std=pretrained_stds_4),
    ])

    # ── FIX: eval transform (deterministic) ───────────────────────────────────
    # CenterCrop(crop_size) produces the same spatial size as RandomCrop above,
    # so ProtoTree prototype matching is unaffected.
    # No random ops → val curves are stable; train_acc_evalmode is directly
    # comparable to val_acc because both use this same transform.
    eval_transforms = transforms.Compose([
        transforms.CenterCrop(crop_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=pretrained_means, std=pretrained_stds),
    ])

    eval_transforms_rgba = transforms.Compose([
        transforms.CenterCrop(crop_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=pretrained_means_4, std=pretrained_stds_4),
    ])

    tr_rgba      = train_transforms_rgba if input_mode == "concat" else None
    tr_rgba_eval = eval_transforms_rgba  if input_mode == "concat" else None

    # ── dataset with train transform ──────────────────────────────────────────
    train_val_data = Fish_Folder(
        path_file=train_val_path,
        classes=classes,
        transform=train_transforms,
        img_size=target_size,
        padding_color=padding_color_specific,
        lang_sam_json_path=lang_sam_json_path,
        use_lang_sam=use_lang_sam,
        input_mode=input_mode,
        blend_alpha=blend_alpha,
        transform_rgba=tr_rgba,
    )

    # ── FIX: second instance with eval transform (same files, same json) ──────
    # Used to build val subsets and train-eval subsets in run_prototree.py,
    # so both are measured under identical deterministic preprocessing.
    val_data_eval = Fish_Folder(
        path_file=train_val_path,
        classes=classes,
        transform=eval_transforms,
        img_size=target_size,
        padding_color=padding_color_specific,
        lang_sam_json_path=lang_sam_json_path,
        use_lang_sam=use_lang_sam,
        input_mode=input_mode,
        blend_alpha=blend_alpha,
        transform_rgba=tr_rgba_eval,
    )

    # vis (unchanged)
    N_IMAGES = 16
    images, labels = zip(*[train_val_data[i] for i in range(N_IMAGES)])
    vis_classes = train_val_data.classes
    images = [
        im[:3] if getattr(im, "shape", None) is not None and im.shape[0] == 4 else im
        for im in images
    ]
    plot_images(images, labels, vis_classes, datatime)

    # FIX: return tuple (train_val_data, val_data_eval)
    # run_prototree.py unpacks: train_val_data, val_data_eval = fish_dataset_kfold(...)
    return train_val_data, val_data_eval


def fish_dataset_kfold_aug(train_val_path, datatime):
    classes = ["Female", "Male"]
    padding_color_specific = (0, 0, 0)  # black
    target_size = 224
    crop_rate = 0.8
    crop_size = crop_rate * target_size
    pretrained_means = [0.485, 0.456, 0.406]
    pretrained_stds  = [0.229, 0.224, 0.225]

    train_transforms = transforms.Compose([
        transforms.RandomRotation(15),
        transforms.RandomHorizontalFlip(0.5),
        transforms.RandomCrop(crop_size, padding=10),
        transforms.ToTensor(),
        transforms.Normalize(mean=pretrained_means, std=pretrained_stds),
        transforms.RandomErasing(p=0.5, scale=(0.01, 0.1), ratio=(0.1, 1), value=0, inplace=False),
    ])

    train_val_data = Fish_Folder(
        path_file=train_val_path,
        classes=classes,
        transform=train_transforms,
        img_size=target_size,
        padding_color=padding_color_specific,
    )

    N_IMAGES = 2
    original_images = []
    augmented_images = []
    labels_list = []

    for i in range(N_IMAGES):
        orig_img, aug_img, label = train_val_data[i]
        original_images.append(orig_img)
        augmented_images.append(aug_img)
        labels_list.append(label)

    classes = train_val_data.classes
    plot_images_augmentation(original_images, augmented_images, labels_list, classes, datatime)

    return train_val_data


def fish_test_dataset(
    test_path,
    lang_sam_json_path: Optional[Union[str, List[str]]] = None,
    use_lang_sam: bool = True,
    input_mode: str = "masked",
    blend_alpha: float = 0.5,
):
    classes = ["Female", "Male"]
    padding_color = (0, 0, 0)  # black
    target_size = 224
    pretrained_means   = [0.485, 0.456, 0.406]
    pretrained_stds    = [0.229, 0.224, 0.225]
    pretrained_means_4 = pretrained_means + [0.5]
    pretrained_stds_4  = pretrained_stds  + [0.25]

    test_transforms = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=pretrained_means, std=pretrained_stds),
    ])
    test_transforms_rgba = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=pretrained_means_4, std=pretrained_stds_4),
    ])
    tr_rgba = test_transforms_rgba if input_mode == "concat" else None

    test_data = Fish_Folder(
        path_file=test_path,
        classes=classes,
        transform=test_transforms,
        img_size=target_size,
        lang_sam_json_path=lang_sam_json_path,
        use_lang_sam=use_lang_sam,
        input_mode=input_mode,
        blend_alpha=blend_alpha,
        transform_rgba=tr_rgba,
    )
    return test_data


def dataload(train_path, val_path, test_path, BATCH_SIZE=8):
    classes = ["Female", "Male"]
    padding_color = (255, 255, 255)  # white
    target_size = 640
    pretrained_means = [0.485, 0.456, 0.406]
    pretrained_stds  = [0.229, 0.224, 0.225]

    train_transforms = transforms.Compose([
        transforms.RandomRotation(30),
        transforms.RandomHorizontalFlip(0.5),
        transforms.ToTensor(),
        transforms.Normalize(mean=pretrained_means, std=pretrained_stds),
    ])

    test_transforms = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=pretrained_means, std=pretrained_stds),
    ])

    train_data = Fish_Folder(path_file=train_path, classes=classes,
                             transform=train_transforms, img_size=target_size)
    val_data   = Fish_Folder(path_file=val_path,   classes=classes,
                             transform=test_transforms, img_size=target_size)
    test_data  = Fish_Folder(path_file=test_path,  classes=classes,
                             transform=test_transforms, img_size=target_size)

    print(f'Number of training examples: {len(train_data)}')
    print(f'Number of validation examples: {len(val_data)}')
    print(f'Number of testing examples: {len(test_data)}')

    train_iterator = Data.DataLoader(train_data, shuffle=True, batch_size=BATCH_SIZE)
    valid_iterator = Data.DataLoader(val_data,   batch_size=BATCH_SIZE, shuffle=False)
    test_iterator  = Data.DataLoader(test_data,  batch_size=BATCH_SIZE, shuffle=False)

    N_IMAGES = 25
    images, labels = zip(*[train_data[i] for i in range(N_IMAGES)])
    classes = test_data.classes

    return train_iterator, valid_iterator, test_iterator


def datatime(timezone='America/Los_Angeles'):
    pacific_tz = pytz.timezone(timezone)
    current_datetime = datetime.datetime.now(pacific_tz)
    formatted_datetime = current_datetime.strftime("%Y%m%d_%H_%M_%S")
    return formatted_datetime


if __name__ == "__main__":
    train_val_path = "data/txt_path_phase3/train_val_data.txt"
    test_path = "data/txt_path_phase3/test_data.txt"
    datatime_1 = datatime()
    # FIX: unpack both return values
    train_val_data, val_data_eval = fish_dataset_kfold(train_val_path, datatime_1)