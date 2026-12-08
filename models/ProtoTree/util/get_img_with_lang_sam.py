import os
import json
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import cv2
import pdb

from collections import defaultdict

def normalize_image_path(path: str) -> str:
    """
    Normalize a path to improve matching robustness across txt/json formats.
    Handles:
    - optional leading slash differences
    - optional '/Delta_Smelt' segment
    - duplicated slashes
    """
    p = (path or "").strip().replace("\\", "/")
    p = p.replace("/Delta_Smelt", "")
    p = p.lstrip("/")
    while "//" in p:
        p = p.replace("//", "/")
    return p


def _build_index(data: list, query_key: str) -> dict:
    index = defaultdict(list)
    for item in data:
        if query_key in item:
            norm_key = normalize_image_path(item[query_key])
            index[norm_key].append(item)
    return index


def _parse_json_payload(raw_obj):
    # Some json files store a JSON-string payload; others store a list directly.
    if isinstance(raw_obj, str):
        return json.loads(raw_obj)
    return raw_obj


def search_ele(data, query_key: str, query_value: str):
    # data can be either:
    # - raw list of json items
    # - pre-built index dict from normalized imagePath to list[items]
    if isinstance(data, dict):
        index = data
    else:
        index = _build_index(data, query_key)

    norm_query = normalize_image_path(query_value)
    matches = index.get(norm_query, [])
    if matches:
        return matches

    # Fallback: match by basename when folder prefixes differ across txt/json sources.
    basename = os.path.basename(norm_query)
    if not basename:
        return []
    by_name = []
    for k, v in index.items():
        if k.endswith("/" + basename) or k == basename:
            by_name.extend(v)

    if len(by_name) > 1:
        print(f"[WARN] Multiple polygon candidates by filename for {query_value}; using first match.")
    return by_name

def build_polygon_mask(height: int, width: int, masks_polygen: list) -> np.ndarray:
    """Binary mask 0/255 matching image size."""
    mask = np.zeros((height, width), dtype=np.uint8)
    for mask_polygen in masks_polygen:
        points = np.array(mask_polygen["points"], dtype=np.int32)
        cv2.fillPoly(mask, [points], color=255)
    return mask


def merge_img_mask(image_path, masks_polygen):
    image = Image.open(image_path).convert("RGB")
    image_array = np.asarray(image)

    height, width = image_array.shape[:2]
    mask = build_polygon_mask(height, width, masks_polygen)
    img_subtract_with_mask = cv2.bitwise_and(image_array, image_array, mask=mask)

    return img_subtract_with_mask


def blend_masked_and_original(orig_rgb: np.ndarray, masked_rgb: np.ndarray, alpha: float) -> np.ndarray:
    """alpha * orig + (1-alpha) * masked (RGB uint8)."""
    a = float(np.clip(alpha, 0.0, 1.0))
    out = (a * orig_rgb.astype(np.float32) + (1.0 - a) * masked_rgb.astype(np.float32)).round()
    return np.clip(out, 0, 255).astype(np.uint8)


def attention_mean_background(orig_rgb: np.ndarray, mask_hw: np.ndarray) -> np.ndarray:
    """
    Spatial attention-style mix: foreground = original, background = per-channel global mean
    (soft outside fish region).
    """
    m = (mask_hw.astype(np.float32) / 255.0)[..., None]
    orig_f = orig_rgb.astype(np.float32)
    mean = orig_f.mean(axis=(0, 1), keepdims=True)
    out = orig_f * m + (1.0 - m) * mean
    return np.clip(out, 0, 255).astype(np.uint8)


def rgba_concat_rgb_mask(orig_rgb: np.ndarray, mask_hw: np.ndarray) -> np.ndarray:
    """HxWx4 uint8: RGB + mask channel (for concat mode / RGBA PIL)."""
    if mask_hw.ndim == 2:
        a = mask_hw[..., None]
    else:
        a = mask_hw
    return np.concatenate([orig_rgb, a], axis=2)

def save_two_img(image_array, subtracted_image, save_path):
    # Save the subtracted image with mask
    combined_figure = np.hstack((image_array, subtracted_image))
    Image.fromarray(combined_figure).save(save_path)
    # print(f"Saved combined_figure: {save_path}")
    # subtracted_image_path = os.path.join(save_dir, f"subtracted_{os.path.basename(image_path)}")

# Load json
def load_json(json_source):
    """
    json_source can be:
    - str file path
    - str directory path (loads all *.json in that dir)
    - comma-separated str of file paths
    - list of file paths
    """
    json_files = []
    if isinstance(json_source, (list, tuple)):
        json_files = [p for p in json_source if p]
    elif isinstance(json_source, str):
        s = json_source.strip()
        if "," in s:
            json_files = [p.strip() for p in s.split(",") if p.strip()]
        elif os.path.isdir(s):
            json_files = sorted(glob.glob(os.path.join(s, "*.json")))
        else:
            json_files = [s]
    else:
        raise TypeError(f"Unsupported json source type: {type(json_source)}")

    merged_index = defaultdict(list)
    for jf in json_files:
        with open(jf, "r") as f:
            annotations = json.load(f)
            lang_sam_masks = _parse_json_payload(annotations)
        part_index = _build_index(lang_sam_masks, "imagePath")
        for k, vals in part_index.items():
            merged_index[k].extend(vals)
    # Pre-build merged index once for faster lookup during dataset iteration.
    return merged_index

def _read_orig_rgb_np(image_path: str) -> np.ndarray:
    image = Image.open(image_path).convert("RGB")
    return np.asarray(image)


def get_processed_image_array(
    lang_sam_masks: list,
    image_path: str,
    mode: str,
    blend_alpha: float,
    save_dir: str,
    write_debug_pair: bool = True,
):
    """
    Build model input as numpy (RGB uint8, or RGBA uint8 for concat).

    Modes:
      - masked: polygon foreground, background zeroed (same as legacy LangSAM crop).
      - blend: alpha * orig + (1-alpha) * masked
      - attention: foreground = orig, background = image global mean per channel
      - concat: HxWx4 uint8, channels = R,G,B,mask

    Fallback when polygon missing: return original RGB (and for concat, mask channel = 255).
    Returns:
        (array, num_channels) where num_channels is 3 or 4
    """
    if not os.path.exists(save_dir):
        os.makedirs(save_dir, exist_ok=True)

    query_mask_polygen = search_ele(lang_sam_masks, "imagePath", image_path)
    orig_rgb = _read_orig_rgb_np(image_path)

    if not query_mask_polygen:
        print(f"[WARN] No lang_sam polygon found for image: {image_path}")
        if mode == "concat":
            h, w = orig_rgb.shape[:2]
            rgba = rgba_concat_rgb_mask(orig_rgb, np.full((h, w), 255, dtype=np.uint8))
            return rgba, 4
        return orig_rgb, 3

    masks_polygen = query_mask_polygen[0].get("shapes", [])
    if not masks_polygen:
        print(f"[WARN] Empty shapes in lang_sam annotation for image: {image_path}")
        if mode == "concat":
            h, w = orig_rgb.shape[:2]
            rgba = rgba_concat_rgb_mask(orig_rgb, np.full((h, w), 255, dtype=np.uint8))
            return rgba, 4
        return orig_rgb, 3

    height, width = orig_rgb.shape[:2]
    mask = build_polygon_mask(height, width, masks_polygen)
    masked_rgb = cv2.bitwise_and(orig_rgb, orig_rgb, mask=mask)

    if mode == "masked":
        out = masked_rgb
    elif mode == "blend":
        out = blend_masked_and_original(orig_rgb, masked_rgb, blend_alpha)
    elif mode == "attention":
        out = attention_mean_background(orig_rgb, mask)
    elif mode == "concat":
        out = rgba_concat_rgb_mask(orig_rgb, mask)
    else:
        raise ValueError(f"Unknown lang_sam mode: {mode}")

    if write_debug_pair and mode != "concat":
        save_image_path = os.path.join(save_dir, f"combined_{os.path.basename(image_path)}")
        save_two_img(orig_rgb, out if out.shape[-1] == 3 else out[..., :3], save_image_path)

    if mode == "concat":
        return out, 4
    return out, 3


def get_img_mask(lang_sam_masks:list, image_path:str, save_dir:str):
    """
    Legacy: masked RGB only (polygon foreground, black background).
    """
    arr, _ = get_processed_image_array(
        lang_sam_masks, image_path, "masked", blend_alpha=1.0, save_dir=save_dir, write_debug_pair=True
    )
    return arr




if __name__ == "__main__":

    # Visualize results from the generated JSON
    json_path = "/workspace/data/txt_path_phase1/data_phase1.json"
    image_dir = "results/phase1"  # Replace with your image directory
    if not os.path.exists(image_dir):
        os.makedirs(image_dir)
    process_and_visualize_from_json(json_path, image_dir)