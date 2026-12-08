import os
import json

ROOT = "/data/users/zheng/projects/fish_gender_recognition"

# 根据你现在的结构：data/data_path/txt_path_phase*/data_phase*.json
DATA_PATH_ROOT = os.path.join(ROOT, "data", "data_path")

PHASE_CONFIG = [
    ("txt_path_phase1", "data_phase1.json"),
    ("txt_path_phase2", "data_phase2.json"),
    ("txt_path_phase3", "data_phase3.json"),
]

OUT_DIR = os.path.join(DATA_PATH_ROOT, "txt_path_full")
OUT_FILE = os.path.join(OUT_DIR, "data_full.json")


def _load_phase_json(path: str):
    """兼容你之前的格式：文件里可能是 JSON 字符串，也可能是 list。"""
    with open(path, "r") as f:
        payload = json.load(f)
    if isinstance(payload, str):
        return json.loads(payload)
    return payload


def main():
    all_items = []

    for subdir, filename in PHASE_CONFIG:
        json_path = os.path.join(DATA_PATH_ROOT, subdir, filename)
        if not os.path.exists(json_path):
            raise FileNotFoundError(f"Missing json: {json_path}")
        print(f"Loading {json_path} ...")
        items = _load_phase_json(json_path)
        if not isinstance(items, list):
            raise TypeError(f"Expected list in {json_path}, got {type(items)}")
        all_items.extend(items)

    os.makedirs(OUT_DIR, exist_ok=True)
    with open(OUT_FILE, "w") as f:
        json.dump(all_items, f)
    print(f"Saved merged full json: {OUT_FILE}")
    print(f"Total annotations: {len(all_items)}")


if __name__ == "__main__":
    main()