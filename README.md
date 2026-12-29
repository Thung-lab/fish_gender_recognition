<div align="center">

# 🐟 FishProtoNet

### An Interpretable Framework Using Foundation Models for Fish Sex Identification

**Zheng Miao** · **Tien-Chieh Hung**<sup>✉</sup>

Department of Biological and Agricultural Engineering, **University of California, Davis**

📄 *Computers and Electronics in Agriculture*, Vol. 250, 111884 (2026)

[📄 **Paper**](https://doi.org/10.1016/j.compag.2026.111884) | [💻 **Code**](https://github.com/Thung-lab/fish_gender_recognition) | [📦 **Data**](https://drive.google.com/drive/folders/1urm4-Un4XxZrQJznLFVwb6aoLGEXlMXP)

<sub>DOI: [10.1016/j.compag.2026.111884](https://doi.org/10.1016/j.compag.2026.111884) · Code & dataset: CC BY-NC 4.0 (non-commercial use only) · Paper: Open Access (CC BY 4.0)</sub>

**Official PyTorch implementation** of the paper · Official repository: [Thung-lab/fish_gender_recognition](https://github.com/Thung-lab/fish_gender_recognition)

</div>

---

<p align="center">
  <img src="assets/fishprotonet_framework.jpg" width="100%" alt="FishProtoNet framework">
</p>
<p align="center">
  <em><b>Figure 1.</b> Overview of FishProtoNet. Fish ROIs are extracted zero-shot by Grounding DINO + SAM2 (❄ frozen), augmented, encoded by a CNN backbone, and classified by an interpretable prototype decision tree (🔥 trained).</em>
</p>

## ✨ Highlights

- **Non-invasive**: identifies the sex of the endangered delta smelt from images alone, with no biopsy or ultrasound.
- **Zero-shot fish ROIs**: Grounding DINO and SAM2 segment the fish without species-specific labels, reducing background bias.
- **Interpretable by design**: a prototype decision tree explains every prediction, using a classifier head of only 8 parameters.
- **Full life-cycle evaluation**: reaches **81.16% accuracy / 79.43% F1** post-spawning and **74.40% / 74.27%** in early spawning.
- **Systematic augmentation**: rotation, flip, random crop and random erasing are compared on Session 3 (paper, Table 2).
- **Open data**: the full FCCL delta smelt sex dataset (1601 images and the train / val / test splits) is available for download (see [Data Preparation](#-data-preparation)).

## 📖 Abstract

> Accurate sex identification in fish is vital for optimizing breeding and management strategies in aquaculture, particularly for species at risk of extinction. However, most existing methods are invasive or stressful and may cause additional mortality. We propose **FishProtoNet**, a robust, non-invasive computer vision framework for sex identification of delta smelt across its full life cycle. FishProtoNet provides interpretability through learned prototype representations while improving robustness by leveraging foundation models to reduce the influence of background noise. It consists of three components: (1) fish ROI extraction with a visual foundation model, (2) feature extraction from fish ROIs, and (3) sex identification with an interpretable prototype network.

## 🔍 Method

### ROI extraction: Grounding DINO-guided SAM2

<p align="center">
  <img src="assets/roi_extraction_module.jpg" width="92%" alt="Grounding DINO + SAM2 ROI extraction">
</p>

Grounding DINO predicts fish bounding boxes from the text prompt `"fish"`. The boxes are then passed to SAM2 as visual prompts to produce a fish mask. The background is removed before augmentation and feature extraction.

### Interpretable sex prediction

An ImageNet-pretrained **ResNet-50** (without its FC layer) extracts morphological features. A depth-3 **prototype neural tree** then routes each sample by its similarity to learned prototypes. The learned prototypes attend to biologically meaningful regions, such as the abdomen, where gonadal development changes body shape.

<p align="center">
  <img src="assets/prototype_visualization.jpg" width="80%" alt="Learned prototype visualization">
  <br><em>A learned prototype (left, yellow box) and its activation heatmap (right).</em>
</p>

## 📊 Results

**FCCL delta smelt sex dataset by life stage** (5-fold CV training, held-out test set)

| Model | Session 1 (subadult) Acc / F1 | Session 2 (early spawning) Acc / F1 | Session 3 (post-spawning) Acc / F1 | Interpretable |
| :--- | :---: | :---: | :---: | :---: |
| ResNet-50 | 49.21 / 48.88 | 54.40 / 52.34 | 73.36 / 75.56 | ✗ |
| ViT-Base | 51.50 / 50.46 | 81.60 / 81.60 | 85.50 / 84.57 | ✗ |
| **FishProtoNet** | **54.76 / 54.62** | **74.40 / 74.27** | **81.16 / 79.43** | ✓ |

<details>
<summary><b>Mixed-stage comparison (all sessions)</b></summary>

| Model | Accuracy | Precision | Recall | F1 |
| :--- | :---: | :---: | :---: | :---: |
| AlexNet | 61.25 | 59.16 | 71.07 | 64.57 |
| VGG-16 | 60.31 | 59.09 | 65.41 | 62.09 |
| ResNet-50 | 60.31 | 77.59 | 28.30 | 41.47 |
| DenseNet-121 | 64.69 | 61.98 | 74.84 | 67.81 |
| EfficientNet-B0 | 61.56 | 66.67 | 45.28 | 53.93 |
| ConvNeXt | 61.56 | 80.00 | 30.19 | 43.84 |
| **FishProtoNet** | 61.56 | 61.25 | 61.64 | 61.42 |

FishProtoNet is the only model with all four metrics above 60%. Its classifier head has 8 parameters, compared with 2.05 K to 119.55 M for the FC heads above.

</details>

## 🗂️ Repository Structure

```text
fish_gender_recognition/
├── main_tree_fish_kfold.py           # FishProtoNet training (5-fold CV)
├── main_tree_test_fish.py            # FishProtoNet test-set evaluation
├── main_classifier_fish.py           # CNN baselines: AlexNet, VGG, ResNet, DenseNet, EfficientNet, ConvNeXt
├── main_full_kfold_transformer.py    # ViT baseline
├── experiment.sh                     # experiment commands
├── data/
│   ├── load_data_from_txt_erasing_kfold.py   # data loading, augmentation, ROI masks
│   ├── txt_path_full/                # all-session split + data_full.json ROI masks
│   └── data_path/txt_path_phase{1,2,3}/      # Session 1 / 2 / 3 splits
├── metrics/                          # confusion matrices, P/R/F1, plotting
├── models/
│   ├── ProtoTree/                    # prototype neural tree
│   └── lang-segment-anything/        # Grounding DINO + SAM2 ROI extraction
└── assets/                           # README figures
```

## ⚙️ Installation

```bash
conda create -n fishprotonet python=3.10 -y
conda activate fishprotonet

pip install torch torchvision scikit-learn opencv-python pillow numpy matplotlib pytz

# Optional: ROI generation with Grounding DINO + SAM2
pip install hydra-core omegaconf
pip install "sam-2 @ git+https://github.com/facebookresearch/segment-anything-2@c2ec8e14a185632b0a5d8b161928ceb50197eddc"
```

## 📦 Data Preparation

The FCCL delta smelt sex dataset was collected at the Fish Conservation and Culture Laboratory (FCCL), UC Davis. It is released under CC BY-NC 4.0 (non-commercial use only).

**Download:** [`FCCL_DeltaSmelt_Sex.zip`](https://drive.google.com/drive/folders/1urm4-Un4XxZrQJznLFVwb6aoLGEXlMXP) on Google Drive (212 MB, SHA-256 `0912825fb8e82726a5ac691588bea9bd051049ad068807f88a8611f0e0ecf100`)

The zip contains:
- 1601 images (the 1603 collected, minus one photo that was filed under both sexes; see the README inside the zip)
- the exact train / val / test split files used in the paper
- a `README.md` with the dataset description, split statistics and license (CC BY-NC 4.0)

The ROI masks (`data/txt_path_full/data_full.json`) are provided in this repository.

> **Note.** The split script left out 6 images, so the paper experiments use 1597 of the 1603 images: 1277 train/val and 320 test. One photo (`DS-3012`, fish W23) was filed under both Female and Male in the original data. Both copies are removed from the public release, which therefore has 1601 images.

Unzip it in the repository root, move the images into place and copy the released split files over the ones in `data/` (the released splits leave out the removed `DS-3012` photo):

```bash
unzip FCCL_DeltaSmelt_Sex.zip
R=FCCL_DeltaSmelt_Sex_v1_nomask
mv $R/dataset ./dataset   # -> dataset/Fish_Delta_Smelt/<year>_<Sex>_Session_<k>/*.JPG
cp $R/splits/txt_path_full/*.txt data/txt_path_full/
for k in 1 2 3; do cp $R/splits/txt_path_phase$k/*.txt data/data_path/txt_path_phase$k/; done
```

<p align="center">
  <img src="assets/session_samples.jpg" width="95%" alt="Delta smelt samples across sessions">
</p>
<p align="center">
  <em><b>Figure 2.</b> Female and male delta smelt samples in Session 1 (subadult), Session 2 (early spawning) and Session 3 (late / post-spawning).</em>
</p>

**Split manifests.** Each line of `train_val_data.txt` / `test_data.txt` is a relative image path:

```text
dataset/Fish_Delta_Smelt/2014_Female_Session_1/xxx.JPG
```

`--data_txt` selects the split: `phase1` / `phase2` / `phase3` (Session 1/2/3) or `full` (all sessions).

**ROI masks (JSON).** When ROI masks are enabled, the loader looks for the JSON file in this order:

1. `--lang_sam_json_path`
2. `data_<data_txt>.json` (e.g. `data_full.json`)
3. `data_phase<k>.json`
4. `data.json`

## 🚀 Training

**FishProtoNet (with ROI extraction)**

```bash
CUDA_VISIBLE_DEVICES=0 python main_tree_fish_kfold.py \
  --epochs 50 --process train --dataset Delta_Smelt \
  --data_txt full --data_root data/txt_path_full \
  --lr 0.0001 --lr_block 0.001 --lr_net 1e-5 \
  --num_features 256 --depth 3 --net resnet50 \
  --freeze_epochs 100 --num_workers 4 --batch_size 16
```

**Ablation: raw images (no ROI)**. Add `--disable_lang_sam` to the command above.

**CNN baselines**

```bash
CUDA_VISIBLE_DEVICES=0 python main_classifier_fish.py --process train --backbone resnet50
```

## 🔎 Inference

**1. Evaluate FishProtoNet on the test set**

Loads a saved checkpoint and runs it on `test_data.txt` of the chosen split. The metrics are written to `test_best_model.txt` inside the checkpoint folder.

```bash
CUDA_VISIBLE_DEVICES=0 python main_tree_test_fish.py \
  --prototree log/prototree/<run_id>/checkpoints/best_test_model \
  --data_txt full --data_root data/txt_path_full
```

Use `--data_txt phase1|phase2|phase3` to evaluate a single session. Add `--disable_lang_sam` if the model was trained on raw images (no ROI).

**2. Explain a single prediction (local explanation)**

Shows the decision path through the prototype tree for one image, or for every image in a folder. The prototypes, matched patches and heatmaps are saved to `--results_dir`.

```bash
cd models/ProtoTree
CUDA_VISIBLE_DEVICES=0 python main_explain_local_fish.py --process test \
  --dataset Delta_Smelt --data_txt phase3 \
  --log_dir ../../log/prototree/<run_id> \
  --prototree ../../log/prototree/<run_id>/checkpoints/best_test_model \
  --sample_dir <path/to/image_or_folder> \
  --results_dir local_explanations --num_workers 1
```

**3. Evaluate CNN baselines**

```bash
CUDA_VISIBLE_DEVICES=0 python main_classifier_fish.py --process test \
  --backbone resnet50 --data_txt full --data_root data/txt_path_full \
  --checkpoint log/classifier_fish/<run_id>/best_model.pth
```

**4. Precision / recall / F1 summary**

```bash
python metrics/save_forward_cm.py    # confusion matrices for classifier_fish runs
python metrics/save_test_metrics.py  # acc + per-class P/R/F1 -> test_metrics.txt in each run folder
```

## 📁 Outputs

Each run writes a timestamped folder `log/prototree/prototreeYYYYMMDD_HH_MM_SS/` containing:

- `run.log`: the exact command, working directory and CUDA environment
- `log.txt` and `log_epoch_overview.csv`: training curves
- `metadata/`: the run arguments
- `checkpoints/`: `latest/`, `best_train_model/`, `best_test_model/`, `epoch_<N>/`

## 📝 Citation

If you find this work useful, please cite:

```bibtex
@article{miao2026fishprotonet,
  title   = {An interpretable framework using foundation models for fish sex identification},
  author  = {Miao, Zheng and Hung, Tien-Chieh},
  journal = {Computers and Electronics in Agriculture},
  volume  = {250},
  pages   = {111884},
  year    = {2026},
  doi     = {10.1016/j.compag.2026.111884}
}
```

## ⚖️ License

This project is for **non-commercial use only**.

- **Code:** [CC BY-NC 4.0](LICENSE). Third-party code under `models/ProtoTree/` (MIT), `models/SupContrast/` (BSD-2-Clause), `models/lang-segment-anything/` and `torch-cam/` (Apache-2.0) keeps its own license.
- **Dataset:** CC BY-NC 4.0 (see [Data Preparation](#-data-preparation)).

For commercial use, please contact the authors.

<p align="center"><sub>Figures are reproduced from the open-access article (CC BY 4.0). © 2026 The Authors.</sub></p>
