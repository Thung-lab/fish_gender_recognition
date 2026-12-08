docker exec -it zheng_learning /bin/bash
sh into_docker.sh zheng_learning
python main_full.py


# 20250209_12_04_56
python main_full_kfold_transformer.py --data_txt phase_1 --process test --weight_path 20250209_12_04_56

python main_full_kfold_transformer.py --data_txt phase_2 --process train 
python main_full_kfold_transformer.py --data_txt phase_2 --process test --weight_path 20250209_14_18_09

python main_full_kfold_transformer.py --data_txt phase_3 --process train 
python main_full_kfold_transformer.py --data_txt phase_3 --process test --weight_path 20250209_14_55_10


python main_full_kfold_transformer.py --data_txt txt_path_full --process train 
python main_full_kfold_transformer.py --data_txt txt_path_full --process test --weight_path 20250209_17_54_23

# 20250214
cd models/ProtoTree
python main_tree_fish.py --process train
python main_tree_fish.py --epochs 50  --process train --dataset Delta_Smelt --data_txt phase2 --lr 0.001 --lr_block 0.001 --lr_net 1e-5 --num_features 256 --depth 3 --net resnet50 --freeze_epochs 100  --num_workers 0 --batch_size 64 --optimizer SGD

python main_tree_fish.py --epochs 50 --process train --dataset Delta_Smelt --data_txt phase2 --lr 0.0001 --lr_block 0.001 --lr_net 1e-5 --num_features 256 --depth 3 --net resnet50 --freeze_epochs 100  --num_workers 4 --batch_size 64 --optimizer SGD --device 1

# 20250218

python main_explain_local_fish.py  --process test --log_dir /workspace/log/prototree/prototree20250217_16_14_31 --dataset Delta_Smelt --data_txt phase2 \
--sample_dir /dataset/Fish_Delta_Smelt/2013_Female_Session_2/DS-1412-4_2-[2013-03-26]-[13-16]-FCCL.JPG \
--prototree /workspace/log/prototree/prototree20250217_16_14_31/checkpoints/best_test_model --num_workers 1


python main_explain_local_fish.py  --process test --log_dir /workspace/log/prototree/prototree20250217_16_14_31 --dataset Delta_Smelt --data_txt phase2 \
--sample_dir /dataset/Fish_Delta_Smelt/ 2014_Male_Session_2/DS-1626-3_2-[2015-1-14]-FCCL-L.JPG \
--prototree /workspace/log/prototree/prototree20250217_16_14_31/checkpoints/best_test_model --num_workers 1

# 20250226
conda activate long-sam
cd /models/Prototree
python main_tree_fish.py --epochs 50 --process train --dataset Delta_Smelt --data_txt phase2 --lr 0.0001 --lr_block 0.001 --lr_net 1e-5 --num_features 256 --depth 3 --net resnet50 --freeze_epochs 100  --num_workers 4 --batch_size 64
python main_tree_fish.py --epochs 50 --process train --dataset Delta_Smelt --data_txt phase2 --lr 0.0001 --lr_block 0.001 --lr_net 1e-5 --num_features 256 --depth 3 --net resnet50 --freeze_epochs 100  --num_workers 4 --batch_size 128 

python main_tree_fish.py --epochs 50 --process train --dataset Delta_Smelt --data_txt phase3 --lr 0.0001 --lr_block 0.001 --lr_net 1e-5 --num_features 256 --depth 3 --net resnet50 --freeze_epochs 100  --num_workers 4 --batch_size 128


python main_tree_fish_kfold.py --epochs 50 --process train --dataset Delta_Smelt --data_txt phase3 --lr 0.0001 --lr_block 0.001 --lr_net 1e-5 --num_features 256 --depth 3 --net resnet50 --freeze_epochs 100  --num_workers 4 --batch_size 128

python main_tree_fish_kfold.py --epochs 50 --process train --dataset Delta_Smelt --data_txt phase1 --lr 0.0001 --lr_block 0.001 --lr_net 1e-5 --num_features 256 --depth 3 --net resnet50 --freeze_epochs 100  --num_workers 4 --batch_size 128

python main_tree_fish_kfold.py --epochs 50 --process train --dataset Delta_Smelt --data_txt phase2 --lr 0.0001 --lr_block 0.001 --lr_net 1e-5 --num_features 256 --depth 3 --net resnet50 --freeze_epochs 100  --num_workers 4 --batch_size 128


python main_tree_test_fish.py --prototree /workspace/log/prototree/prototree20250226_20_21_18/checkpoints/best_test_model  --data_txt phase2

python main_tree_test_fish.py --prototree /workspace/log/prototree/prototree20250226_17_53_55/checkpoints/best_test_model  --data_txt phase3

python main_tree_test_fish.py --prototree /workspace/log/prototree/prototree20250226_19_47_22/checkpoints/best_test_model  --data_txt phase1

python main_explain_local_fish.py  --process test --log_dir /workspace/log/prototree/prototree20250226_20_21_18 --dataset Delta_Smelt --data_txt phase2 \
--sample_dir /dataset/Fish_Delta_Smelt/2014_Male_Session_2/DS-1626-3_2-[2015-1-14]-FCCL-L.JPG \
--prototree /workspace/log/prototree/prototree20250226_20_21_18/checkpoints/best_test_model --num_workers 1


python main_explain_local_fish.py  --process test --log_dir /workspace/log/prototree/prototree20250226_20_21_18 --dataset Delta_Smelt --data_txt phase2 \
--sample_dir /dataset/Fish_Delta_Smelt/2014_Female_Session_2/DS-2499-3_2-[2015-1-15]-FCCL-H.JPG \
--prototree /workspace/log/prototree/prototree20250226_20_21_18/checkpoints/best_test_model --num_workers 1


python main_full_kfold_base.py --data_txt phase_2 --process test --weight_path /workspace/weights/20241015_18_44_23


## 2026 04 02
'''
I need to implement the following tasks:
- Mix phases of dalta smelt - fish gender recognition
- Ablation study of SAM for fish ROIs
- Model comparision for fish gender recognition
'''
CUDA_VISIBLE_DEVICES=5 python main_tree_fish_kfold.py --epochs 50 --process train --dataset Delta_Smelt --data_txt phase3 --lr 0.0001 --lr_block 0.001 --lr_net 1e-5 --num_features 256 --depth 3 --net resnet50 --freeze_epochs 100  --num_workers 4 --batch_size 128



pip install hydra-core omegaconf
pip install "sam-2 @ git+https://github.com/facebookresearch/segment-anything-2@c2ec8e14a185632b0a5d8b161928ceb50197eddc"
pip install gradio==5.0.2 litserve==0.2.3 opencv-python-headless==4.10.0.84 pydantic==2.9.2 transformers==4.44.2 uvloop==0.20.0 supervision==0.23.0

CUDA_VISIBLE_DEVICES=5 python models/lang-segment-anything/fish_segment.py



sed -i 's|^/||' /data/users/zheng/projects/fish_gender_recognition/data/txt_path_full/train_val_data.txt
sed -i 's|^/||' /data/users/zheng/projects/fish_gender_recognition/data/txt_path_full/test_data.txt

## enable lang_sam
# main_tree_fish_kfold: on successful run end, auto-writes train_valid_curves.pdf + .png under log/prototree/<run_id>/
# (equivalent to: PYTHONPATH=models/ProtoTree python -m util.plot_training_curves .../log_epoch_overview.csv --both)
# Two-phase (layer4.2 first, then ProtoTree): --schedule_last_conv_then_prototree + --freeze_epochs = phase-1 length.
CUDA_VISIBLE_DEVICES=5 python main_tree_fish_kfold.py \
  --epochs 20 --process train --dataset Delta_Smelt \
  --data_txt full \
  --data_root data/txt_path_full \
  --lr 0.0001 --lr_block 0.001 --lr_net 1e-5 \
  --num_features 256 --depth 3 --net resnet50 \
  --schedule_last_conv_then_prototree \
  --freeze_epochs 50 --num_workers 4 --batch_size 128 --seed 36


CUDA_VISIBLE_DEVICES=5 python main_tree_fish_kfold.py \
  --epochs 20 --process train --dataset Delta_Smelt \
  --data_txt full \
  --data_root data/txt_path_full \
  --lr 0.0001 --lr_block 0.001 --lr_net 1e-5 \
  --num_features 256 --depth 3 --net resnet50 \
  --freeze_epochs 20 --num_workers 4 --batch_size 128 --seed 36



CUDA_VISIBLE_DEVICES=5 python main_tree_test_fish.py \
  --prototree log/prototree/prototree20260403_15_08_08/checkpoints/best_test_model \
  --data_txt full \
  --data_root data/txt_path_full \
  --batch_size 128 \
  --seed 36 \
  --save_log test_best_model.txt

CUDA_VISIBLE_DEVICES=5 python main_tree_fish_kfold_revised.py \
  --epochs 50 --process train --dataset Delta_Smelt \
  --data_txt full \
  --data_root data/txt_path_full \
  --lr 0.0001 --lr_block 0.001 --lr_net 1e-5 \
  --num_features 256 --depth 3 --net resnet50 \
  --freeze_epochs 50 --num_workers 4 --batch_size 128 --seed 36\
  --verify_fish_labels

CUDA_VISIBLE_DEVICES=5 python main_tree_fish_kfold_revised.py \
  --epochs 50 --process train --dataset Delta_Smelt \
  --data_txt full \
  --data_root data/txt_path_full \
  --lr 0.0001 --lr_block 0.001 --lr_net 1e-5 \
  --num_features 256 --depth 3 --net resnet50 \
  --freeze_epochs 20 \
  --schedule_last_conv_then_prototree \
  --train_resnet_backbone \
  --num_workers 4 --batch_size 128 --seed 36  --num_workers 4 --batch_size 128 --seed 36


CUDA_VISIBLE_DEVICES=5 python main_tree_fish_kfold_revised.py \
  --epochs 50 --process train --dataset Delta_Smelt \
  --data_txt phase3 \
  --data_root data/data_path/txt_path_phase3 \
  --lr 0.0001 --lr_block 0.001 --lr_net 1e-5 \
  --num_features 256 --depth 3 --net resnet50 \
  --freeze_epochs 20 \
  --num_workers 4 --batch_size 128 --seed 36

CUDA_VISIBLE_DEVICES=4 python main_tree_test_fish.py \
  --prototree log/prototree/prototree20260405_01_37_41/checkpoints/best_test_model \
  --data_txt full \
  --data_root data/txt_path_full \
  --enable_lang_sam

CUDA_VISIBLE_DEVICES=5 python main_tree_fish_kfold_revised.py \
  --epochs 50 --process train --dataset Delta_Smelt \
  --data_txt full \
  --data_root data/txt_path_full \
  --lr 0.0001 --lr_block 0.001 --lr_net 1e-5 \
  --num_features 256 --depth 3 --net resnet50 \
  --freeze_epochs 20 \
  --schedule_last_conv_then_prototree \
  --train_resnet_backbone \
  --num_workers 4 --batch_size 128 --seed 36 \
  --disable_lang_sam

cd /data/users/zheng/projects/fish_gender_recognition

CUDA_VISIBLE_DEVICES=4 python main_tree_test_fish.py \
  --prototree log/prototree/prototree20260405_03_30_53/checkpoints/best_test_model \
  --data_txt full \
  --data_root data/txt_path_full \
  --disable_lang_sam

CUDA_VISIBLE_DEVICES=5 python main_tree_fish_kfold_revised.py \
  --epochs 50 --process train --dataset Delta_Smelt \
  --data_txt full \
  --data_root data/txt_path_full \
  --lr 0.0001 --lr_block 0.001 --lr_net 1e-5 \
  --num_features 256 --depth 3 --net resnet50 \
  --freeze_epochs 50 --num_workers 4 --batch_size 128 --seed 36 \
  --disable_lang_sam

CUDA_VISIBLE_DEVICES=5 python main_tree_fish_kfold_revised.py \
  --epochs 20 --process train --dataset Delta_Smelt \
  --data_txt phase3 \
  --data_root data/data_path/txt_path_phase3 \
  --lr 0.0001 --lr_block 0.001 --lr_net 1e-5 \
  --num_features 256 --depth 3 --net resnet50 \
  --freeze_epochs 20 --num_workers 4 --batch_size 128 --seed 36


CUDA_VISIBLE_DEVICES=4 python main_tree_fish_kfold.py --epochs 50 --process train --dataset Delta_Smelt --data_txt phase3 --lr 0.0001 --lr_block 0.001 --lr_net 1e-5 --num_features 256 --depth 3 --net resnet50 --freeze_epochs 100  --num_workers 4 --batch_size 128

CUDA_VISIBLE_DEVICES=6 python main_full_kfold_old.py --epochs 50 --process train --dataset Delta_Smelt --data_txt phase3 --lr 0.0001 --lr_block 0.001 --lr_net 1e-5 --num_features 256 --depth 3 --net resnet50 --freeze_epochs 100  --num_workers 4 --batch_size 128


CUDA_VISIBLE_DEVICES=6 python main_full_kfold_base.py --epochs 50 --process train --dataset Delta_Smelt --data_txt phase3 --lr 0.0001 --lr_block 0.001 --lr_net 1e-5 --num_features 256 --depth 3 --net resnet50 --freeze_epochs 100  --num_workers 4 --batch_size 128


CUDA_VISIBLE_DEVICES=5 python main_tree_fish_sam.py \
  --epochs 20 --process train --dataset Delta_Smelt \
  --data_txt full \
  --data_root data/txt_path_full \
  --lr 0.0001 --lr_block 0.001 --lr_net 1e-5 \
  --num_features 256 --depth 3 --net resnet50 \
  --freeze_epochs 20 --num_workers 4 --batch_size 128 --seed 36

CUDA_VISIBLE_DEVICES=4 python main_tree_fish_kfold.py \
  --prototree log/prototree/prototree20260403_03_03_15/checkpoints/best_test_model \
  --data_txt full \
  --data_root data/txt_path_full \
  --enable_lang_sam

## disable lang_sam
CUDA_VISIBLE_DEVICES=6 python main_tree_fish_sam.py \
  --epochs 50 --process train --dataset Delta_Smelt \
  --data_txt full \
  --data_root data/txt_path_full \
  --disable_lang_sam  \
  --lr 0.0001 --lr_block 0.001 --lr_net 1e-5 \
  --num_features 256 --depth 3 --net resnet50 \
  --freeze_epochs 100 --num_workers 4 --batch_size 128 --seed 36

CUDA_VISIBLE_DEVICES=4 python main_tree_test_fish.py \
  --prototree log/prototree/prototree20260403_03_16_20/checkpoints/best_test_model \
  --data_txt full \
  --data_root data/txt_path_full \
  --disable_lang_sam


CUDA_VISIBLE_DEVICES=6 python main_tree_fish_sam.py \
  --epochs 50 --process train --dataset Delta_Smelt \
  --data_txt full \
  --data_root data/txt_path_full \
  --input_mode blend --blend_alpha 0.5 \
  --lang_sam_json_path data/txt_path_full/data_full.json \
  --seed 36 \
  --lr 0.0001 --lr_block 0.001 --lr_net 1e-5 \
  --num_features 256 --depth 3 --net resnet50 \
  --freeze_epochs 100 --num_workers 4 --batch_size 128

CUDA_VISIBLE_DEVICES=7 python main_tree_fish_kfold.py \
  --epochs 50 --process train --dataset Delta_Smelt \
  --data_txt full \
  --data_root data/txt_path_full \
  --input_mode concat \
  --lang_sam_json_path data/txt_path_full/data_full.json \
  --seed 36 \
  --lr 0.0001 --lr_block 0.001 --lr_net 1e-5 \
  --num_features 256 --depth 3 --net resnet50 \
  --freeze_epochs 100 --num_workers 4 --batch_size 128

CUDA_VISIBLE_DEVICES=7 python main_tree_fish_kfold.py \
  --epochs 50 --process train --dataset Delta_Smelt \
  --data_txt full \
  --data_root data/txt_path_full \
  --input_mode attention \
  --lang_sam_json_path data/txt_path_full/data_full.json \
  --seed 36 \
  --lr 0.0001 --lr_block 0.001 --lr_net 1e-5 \
  --num_features 256 --depth 3 --net resnet50 \
  --freeze_epochs 100 --num_workers 4 --batch_size 128


cd /data/users/zheng/projects/fish_gender_recognition/models/ProtoTree

CUDA_VISIBLE_DEVICES=7 python main_tree.py \
  --process train \
  --data_txt full \
  --data_root data/txt_path_full \
  --dataset Delta_Smelt \
  --epochs 50 \
  --log_dir ./runs/prototree_fish_cubhparams \
  --lr 0.001 --lr_block 0.001 --lr_net 1e-5 \
  --num_features 256 --depth 9 \
  --net resnet50_inat \
  --freeze_epochs 30 \
  --milestones 60,70,80,90,100 \
  --num_workers 4


CUDA_VISIBLE_DEVICES=6 python main_classifier_fish.py --process train \
  --backbone efficientnet_b0 \
  --data_txt phase3 \
  --data_root data/data_path/txt_path_phase3 \
  --epochs 50 --batch_size 128 --lr 1e-4 --seed 36

# --- Plain CNN baseline (no ProtoTree, no LangSAM; original RGB). See log/*/discussion_notes.txt ---
# Full fine-tuning vs linear probe: omit --train_head_only vs add --train_head_only.
# Backbone ablation (reviewer "modern backbone"): swap --backbone convnext_tiny vs efficientnet_b0, same seed.
CUDA_VISIBLE_DEVICES=6 python main_classifier_fish.py --process train \
  --backbone efficientnet_b0 \
  --data_txt full --data_root data/txt_path_full \
  --epochs 50 --batch_size 128 --lr 1e-4 --seed 36

CUDA_VISIBLE_DEVICES=6 python main_classifier_fish.py --process train \
  --backbone efficientnet_b0 \
  --data_txt full --data_root data/txt_path_full \
  --epochs 50 --batch_size 128 --lr 1e-4 --seed 36 \
  --train_head_only

# CUDA_VISIBLE_DEVICES=6 python main_classifier_fish.py --process train \
#   --backbone convnext_tiny --data_txt full --data_root data/txt_path_full \
#   --epochs 50 --batch_size 128 --lr 1e-4 --seed 36

# Test: prints accuracy + F1; writes test_metrics.txt in the same folder as --checkpoint
CUDA_VISIBLE_DEVICES=6 python main_classifier_fish.py --process test \
  --backbone efficientnet_b0 \
  --data_txt full \
  --data_root data/txt_path_full \
  --checkpoint /data/users/zheng/projects/fish_gender_recognition/log/classifier_fish/efficientnet_b0_head_20260405_18_08_18/best_model.pth \
  --batch_size 128 \
  --seed 36


CUDA_VISIBLE_DEVICES=7 python main_classifier_fish.py --process train \
  --backbone convnext_base \
  --data_txt full \
  --data_root data/txt_path_full \
  --epochs 50 \
  --batch_size 128 \
  --lr 1e-4 \
  --seed 36 \
  --train_head_only

CUDA_VISIBLE_DEVICES=7 python main_classifier_fish.py --process test \
  --backbone convnext_base \
  --data_txt full \
  --data_root data/txt_path_full \
  --checkpoint /data/users/zheng/projects/fish_gender_recognition/log/classifier_fish/convnext_base_head_20260405_18_27_58/best_model.pth \
  --batch_size 128 \
  --seed 36


## ── Additional torchvision baselines (linear probe, 20 epochs, same hyperparams) ──
## Each block: train → test. After train completes, replace <TS> in the test
## --checkpoint path with the actual timestamp printed by the train run.

## VGG16
CUDA_VISIBLE_DEVICES=7 python main_classifier_fish.py --process train \
  --backbone vgg16 \
  --data_txt full \
  --data_root data/txt_path_full \
  --epochs 20 \
  --batch_size 128 \
  --lr 1e-4 \
  --seed 36 \
  --train_head_only

CUDA_VISIBLE_DEVICES=7 python main_classifier_fish.py --process test \
  --backbone vgg16 \
  --data_txt full \
  --data_root data/txt_path_full \
  --checkpoint /data/users/zheng/projects/fish_gender_recognition/log/classifier_fish/vgg16_head_<TS>/best_model.pth \
  --batch_size 128 \
  --seed 36

## ResNet50
CUDA_VISIBLE_DEVICES=7 python main_classifier_fish.py --process train \
  --backbone resnet50 \
  --data_txt full \
  --data_root data/txt_path_full \
  --epochs 20 \
  --batch_size 128 \
  --lr 1e-4 \
  --seed 36 \
  --train_head_only

CUDA_VISIBLE_DEVICES=7 python main_classifier_fish.py --process test \
  --backbone resnet50 \
  --data_txt full \
  --data_root data/txt_path_full \
  --checkpoint /data/users/zheng/projects/fish_gender_recognition/log/classifier_fish/resnet50_head_<TS>/best_model.pth \
  --batch_size 128 \
  --seed 36

## DenseNet121 (torchvision has no densenet101; 121 is the closest)
CUDA_VISIBLE_DEVICES=7 python main_classifier_fish.py --process train \
  --backbone densenet121 \
  --data_txt full \
  --data_root data/txt_path_full \
  --epochs 20 \
  --batch_size 128 \
  --lr 1e-4 \
  --seed 36 \
  --train_head_only

CUDA_VISIBLE_DEVICES=7 python main_classifier_fish.py --process test \
  --backbone densenet121 \
  --data_txt full \
  --data_root data/txt_path_full \
  --checkpoint /data/users/zheng/projects/fish_gender_recognition/log/classifier_fish/densenet121_head_<TS>/best_model.pth \
  --batch_size 128 \
  --seed 36

## AlexNet
CUDA_VISIBLE_DEVICES=5 python main_classifier_fish.py --process train \
  --backbone alexnet \
  --data_txt full \
  --data_root data/txt_path_full \
  --epochs 20 \
  --batch_size 128 \
  --lr 1e-4 \
  --seed 36 \
  --train_head_only

CUDA_VISIBLE_DEVICES=5 python main_classifier_fish.py --process test \
  --backbone alexnet \
  --data_txt full \
  --data_root data/txt_path_full \
  --checkpoint /data/users/zheng/projects/fish_gender_recognition/log/classifier_fish/alexnet_head_<TS>/best_model.pth \
  --batch_size 128 \
  --seed 36

## GoogLeNet (Inception v1, aux_logits=False auto-applied in build_model)
CUDA_VISIBLE_DEVICES=5 python main_classifier_fish.py --process train \
  --backbone googlenet \
  --data_txt full \
  --data_root data/txt_path_full \
  --epochs 20 \
  --batch_size 128 \
  --lr 1e-4 \
  --seed 36 \
  --train_head_only

CUDA_VISIBLE_DEVICES=5 python main_classifier_fish.py --process test \
  --backbone googlenet \
  --data_txt full \
  --data_root data/txt_path_full \
  --checkpoint /data/users/zheng/projects/fish_gender_recognition/log/classifier_fish/googlenet_head_<TS>/best_model.pth \
  --batch_size 128 \
  --seed 36

## EfficientNet-B0 — new 20-epoch run (existing 50-epoch run kept separately)
CUDA_VISIBLE_DEVICES=5 python main_classifier_fish.py --process train \
  --backbone efficientnet_b0 \
  --data_txt full \
  --data_root data/txt_path_full \
  --epochs 20 \
  --batch_size 128 \
  --lr 1e-4 \
  --seed 36 \
  --train_head_only

CUDA_VISIBLE_DEVICES=5 python main_classifier_fish.py --process test \
  --backbone efficientnet_b0 \
  --data_txt full \
  --data_root data/txt_path_full \
  --checkpoint /data/users/zheng/projects/fish_gender_recognition/log/classifier_fish/efficientnet_b0_head_<TS>/best_model.pth \
  --batch_size 128 \
  --seed 36

## ConvNeXt-Base — new 20-epoch run (existing 50-epoch run kept separately)
CUDA_VISIBLE_DEVICES=7 python main_classifier_fish.py --process train \
  --backbone convnext_base \
  --data_txt full \
  --data_root data/txt_path_full \
  --epochs 20 \
  --batch_size 128 \
  --lr 1e-4 \
  --seed 36 \
  --train_head_only

CUDA_VISIBLE_DEVICES=7 python main_classifier_fish.py --process test \
  --backbone convnext_base \
  --data_txt full \
  --data_root data/txt_path_full \
  --checkpoint /data/users/zheng/projects/fish_gender_recognition/log/classifier_fish/convnext_base_head_<TS>/best_model.pth \
  --batch_size 128 \
  --seed 36


## ── ProtoTree retraining with LangSAM (batch 128) ──
## 4 lang_sam input_mode variants on GPUs {3,4,5,7}.

## Default lang_sam (raw RGB input)
CUDA_VISIBLE_DEVICES=7 python main_tree_fish_sam.py \
  --epochs 20 --process train --dataset Delta_Smelt \
  --data_txt full \
  --data_root data/txt_path_full \
  --lang_sam_json_path data/txt_path_full/data_full.json \
  --lr 0.0001 --lr_block 0.001 --lr_net 1e-5 \
  --num_features 256 --depth 3 --net resnet50 \
  --freeze_epochs 100 --num_workers 4 --batch_size 128 --seed 36

## Blend mode (alpha=0.5)
CUDA_VISIBLE_DEVICES=4 python main_tree_fish_sam.py \
  --epochs 50 --process train --dataset Delta_Smelt \
  --data_txt full \
  --data_root data/txt_path_full \
  --input_mode blend --blend_alpha 0.5 \
  --lang_sam_json_path data/txt_path_full/data_full.json \
  --seed 36 \
  --lr 0.0001 --lr_block 0.001 --lr_net 1e-5 \
  --num_features 256 --depth 3 --net resnet50 \
  --freeze_epochs 100 --num_workers 4 --batch_size 128

## Concat mode (4-channel input)
CUDA_VISIBLE_DEVICES=5 python main_tree_fish_kfold.py \
  --epochs 50 --process train --dataset Delta_Smelt \
  --data_txt full \
  --data_root data/txt_path_full \
  --input_mode concat \
  --lang_sam_json_path data/txt_path_full/data_full.json \
  --seed 36 \
  --lr 0.0001 --lr_block 0.001 --lr_net 1e-5 \
  --num_features 256 --depth 3 --net resnet50 \
  --freeze_epochs 100 --num_workers 4 --batch_size 128

## Attention mode (mask-modulated features)
CUDA_VISIBLE_DEVICES=7 python main_tree_fish_kfold.py \
  --epochs 50 --process train --dataset Delta_Smelt \
  --data_txt full \
  --data_root data/txt_path_full \
  --input_mode attention \
  --lang_sam_json_path data/txt_path_full/data_full.json \
  --seed 36 \
  --lr 0.0001 --lr_block 0.001 --lr_net 1e-5 \
  --num_features 256 --depth 3 --net resnet50 \
  --freeze_epochs 100 --num_workers 4 --batch_size 128


## ── Generate test metrics for classifier_fish runs (2-step pipeline) ──
## Step 0 (one-time): exclude the aborted vgg16 run so it is not processed.
# mv log/classifier_fish/vgg16_head_20260506_23_21_40 log/classifier_fish_aborted_vgg16_23_21_40

## Step 1 — forward inference per run → confusion_matrix_forward_test.npy (2x2 int64).
##          Walks log/classifier_fish/, loads best_model.pth + args.json for each run.
CUDA_VISIBLE_DEVICES=7 conda run -n fish_counting python metrics/save_forward_cm.py

## Step 2 — derive acc + per-class P/R/F1 + macro + weighted from each run's CM,
##          write test_metrics.txt per run (under [forward_test] block).
##          Also picks up CMs already present under log/prototree/.
conda run -n fish_counting python metrics/save_test_metrics.py

## Single-run variant — process only one folder (e.g. a freshly trained run).
## Step 2 (save_test_metrics.py) still walks everything; it's cheap (no inference).
CUDA_VISIBLE_DEVICES=7 conda run -n fish_counting python metrics/save_forward_cm.py --run vgg16_head_20260507_12_08_49
conda run -n fish_counting python metrics/save_test_metrics.py


## ── efficientnet_b0 head retrain — match Run X budget (bs=16, epochs=50) ──
## Goal: fix efficientnet_b0_head_20260506_23_53_00 underfit (test acc 0.4875).
## The 20-epoch / bs=128 setting gives only ~240 gradient steps for the
## Linear(1280->2) head; matches Run X's 50-epoch / bs=16 recipe (~4700 steps).
## All other hyperparams identical: lr=1e-4, weight_decay=1e-4, optimizer=adamw, seed=36.
## Note: same underfit pattern likely applies to the other 6 backbones in the
## 20-epoch group; user opted to handle efficientnet_b0 first.
CUDA_VISIBLE_DEVICES=6 python main_classifier_fish.py --process train \
  --backbone efficientnet_b0 \
  --data_txt full --data_root data/txt_path_full \
  --epochs 50 --batch_size 16 --lr 1e-4 --seed 36 \
  --train_head_only


## Single-run variant — process only one folder (e.g. a freshly trained run).
## Step 2 (save_test_metrics.py) still walks everything; it's cheap (no inference).
CUDA_VISIBLE_DEVICES=7 conda run -n fish_counting python metrics/save_forward_cm.py --run efficientnet_b0_head_20260507_16_31_01
conda run -n fish_counting python metrics/save_test_metrics.py

## ── ProtoTree retrain — fully frozen ResNet50, train only prototree head ──
## Goal: fix Run B (prototree20260507_00_12_13) underfit by giving prototree head Run A's
## gradient budget (epochs=50, bs=16). Drops --schedule_last_conv_then_prototree
## and --train_resnet_backbone so the run goes through paramlist_prototree_only()
## (args.py:314-332): tree._net.requires_grad=False, optimizer holds only
## tree._add_on (1x1 conv) + tree.prototype_layer.
CUDA_VISIBLE_DEVICES=7 python main_tree_fish_kfold_revised.py \
  --epochs 50 --process train --dataset Delta_Smelt \
  --data_txt full --data_root data/txt_path_full \
  --lr 0.0001 --lr_block 0.001 --lr_net 1e-5 \
  --num_features 256 --depth 3 --net resnet50 \
  --num_workers 4 --batch_size 16 --seed 36


## ── 7 backbones — head retrain at corrected budget (bs=16, epochs=50) ──
## Same recipe as the standalone efficientnet_b0 retrain block above. Same root
## cause (gradient budget shortfall in the 20-epoch / bs=128 group). Sequential —
## pick a free GPU and run one at a time, or change CUDA_VISIBLE_DEVICES per
## command for parallelism.

# vgg16
CUDA_VISIBLE_DEVICES=6 python main_classifier_fish.py --process train \
  --backbone vgg16 \
  --data_txt full --data_root data/txt_path_full \
  --epochs 50 --batch_size 16 --lr 1e-4 --seed 36 \
  --train_head_only

# resnet50
CUDA_VISIBLE_DEVICES=6 python main_classifier_fish.py --process train \
  --backbone resnet50 \
  --data_txt full --data_root data/txt_path_full \
  --epochs 50 --batch_size 16 --lr 1e-4 --seed 36 \
  --train_head_only

# densenet121
CUDA_VISIBLE_DEVICES=6 python main_classifier_fish.py --process train \
  --backbone densenet121 \
  --data_txt full --data_root data/txt_path_full \
  --epochs 50 --batch_size 16 --lr 1e-4 --seed 36 \
  --train_head_only

# alexnet
CUDA_VISIBLE_DEVICES=6 python main_classifier_fish.py --process train \
  --backbone alexnet \
  --data_txt full --data_root data/txt_path_full \
  --epochs 50 --batch_size 16 --lr 1e-4 --seed 36 \
  --train_head_only

# googlenet
CUDA_VISIBLE_DEVICES=6 python main_classifier_fish.py --process train \
  --backbone googlenet \
  --data_txt full --data_root data/txt_path_full \
  --epochs 50 --batch_size 16 --lr 1e-4 --seed 36 \
  --train_head_only

# convnext_base
CUDA_VISIBLE_DEVICES=6 python main_classifier_fish.py --process train \
  --backbone convnext_base \
  --data_txt full --data_root data/txt_path_full \
  --epochs 50 --batch_size 16 --lr 1e-4 --seed 36 \
  --train_head_only

# efficientnet_b0
CUDA_VISIBLE_DEVICES=6 python main_classifier_fish.py --process train \
  --backbone efficientnet_b0 \
  --data_txt full --data_root data/txt_path_full \
  --epochs 50 --batch_size 16 --lr 1e-4 --seed 36 \
  --train_head_only


## ── Generate test metrics for the 6 missing 20260507_17_* runs ──
## These runs exist but have no confusion_matrix yet. Run save_forward_cm.py
## per run (GPU needed), then one save_test_metrics.py pass (CPU-only).
## save_test_metrics.py now also writes a [trainable_params] block per run.

CUDA_VISIBLE_DEVICES=7 conda run -n fish_counting python metrics/save_forward_cm.py --run vgg16_head_20260507_17_16_32
CUDA_VISIBLE_DEVICES=7 conda run -n fish_counting python metrics/save_forward_cm.py --run resnet50_head_20260507_17_18_54
CUDA_VISIBLE_DEVICES=7 conda run -n fish_counting python metrics/save_forward_cm.py --run densenet121_head_20260507_17_21_18
CUDA_VISIBLE_DEVICES=7 conda run -n fish_counting python metrics/save_forward_cm.py --run alexnet_head_20260507_17_23_46
CUDA_VISIBLE_DEVICES=7 conda run -n fish_counting python metrics/save_forward_cm.py --run convnext_base_head_20260507_17_26_14
CUDA_VISIBLE_DEVICES=7 conda run -n fish_counting python metrics/save_forward_cm.py --run efficientnet_b0_head_20260507_17_28_57

## Rewrite ALL test_metrics.txt files (adds [trainable_params] block to existing runs too)
conda run -n fish_counting python metrics/save_test_metrics.py