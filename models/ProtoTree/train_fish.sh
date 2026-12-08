#----------------------------------Birds--------------------------------------#
#----------------------------------Fine-grained-------------------------------#
python main_tree.py --epochs 100 --log_dir ./runs/prototree_cub --dataset CUB-200-2011 --num_workers 4 --lr 0.001 --lr_block 0.001 --lr_net 1e-5 --num_features 256 --depth 9 --net resnet50_inat --freeze_epochs 30 --milestones 60,70,80,90,100 --num_workers 4 --batch_size 128

python main_ensemble.py --epochs 100 --log_dir ./runs/prototree_cub --dataset CUB-200-2011 --num_workers 4 --lr 0.001 --lr_block 0.001 --lr_net 1e-5 --num_features 256 --depth 9 --net resnet50_inat --freeze_epochs 30 --milestones 60,70,80,90,100 --num_workers 4



python main_explain_local.py m  --log_dir ./runs/prototree_cub --dataset CUB-200-2011 --sample_dir ./data/CUB_200_2011/images/004.Groove_billed_Ani/Groove_Billed_Ani_0002_1670.jpg --prototree runs/prototree_cub/checkpoints/best_test_model --num_workers 1


#----------------------------------Delta Smelt-------------------------------------#
#----------------------------------Gender recognition-------------------------------#
# python main_tree.py --epochs 100 --log_dir ./runs/prototree_delta_smelt_11_08 --dataset Delta_Smelt --lr 0.001 --lr_block 0.001 --lr_net 1e-5 --num_features 256 --depth 9 --net resnet50 --freeze_epochs 100 --milestones 60,70,80,90,100 --num_workers 0 --batch_size 128

python main_tree_fish.py --epochs 100 --log_dir ./runs/prototree_delta_smelt_11_08 --dataset Delta_Smelt --lr 0.001 --lr_block 0.001 --lr_net 1e-5 --num_features 256 --depth 3 --net resnet50 --freeze_epochs 100 --milestones 60,70,80,90,100 --num_workers 0 --batch_size 64

# lang_sam mask on img
python main_tree_fish.py --epochs 100 --log_dir ./runs/prototree_delta_smelt1_11_26 --dataset Delta_Smelt --lr 0.0001 --lr_block 0.001 --lr_net 1e-5 --num_features 256 --depth 3 --net resnet50 --freeze_epochs 100 --milestones 60,70,80,90,100 --num_workers 0 --batch_size 16

python main_tree_fish.py --epochs 100 --log_dir ./runs/prototree_delta_smelt3_11_26 --dataset Delta_Smelt --lr 0.0001 --lr_block 0.001 --lr_net 1e-5 --num_features 256 --depth 3 --net resnet50 --freeze_epochs 100 --milestones 60,70,80,90,100 --num_workers 0 --batch_size 16

python main_explain_local.py --log_dir ./runs/prototree_delta_smelt1_11_26 --dataset Delta_Smelt --sample_dir /dataset//Delta_Smelt/Fish_Delta_Smelt/2013_Female_Session_1/DS-0312-4_1-[2013-02-08]-[10-27]-FCCL.JPG --prototree runs/prototree_delta_smelt1_11_26/checkpoints/best_train_model --num_workers 1

python main_tree_fish.py --epochs 100 --log_dir ./runs/prototree_delta_smelt3_11_27 --dataset Delta_Smelt --lr 0.0001 --lr_block 0.001 --lr_net 1e-5 --num_features 256 --depth 5 --net resnet50 --freeze_epochs 100 --milestones 60,70,80,90,100 --num_workers 4 --batch_size 16

python main_tree_fish.py --epochs 1 --log_dir ./runs/prototree_delta_smelt3_12_2 --dataset Delta_Smelt --lr 0.0001 --lr_block 0.001 --lr_net 1e-5 --num_features 256 --depth 5 --net resnet50 --freeze_epochs 100  --num_workers 0 --batch_size 16


python main_tree_fish.py --epochs 100 --log_dir ./runs/prototree_delta_smelt3_12_2_1 --dataset Delta_Smelt --lr 0.0001 --lr_block 0.001 --lr_net 1e-5 --num_features 256 --depth 5 --net resnet50 --freeze_epochs 100  --num_workers 4 --batch_size 16

python main_tree_fish.py --epochs 100 --log_dir ./runs/prototree_delta_smelt3_12_2_2 --dataset Delta_Smelt --lr 0.0001 --lr_block 0.001 --lr_net 1e-5 --num_features 256 --depth 5 --net resnet50 --freeze_epochs 100  --num_workers 4 --batch_size 16

CUDA_VISIBLE_DEVICES=1 python main_tree_fish.py --epochs 100 --log_dir ./runs/prototree_delta_smelt3_12_2_4 --dataset Delta_Smelt --lr 0.0001 --lr_block 0.001 --lr_net 1e-5 --num_features 256 --depth 5 --net resnet50 --freeze_epochs 100  --num_workers 4 --batch_size 64


CUDA_VISIBLE_DEVICES=1 python main_tree_fish.py --epochs 100 --log_dir ./runs/prototree_delta_smelt3_12_2_5 --dataset Delta_Smelt --lr 0.0001 --lr_block 0.001 --lr_net 1e-5 --num_features 256 --depth 5 --net resnet50 --freeze_epochs 100  --num_workers 4 --batch_size 64

CUDA_VISIBLE_DEVICES=1 python main_tree_fish.py --epochs 100 --log_dir ./runs/prototree_delta_smelt3_12_2_5_1 --dataset Delta_Smelt --lr 0.0001 --lr_block 0.001 --lr_net 1e-5 --num_features 256 --depth 5 --net resnet50 --freeze_epochs 100  --num_workers 4 --batch_size 64

CUDA_VISIBLE_DEVICES=1 python main_tree_fish.py --epochs 100 --log_dir ./runs/prototree_delta_smelt3_12_2_6 --dataset Delta_Smelt --lr 0.0001 --lr_block 0.001 --lr_net 1e-5 --num_features 256 --depth 2 --net resnet50 --freeze_epochs 100  --num_workers 4 --batch_size 64

CUDA_VISIBLE_DEVICES=1 python main_tree_fish.py --epochs 100 --log_dir ./runs/prototree_delta_smelt3_12_2_7 --dataset Delta_Smelt --lr 0.0001 --lr_block 0.001 --lr_net 1e-5 --num_features 256 --depth 3 --net resnet50 --freeze_epochs 100  --num_workers 4 --batch_size 64


CUDA_VISIBLE_DEVICES=1 python main_tree_fish.py --epochs 100 --log_dir ./runs/prototree_delta_smelt3_12_2_8 --dataset Delta_Smelt --lr 0.0001 --lr_block 0.001 --lr_net 1e-5 --num_features 256 --depth 4 --net resnet50 --freeze_epochs 100  --num_workers 4 --batch_size 64

CUDA_VISIBLE_DEVICES=1 python main_tree_fish.py --epochs 100 --log_dir ./runs/prototree_delta_smelt3_12_2_9 --dataset Delta_Smelt --lr 0.0001 --lr_block 0.001 --lr_net 1e-5 --num_features 256 --depth 3 --net resnet50 --freeze_epochs 100  --num_workers 4 --batch_size 64

CUDA_VISIBLE_DEVICES=1 python main_tree_fish.py --epochs 100 --log_dir ./runs/prototree_delta_smelt3_12_2_10 --dataset Delta_Smelt --lr 0.0001 --lr_block 0.001 --lr_net 1e-5 --num_features 256 --depth 3 --net resnet50 --freeze_epochs 100  --num_workers 4 --batch_size 64