# python main_supcon_fish.py --batch_size 16 \
#   --learning_rate 0.5 \
#   --temp 0.1 \
#   --cosine \
#   --model resnet34 \
#   --gpus 6 \
#   --dataset fish \
#   # --save_freq 1

# python main_supcon_fish.py --batch_size 64 \
#   --learning_rate 0.5 \
#   --temp 0.1 \
#   --cosine \
#   --model resnet50 \
#   --gpus 5 \
#   --dataset fish_full_2023_09_02 \
#   # --syncBN
#   # --save_freq 1

# python main_supcon_fish.py --batch_size 64 \
#   --learning_rate 0.5 \
#   --temp 0.1 \
#   --model resnet50 \
#   --gpus 4 \
#   --dataset fish_full_2023_09_02_1 \
#   # --syncBN
#   --epochs 100 \
#   --save_freq 20

python main_supcon_fish.py --batch_size 64 \
  --learning_rate 0.001 \
  --temp 0.1 \
  --model resnet34 \
  --gpus 1 \
  --cosine \
  --dataset fish_txt_path_phase3  \
  # --syncBN \
  --epochs 300 \
  --save_freq 30