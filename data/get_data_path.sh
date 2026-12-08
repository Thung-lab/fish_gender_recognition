cd /dataset/Fish_Delta_Smelt

find "$(pwd)" -type d \( -name '*Session_2*' \) -exec find {} -type f \; > /workspace/data/txt_path_phase2/data_phase2.txt

find "$(pwd)" -type d \( -name '*Session_1*' \) -exec find {} -type f \; > /workspace/data/txt_path_phase1/data_phase1.txt