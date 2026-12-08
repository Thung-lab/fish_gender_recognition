sudo docker run --gpus all --shm-size=64gb -dit --name fish_gender1 -p 8002:8002 -v /mnt/sdb/zheng/UCDavis/Projects/Fish_Gender_Recognition:/workspace \
	-v /mnt/sdb/zheng/UCDavis/Datasets/Delta_Smelt:/dataset \
	--ipc=host --ulimit memlock=-1 --ulimit stack=67108864 \
	zheng_fish_gender:v1         #zheng_torch:label

