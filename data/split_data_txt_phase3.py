import copy
import os
import random
import shutil
import pdb
from pathlib import Path
TRAIN_RATIO = 0.8
import glob





def read_fiel_write_txt_path(data_path,txt_folder):
    
    if not os.path.exists(txt_folder):  # 如果临时目录不存在则创建
        os.makedirs(txt_folder)

    count = 0

    save_path = Path(txt_folder+'/'+'data_total.txt')
    with open(save_path,'w') as file:
        for path_dir in glob.glob(os.path.join(data_path,'20*')):
            print(path_dir)
            for img_path in glob.glob(os.path.join(path_dir, '*JPG')):
                file.write(img_path +'\n')
                count +=1
        print(f'save_path:{path_dir}')
        print(f'count:{count}')
    return save_path


class SplitFiles():
    """按行分割文件"""

    def __init__(self, data_path,save_path, split_ratio, random_seeds):
        """初始化要分割的源文件名和分割后的文件行数"""
        self.data_path = data_path
        self.save_path = save_path
        self.split_ratios = split_ratio
        self.random_seeds = random_seeds

    def split_files(self):
        if self.data_path and os.path.exists(self.data_path):
            try:
                with open(self.data_path) as f: 
                    data_total = f.readlines()
                    num_total = len(data_total)
                    random.shuffle(data_total)
                    # pdb.set_trace()
                    train_data = {"train_data": data_total[:int(num_total*self.split_ratios[0])]}
                    val_data = {"val_data": data_total[int(num_total*self.split_ratios[0])+1:int(num_total*(self.split_ratios[0]+self.split_ratios[1]))]}
                    test_data = {"test_data": data_total[int(num_total*(self.split_ratios[0]+self.split_ratios[1]))+1:]}
                    
                    self.save_txt(train_data)
                    self.save_txt(val_data)
                    self.save_txt(test_data)
            except IOError as err:
                print(err)
        else:
            print("%s is not a validate file" % self.data_path)

    def save_txt(self,data):
        count = 0

        for key,value in data.items():
            if key.split("_")[0] in ['train','val','test']:

                with open(Path(self.save_path+'/' + key  +'.txt'),'w') as file:
                    for ele in value:
                        file.write(ele)
                        count = count +1
        print(f"{key}_len:{count}")
        


    


if __name__ == "__main__":
    data_path = "./data/txt_path_phase3/data_phase3.txt"
    txt_dir = "./data/txt_path_phase3"
    # data_dir = '/dataset/Fish_Delta_Smelt'
    split_ratios = [0.7, 0.1, 0.2]
    random_seeds = 1234

    split_dataset = SplitFiles(data_path, txt_dir, split_ratios,random_seeds)
    split_dataset.split_files()


# cat train_data.txt val_data.txt > train_val_data.txt
# cat txt_path_phase1/train_val_data.txt txt_path_phase2/train_val_data.txt txt_path_phase3/train_val_data.txt > txt_path_full/train_val_data.txt
# cat txt_path_phase1/test_data.txt txt_path_phase2/test_data.txt txt_path_phase3/test_data.txt > txt_path_full/test_data.txt