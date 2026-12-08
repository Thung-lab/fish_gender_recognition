import os
import pdb

# 从log文件中读取log_string
log_path= "./log/train/20240227_07_18_17_train.log"
with open(log_path, 'r') as file:
    log_string = file.read()
    # pdb.set_trace()
    
train_acc_max = 0.0
valid_acc_max = 0.0
train_acc_line = ""
valid_acc_line = ""

# Split the log string into individual lines
log_lines = log_string.strip().split('\n')

# Iterate through each line to find the max Train Acc and Valid Acc
for line in log_lines:
    train_acc = float(line.split('-Train Acc:')[1].split('%')[0])
    valid_acc = float(line.split('-Valid Acc:')[1].split('%')[0])
    
    if train_acc > train_acc_max:
        train_acc_max = train_acc
        train_acc_line = line
    
    if valid_acc > valid_acc_max:
        valid_acc_max = valid_acc
        valid_acc_line = line

# 保存结果到txt文件
save_dir = "results_metric_evaluation" + '/' + os.path.basename(log_path)
if not os.path.exists(save_dir):
    os.makedirs(save_dir)
    
    
with open(os.path.join(save_dir, "train_result.txt"), 'w') as file:
    file.write("Line with highest Train Acc: " + train_acc_line.strip() + "\n")
    file.write("Line with highest Valid Acc: " + valid_acc_line.strip() + "\n")

print(f"Results saved to {save_dir}")