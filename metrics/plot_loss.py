import pandas as pd
import matplotlib.pyplot as plt
import os
from matplotlib.ticker import MaxNLocator
import re
import pdb

# 读取日志文件，将其转换为 DataFrame
# log_file_path = '/workspace/Fish_Gender_Recognition/log/train/20240227_07_18_17_train.log'  # 替换为你的日志文件路径
log_file_path = 'log/train/20241015_18_44_23_train.log'
df = pd.read_csv(log_file_path, header=None, names=['Timestamp', 'Info', 'Epoch', 'Train_loss', 'Valid_loss', 'Train Acc', 'Valid Acc'], sep=' - ')

# 提取训练损失和验证损失
df['Train_loss'] = df['Train_loss'].str.extract('Train_loss: ([\d.]+)', expand=False).astype(float)
df['Valid_loss'] = df['Valid_loss'].str.extract('Valid_loss: ([\d.]+)', expand=False).astype(float)

# df['Train_Acc'] = df['Train Acc'].str.extract('Train Acc: ([\d.]+)', expand=False).astype(float)
# df['Valid_Acc'] = df['Valid Acc'].str.extract('Valid Acc: ([\d.]+)', expand=False).astype(float)


# 绘制损失图像
plt.figure(figsize=(10, 6))
plt.plot(df['Epoch'], df['Train_loss'], label='Train Loss')
plt.plot(df['Epoch'], df['Valid_loss'], label='Valid Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()
plt.title('Training and Validation Loss Over Epochs')
plt.grid(False)
# plt.show()
save_path = "./results/curves"+'/'+ log_file_path.split('/')[-1].replace('_train.log','') + '/loss.jpg'
if not os.path.exists(os.path.dirname(save_path)):
    os.makedirs(os.path.dirname(save_path))
    
# # 减少横轴上的刻度显示
# ax = plt.gca()
# ax.xaxis.set_major_locator(MaxNLocator(integer=True, prune='both'))

# 自定义横轴刻度数量
num_ticks = 5  # 设置要显示的刻度数量
x_ticks = [int(re.search(r'\[(\d+)', epoch).group(1)) for epoch in df['Epoch'].iloc[::len(df)//(num_ticks-1)]]
x_ticks.append(len(df)-1)
print(x_ticks)
# plt.gca().xaxis.set_major_locator(plt.MaxNLocator(integer=True))
plt.xticks(x_ticks)

plt.savefig(save_path)


# 绘制accuracy图像
plt.figure(figsize=(10, 6))
pdb.set_trace()
print(df['Train_Acc'])
plt.plot(df['Epoch'], df['Train_Acc'], label='Train Acc')
plt.plot(df['Epoch'], df['Valid_Acc'], label='Valid Acc')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()
plt.title('Training and Validation Loss Over Epochs')
plt.grid(False)
# plt.show()
save_path = "./results/curves"+'/'+ log_file_path.split('/')[-1].replace('_train.log','') + '/Acc.jpg'
if not os.path.exists(os.path.dirname(save_path)):
    os.makedirs(os.path.dirname(save_path))
    

# 自定义横轴刻度数量
num_ticks = 5  # 设置要显示的刻度数量
x_ticks = [int(re.search(r'\[(\d+)', epoch).group(1)) for epoch in df['Epoch'].iloc[::len(df)//(num_ticks-1)]]
x_ticks.append(len(df)-1)
print(x_ticks)
# plt.gca().xaxis.set_major_locator(plt.MaxNLocator(integer=True))
plt.xticks(x_ticks)

plt.savefig(save_path)