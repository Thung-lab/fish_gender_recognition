#
import pandas as pd
import re
import matplotlib.pyplot as plt
import os
import pdb

# input log data path
log_file_path = 'log/train/20241002_09_04_24_train.log' #'log/train/20240227_09_23_09_train.log'  #'log/train/20240823_21_49_15_train.log'

with open(log_file_path, 'r') as file:
    log_data = file.read()

# Split log data into lines
log_lines = log_data.strip().split('\n')

# Initialize lists to store data
timestamps = []
epochs = []
train_losses = []
valid_losses = []
train_accuracies = []
valid_accuracies = []

# Regular expressions to extract data
epoch_pattern = re.compile(r'Epoch \[(\d+)/(\d+)\]')
train_loss_pattern = re.compile(r'Train_loss: ([\d.]+)')
valid_loss_pattern = re.compile(r'Valid_loss: ([\d.]+)')
train_acc_pattern = re.compile(r'Train Acc:  ([\d.]+)%')
valid_acc_pattern = re.compile(r'Valid Acc: ([\d.]+)%')

# Process each line
for line in log_lines:
    # Extract timestamp
    timestamp = line.split(' - ')[0].strip()
    timestamps.append(timestamp)
    
    # Extract epoch
    epoch_match = epoch_pattern.search(line)

    epoch = int(epoch_match.group(1)) if epoch_match else None
    epochs.append(epoch)
    
    # Extract train loss
    train_loss_match = train_loss_pattern.search(line)
    train_loss = float(train_loss_match.group(1)) if train_loss_match else None
    train_losses.append(train_loss)
    
    # Extract valid loss
    valid_loss_match = valid_loss_pattern.search(line)
    valid_loss = float(valid_loss_match.group(1)) if valid_loss_match else None
    valid_losses.append(valid_loss)
    
    # Extract train accuracy
    train_acc_match = train_acc_pattern.search(line)
    train_acc = float(train_acc_match.group(1)) if train_acc_match else None
    train_accuracies.append(train_acc)
    
    # Extract valid accuracy
    valid_acc_match = valid_acc_pattern.search(line)
    valid_acc = float(valid_acc_match.group(1)) if valid_acc_match else None
    valid_accuracies.append(valid_acc)

# Create DataFrame
df = pd.DataFrame({
    'Timestamp': timestamps,
    'Info': 'INFO',
    'Epoch': epochs,
    'Train_loss': train_losses,
    'Valid_loss': valid_losses,
    'Train_Acc': train_accuracies,
    'Valid_Acc': valid_accuracies
})

# Display the DataFrame
print(df)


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

x_ticks = df['Epoch'].iloc[::len(df) // (num_ticks - 1)].tolist()
x_ticks = [int(epoch) for epoch in x_ticks]
x_ticks.append(len(df)-1)
print(x_ticks)
# plt.gca().xaxis.set_major_locator(plt.MaxNLocator(integer=True))
plt.xticks(x_ticks)

plt.savefig(save_path)


# 绘制accuracy图像
plt.figure(figsize=(10, 6))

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
x_ticks = df['Epoch'].iloc[::len(df) // (num_ticks - 1)].tolist()
x_ticks = [int(epoch) for epoch in x_ticks]
x_ticks.append(len(df)-1)
print(x_ticks)
# plt.gca().xaxis.set_major_locator(plt.MaxNLocator(integer=True))
plt.xticks(x_ticks)

plt.savefig(save_path)