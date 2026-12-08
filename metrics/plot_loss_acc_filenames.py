import pandas as pd
import re
import matplotlib.pyplot as plt
import os

def generate_curves_from_logs(file_names, output_dir="./results/curves"):
    # Regular expressions to extract data
    epoch_pattern = re.compile(r'Epoch \[(\d+)/(\d+)\]')
    train_loss_pattern = re.compile(r'Train_loss: ([\d.]+)')
    valid_loss_pattern = re.compile(r'Valid_loss: ([\d.]+)')
    train_acc_pattern = re.compile(r'Train Acc:  ([\d.]+)%')
    valid_acc_pattern = re.compile(r'Valid Acc: ([\d.]+)%')

    for log_file in file_names:
        with open(log_file, 'r') as file:
            log_data = file.read()

        # Split log data into lines
        log_lines = log_data.strip().split('\n')

        # Initialize lists to store data
        timestamps, epochs, train_losses, valid_losses = [], [], [], []
        train_accuracies, valid_accuracies = [], []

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
            'Epoch': epochs,
            'Train_loss': train_losses,
            'Valid_loss': valid_losses,
            'Train_Acc': train_accuracies,
            'Valid_Acc': valid_accuracies
        })

        # Plot Loss
        plt.figure(figsize=(10, 6))
        plt.plot(df['Epoch'], df['Train_loss'], label='Train Loss')
        plt.plot(df['Epoch'], df['Valid_loss'], label='Valid Loss')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.legend()
        plt.title('Training and Validation Loss Over Epochs')
        plt.grid(False)

        # Save Loss plot
        loss_save_path = os.path.join(output_dir, log_file.split('/')[-1].replace('_train.log', '/loss.jpg'))
        os.makedirs(os.path.dirname(loss_save_path), exist_ok=True)
        plt.xticks(df['Epoch'].iloc[::max(1, len(df) // 5)].tolist())
        plt.savefig(loss_save_path)
        plt.close()

        # Plot Accuracy
        plt.figure(figsize=(10, 6))
        plt.plot(df['Epoch'], df['Train_Acc'], label='Train Acc')
        plt.plot(df['Epoch'], df['Valid_Acc'], label='Valid Acc')
        plt.xlabel('Epoch')
        plt.ylabel('Accuracy')
        plt.legend()
        plt.title('Training and Validation Accuracy Over Epochs')
        plt.grid(False)

        # Save Accuracy plot
        acc_save_path = os.path.join(output_dir, log_file.split('/')[-1].replace('_train.log', '/Acc.jpg'))
        os.makedirs(os.path.dirname(acc_save_path), exist_ok=True)
        plt.xticks(df['Epoch'].iloc[::max(1, len(df) // 5)].tolist())
        plt.savefig(acc_save_path)
        plt.close()

# Example usage
# file_names = [
#     'log/train/20241002_09_04_24_train.log',
#     'log/train/20241002_09_15_45_train.log',
#     'log/train/20241003_15_22_46_train.log',
#     'log/train/20241003_12_14_44_train.log',
#     'log/train/20241003_15_25_13_train.log',
#     'log/train/20241003_15_34_00_train.log',
#     'log/train/20241008_17_16_54_train.log',
#     # 'log/train/20241008_17_27_46_train.log',
#     'log/train/20241008_18_08_34_train.log',
#     'log/train/20241008_18_29_55_train.log'

# ]

file_names = ['log/train/20250209_17_54_23_train.log']

generate_curves_from_logs(file_names)
