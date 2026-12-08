import pandas as pd
import re
import matplotlib.pyplot as plt
import os

def process_log_file(log_file_path):
    with open(log_file_path, 'r') as file:
        log_data = file.read()

    log_lines = log_data.strip().split('\n')

    # Initialize lists to store data
    timestamps, epochs, train_losses, valid_losses = [], [], [], []
    train_accuracies, valid_accuracies = [], []

    # Regular expressions to extract data
    patterns = {
        'epoch': re.compile(r'Epoch \[(\d+)/(\d+)\]'),
        'train_loss': re.compile(r'Train_loss: ([\d.]+)'),
        'valid_loss': re.compile(r'Valid_loss: ([\d.]+)'),
        'train_acc': re.compile(r'Train Acc:  ([\d.]+)%'),
        'valid_acc': re.compile(r'Valid Acc: ([\d.]+)%')
    }

    for line in log_lines:
        timestamp = line.split(' - ')[0].strip()
        timestamps.append(timestamp)
        
        for key, pattern in patterns.items():
            match = pattern.search(line)
            value = float(match.group(1)) if match else None
            
            if key == 'epoch':
                epoch = int(match.group(1)) if match else None
                epochs.append(epoch)
            elif key == 'train_loss':
                train_losses.append(value)
            elif key == 'valid_loss':
                valid_losses.append(value)
            elif key == 'train_acc':
                train_accuracies.append(value)
            elif key == 'valid_acc':
                valid_accuracies.append(value)

    return {
        'log_file': log_file_path,
        'Epoch': epochs,
        'Train Loss': train_losses,
        'Valid Loss': valid_losses,
        'Train Acc': train_accuracies,
        'Valid Acc': valid_accuracies
    }

def plot_data(datasets, save_dir):
    # Define distinct colors and line styles
    distinct_colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b', '#e377c2', '#7f7f7f', '#bcbd22', '#17becf']
    line_styles = ['-', '--']  # Different line styles for train and validation

    # Plot Train Loss
    plt.figure(figsize=(12, 6))
    for i, data in enumerate(datasets):
        color = distinct_colors[i % len(distinct_colors)]  # Use a distinct color
        plt.plot(data['Epoch'], data['Train Loss'], 
                 label=f"Train Loss ({os.path.basename(data['log_file'])})", 
                 linestyle=line_styles[0], color=color)  # Use the first line style for Train Loss
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Training Loss Over Epochs')
    plt.legend(loc='best')
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'train_loss_curves.jpg'))
    plt.close()

    # Plot Validation Loss
    plt.figure(figsize=(12, 6))
    for i, data in enumerate(datasets):
        color = distinct_colors[i % len(distinct_colors)]  # Use a distinct color
        plt.plot(data['Epoch'], data['Valid Loss'], 
                 label=f"Valid Loss ({os.path.basename(data['log_file'])})", 
                 linestyle=line_styles[1], color=color, alpha=0.7)  # Use the second line style for Valid Loss
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Validation Loss Over Epochs')
    plt.legend(loc='best')
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'valid_loss_curves.jpg'))
    plt.close()

    # Plot Train Accuracy
    plt.figure(figsize=(12, 6))
    for i, data in enumerate(datasets):
        color = distinct_colors[i % len(distinct_colors)]  # Use a distinct color
        plt.plot(data['Epoch'], data['Train Acc'], 
                 label=f"Train Acc ({os.path.basename(data['log_file'])})", 
                 linestyle=line_styles[0], color=color)  # Use the first line style for Train Acc
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.title('Training Accuracy Over Epochs')
    plt.legend(loc='best')
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'train_acc_curves.jpg'))
    plt.close()

    # Plot Validation Accuracy
    plt.figure(figsize=(12, 6))
    for i, data in enumerate(datasets):
        color = distinct_colors[i % len(distinct_colors)]  # Use a distinct color
        plt.plot(data['Epoch'], data['Valid Acc'], 
                 label=f"Valid Acc ({os.path.basename(data['log_file'])})", 
                 linestyle=line_styles[1], color=color, alpha=0.7)  # Use the second line style for Valid Acc
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.title('Validation Accuracy Over Epochs')
    plt.legend(loc='best')
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'valid_acc_curves.jpg'))
    plt.close()

def main(log_directory, save_dir):
    os.makedirs(save_dir, exist_ok=True)
    
    # Get all log files in the directory
    log_file_paths = [os.path.join(log_directory, f) for f in os.listdir(log_directory) if f.endswith('.log')]
    
    datasets = []
    for log_file_path in log_file_paths:
        data = process_log_file(log_file_path)
        datasets.append(data)

    plot_data(datasets, save_dir)
    

if __name__ == "__main__":
    log_directory = 'log/train/'
    save_dir = './results/contrast_curve'
    main(log_directory, save_dir)
