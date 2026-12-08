import os
import shutil
from sklearn.model_selection import train_test_split

# Step 1: Gather file paths and labels
def gather_files_and_labels(dataset_dir):
    file_paths = []
    labels = []
    for class_name in os.listdir(dataset_dir):
        class_dir = os.path.join(dataset_dir, class_name.split("_"))
        if os.path.isdir(class_dir):
            for file_name in os.listdir(class_dir):
                file_paths.append(os.path.join(class_dir, file_name))
                labels.append(class_name)  # Use folder names as labels
    return file_paths, labels

# Step 2: Split dataset
def split_dataset(file_paths, labels, train_ratio=0.8, val_ratio=0.1, test_ratio=0.1, random_state=42):
    train_paths, temp_paths, train_labels, temp_labels = train_test_split(
        file_paths, labels, test_size=(1 - train_ratio), stratify=labels, random_state=random_state
    )
    val_size = test_ratio / (val_ratio + test_ratio)  # Adjust val/test split proportion
    val_paths, test_paths, val_labels, test_labels = train_test_split(
        temp_paths, temp_labels, test_size=val_size, stratify=temp_labels, random_state=random_state
    )
    return train_paths, val_paths, test_paths, train_labels, val_labels, test_labels

# Step 3: Move files into new directories
def move_files(file_paths, labels, destination_dir):
    for path, label in zip(file_paths, labels):
        class_dir = os.path.join(destination_dir, label)
        os.makedirs(class_dir, exist_ok=True)
        shutil.copy(path, class_dir)

# Main execution
dataset_dir = "path/to/dataset"
output_dir = "path/to/output"

# Gather files and labels
file_paths, labels = gather_files_and_labels(dataset_dir)

# Split dataset
train_paths, val_paths, test_paths, train_labels, val_labels, test_labels = split_dataset(
    file_paths, labels, train_ratio=0.8, val_ratio=0.1, test_ratio=0.1, random_state=42
)

# Create output directories and move files
os.makedirs(output_dir, exist_ok=True)
move_files(train_paths, train_labels, os.path.join(output_dir, "train"))
move_files(val_paths, val_labels, os.path.join(output_dir, "val"))
move_files(test_paths, test_labels, os.path.join(output_dir, "test"))

print("Dataset successfully split and saved!")
