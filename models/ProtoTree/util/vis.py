import numpy as np
import matplotlib.pyplot as plt
import datetime
import os

def normalize_image_bak(image):
    image_min = image.min()
    image_max = image.max()
    image.clamp_(min = image_min, max = image_max)
    image.add_(-image_min).div_(image_max - image_min + 1e-5)
    return image  

def plot_images_(images, labels, classes, num_images=None,normalize = False):

    n_images = len(images)

    rows = int(np.sqrt(n_images))
    cols = int(np.sqrt(n_images))

    fig = plt.figure(figsize = (15, 15))

    for i in range(rows*cols):

        ax = fig.add_subplot(rows, cols, i+1)
        
        image = images[i]

        if normalize:
            image = normalize_image(image)

        ax.imshow(image.permute(1, 2, 0).cpu().numpy())
        label = classes[labels[i]]
        ax.set_title(label)
        ax.axis('off')


    current_datetime = datetime.datetime.now()
    formatted_datetime = current_datetime.strftime("%Y%m%d_%H%M%S")
    
    import pdb
    # pdb.set_trace()
    path_display = f"./results/input_display/{formatted_datetime}_data_visualization.png"
    if not os.path.exists(os.path.dirname(path_display)):
        os.makedirs(os.path.dirname(path_display))

    fig.savefig(path_display)
    plt.close(fig) 



def plot_images(images, labels, classes, datatime, num_images=None, normalize=True):
    """
    Plot a grid of images with labels.

    Parameters:
    - images (list of tensors): List of image tensors to display.
    - labels (list of ints): Corresponding labels for the images.
    - classes (list of str): Class names for labels.
    - num_images (int, optional): Number of images to display. Defaults to None.
    - normalize (bool): Whether to apply normalization to images before plotting.
    """
    if num_images is None:
        num_images = len(images)
    
    n_images = min(num_images, len(images))

    # Calculate the number of rows and columns
    rows = int(np.ceil(np.sqrt(n_images)))
    cols = int(np.ceil(n_images / rows))

    # Create the figure
    fig, axes = plt.subplots(rows, cols, figsize=(15, 15))
    axes = axes.flatten()  # Flatten the 2D array of axes to make indexing easier

    # Define normalization parameters
    means = np.array([0.485, 0.456, 0.406])
    stds = np.array([0.229, 0.224, 0.225])

    for i in range(n_images):
        ax = axes[i]
        image = images[i]

        # Convert tensor from (C, H, W) to (H, W, C) for visualization
        image = image.permute(1, 2, 0).cpu().numpy()
        
        if normalize:
            # Unnormalize the image
            image = image * stds + means
            image = np.clip(image, 0, 1)  # Ensure values are within [0, 1]
        
        # Handle padding (assumed black padding is already applied in preprocessing)
        # If padding was not applied correctly, make sure it appears in black
        if image.max() == 1.0 and image.min() == 0.0:
            # Ensure black padding is shown correctly
            image = np.clip(image, 0, 1)  # Ensure the image is within the [0, 1] range
        
        ax.imshow(image)
        label = classes[labels[i]]
        ax.set_title(label)
        ax.axis('off')

    # Hide any unused subplots
    for j in range(n_images, len(axes)):
        axes[j].axis('off')

    # Adjust layout to minimize blank space
    # fig.tight_layout(pad=1.0, w_pad=0.5, h_pad=0.5) #   fig.tight_layout()  # Adjust layout to minimize blank space
    fig.tight_layout(pad=1.00, w_pad=0, h_pad=0)
    # Further adjustment of subplot parameters
    # fig.subplots_adjust(left=0.05, right=0.95, top=0.95, bottom=0.05, wspace=0.3, hspace=0.3)

    # Save the figure
    current_datetime = datetime.datetime.now()
    if not datatime:
        datatime = current_datetime.strftime("%Y%m%d_%H%M%S")
    path_display = f"./results/input_display/{datatime}_data_visualization.png"
    os.makedirs(os.path.dirname(path_display), exist_ok=True)


    fig.savefig(path_display)
    plt.close(fig)


def plot_images(images, labels, classes, datatime=None, num_images=None, normalize=True):
    """
    Plot a grid of images with labels.

    Parameters:
    - images (list of tensors): List of image tensors to display.
    - labels (list of ints): Corresponding labels for the images.
    - classes (list of str): Class names for labels.
    - datatime (str, optional): Custom timestamp for saving the image file.
    - num_images (int, optional): Number of images to display. Defaults to None.
    - normalize (bool): Whether to apply normalization to images before plotting.
    """
    if num_images is None:
        num_images = len(images)
    
    n_images = min(num_images, len(images))

    # Calculate the number of rows and columns dynamically
    rows = int(np.ceil(np.sqrt(n_images)))
    cols = int(np.ceil(n_images / rows))

    # Create the figure
    fig, axes = plt.subplots(rows, cols, figsize=(15, 15))
    axes = axes.flatten()  # Flatten axes for easier indexing

    # Define normalization parameters (ImageNet)
    means = np.array([0.485, 0.456, 0.406])
    stds = np.array([0.229, 0.224, 0.225])

    for i in range(n_images):
        ax = axes[i]
        image = images[i]

        # Convert tensor from (C, H, W) to (H, W, C) for visualization
        if isinstance(image, torch.Tensor):
            image = image.permute(1, 2, 0).cpu().numpy()
        
        if normalize:
            # Unnormalize the image
            image = image * stds + means
        if np.issubdtype(image.dtype, np.floating):
            image = np.clip(image, 0, 1)  # Ensure values are within [0, 1] for imshow
        
        ax.imshow(image)
        label = classes[labels[i]]
        ax.set_title(label, fontsize=50, fontname='serif')
        ax.axis('off')

    # Hide any unused subplots
    for j in range(n_images, len(axes)):
        axes[j].axis('off')

    # Adjust layout to minimize blank space
    fig.tight_layout(pad=1.0, w_pad=0, h_pad=0)

    # Generate timestamp if not provided
    if datatime is None:
        datatime = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    
    # Define save path
    save_dir = "./results/input_display"
    os.makedirs(save_dir, exist_ok=True)
    path_display = os.path.join(save_dir, f"{datatime}_data_visualization.png")

    # Save and close the figure
    fig.savefig(path_display)
    plt.close(fig)

    print(f"Visualization saved at: {path_display}")


def plot_images_augmentation(original_images, augmented_images, labels, classes, datatime=None, num_images=None, normalize=True):
    """
    Plot original and augmented images side by side in a grid with labels.

    Parameters:
    - original_images (list of tensors): List of original image tensors.
    - augmented_images (list of tensors): List of augmented image tensors.
    - labels (list of ints): Corresponding labels for the images.
    - classes (list of str): Class names for labels.
    - datatime (str, optional): Custom timestamp for saving the image file.
    - num_images (int, optional): Number of images to display. Defaults to None.
    - normalize (bool): Whether to unnormalize images before plotting.
    """
    if num_images is None:
        num_images = len(original_images)

    n_images = min(num_images, len(original_images))
    rows = n_images
    cols = 2  # original + augmented

    fig, axes = plt.subplots(rows, cols, figsize=(8*cols, 8*rows))

    # Flatten axes if 2D
    if rows == 1:
        axes = np.expand_dims(axes, axis=0)
    axes = np.array(axes).reshape(rows, cols)

    # Define normalization parameters
    means = np.array([0.485, 0.456, 0.406])
    stds = np.array([0.229, 0.224, 0.225])

    for i in range(n_images):
        for j, img in enumerate([original_images[i], augmented_images[i]]):
            ax = axes[i, j]

            if isinstance(img, torch.Tensor):
                img = img.permute(1, 2, 0).cpu().numpy()

            # Only unnormalize augmented images
            if j == 1 and normalize:
                img = img * stds + means
                img = np.clip(img, 0, 1)

            ax.imshow(img)
            label = classes[labels[i]]
            # title_prefix = "Original" if j == 0 else "Base"
            # title_prefix = "Origin" if j == 0 else "+ Horizontal Flip "
            # title_prefix = "Origin" if j == 0 else "+ Random Rotation "
            # title_prefix = "Origin" if j == 0 else "+ Random Crop "
            title_prefix = "Base" if j == 0 else "+ Random Erasing "
            # title_prefix = "Original" if j == 0 else "Augmented"\

            ax.set_title(f"{title_prefix}", fontsize=50, fontname='serif')
            # ax.set_title(f"{title_prefix}: {label}", fontsize=50, fontname='serif')
            ax.axis('off')

    fig.tight_layout(pad=2.0, w_pad=1.0, h_pad=1.0)

    if datatime is None:
        datatime = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    
    save_dir = "./results/input_display"
    os.makedirs(save_dir, exist_ok=True)
    path_display = os.path.join(save_dir, f"{datatime}_augmentation_visualization.png")
    fig.savefig(path_display)
    plt.close(fig)

    print(f"Augmentation visualization saved at: {path_display}")

    
import torch
import pdb

def plot_transformer_images(data_points, classes, datatime=None, num_images=None, normalize=True):
    """
    Plot a grid of images with labels.

    Parameters:
    - data_points (list of dict): List of {"pixel_values": tensor, "label": int}.
    - classes (list of str): Class names for labels.
    - datatime (str, optional): Custom timestamp for saving the image file.
    - num_images (int, optional): Number of images to display. Defaults to None.
    - normalize (bool): Whether to apply normalization to images before plotting.
    """
    if num_images is None:
        num_images = len(data_points)

    n_images = min(num_images, len(data_points))

    # 计算合适的网格大小
    rows = int(np.ceil(np.sqrt(n_images)))
    cols = int(np.ceil(n_images / rows))

    # 创建子图
    fig, axes = plt.subplots(rows, cols, figsize=(15, 15))
    axes = axes.flatten()

    # 预训练模型的均值和标准差（ViT）
    means = np.array([0.485, 0.456, 0.406])
    stds = np.array([0.229, 0.224, 0.225])

    for i in range(n_images):
        ax = axes[i]
        data_point = data_points[i]
        
        # 获取图像数据和标签
        image = data_point["pixel_values"]
        label = data_point["label"]

        # **检查数据类型**
        if isinstance(image, torch.Tensor):
            # 处理 (C, H, W) -> (H, W, C)
            image = image.permute(1, 2, 0).cpu().numpy()
        else:
            raise TypeError(f"Expected torch.Tensor for image, got {type(image)}")

        if normalize:
            # 反归一化
            image = image * stds + means
            image = np.clip(image, 0, 1)  # 确保在 [0,1] 之间
        
        ax.imshow(image)
        ax.set_title(classes[label], fontsize=12)
        ax.axis('off')

    # 隐藏多余的子图
    for j in range(n_images, len(axes)):
        axes[j].axis('off')

    # 调整布局
    fig.tight_layout(pad=1.0, w_pad=0, h_pad=0)

    # 生成时间戳
    if datatime is None:
        datatime = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")

    # 保存路径
    save_dir = "./results/input_display"
    os.makedirs(save_dir, exist_ok=True)
    path_display = os.path.join(save_dir, f"{datatime}_data_visualization.png")

    # 保存并关闭
    fig.savefig(path_display)
    plt.close(fig)

    print(f"Visualization saved at: {path_display}")


def normalize_image(image):
    # Assuming image is a PyTorch tensor with shape (C, H, W)
    image = image.permute(1, 2, 0)  # Change to (H, W, C) for visualization
    image = image - image.min()
    image = image / (image.max() - image.min())
    return image