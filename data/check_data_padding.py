import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

def pad_to_target_size(image, target_size, padding_color):
    """
    Resize and/or pad an image to fit the target size while preserving the aspect ratio.

    Parameters:
    - image (PIL Image): The image to resize and pad.
    - target_size (int): The size to pad the image to (both width and height).
    - padding_color (tuple): The RGB color to use for padding.

    Returns:
    - PIL Image: The resized and padded image.
    """


    original_width, original_height = image.size
    
    # Calculate new dimensions preserving the aspect ratio
    if original_width > target_size or original_height > target_size:
        # Determine the resizing ratio to fit within the target size
        ratio = min(target_size / original_width, target_size / original_height)
        new_width = int(original_width * ratio)
        new_height = int(original_height * ratio)
        
        # Resize the image
        image = image.resize((new_width, new_height), Image.ANTIALIAS)
        original_width, original_height = new_width, new_height
    
    # Create a new image with the target size and padding color
    new_image = Image.new('RGB', (target_size, target_size), padding_color)
    
    # Calculate padding to center the resized image
    paste_x = (target_size - original_width) // 2
    paste_y = (target_size - original_height) // 2
    
    # Paste the resized image onto the new image
    new_image.paste(image, (paste_x, paste_y))
    
    return new_image

def compute_and_plot_histograms(original_image, padded_image, output_path):
    """
    Compute and plot histograms for both the original and padded images.

    Parameters:
    - original_image (PIL Image): The original image.
    - padded_image (PIL Image): The padded image.
    - output_path (str): Path to save the histogram plots.
    """
    # Convert images to NumPy arrays
    original_image_np = np.array(original_image)
    padded_image_np = np.array(padded_image)
    
    # Print the shape and pixel value statistics for both images
    print("Original image statistics:")
    print("  Shape:", original_image_np.shape)
    print("  Min pixel value:", np.min(original_image_np))
    print("  Max pixel value:", np.max(original_image_np))
    print("  Mean pixel value:", np.mean(original_image_np))
    print("  Std deviation of pixel values:", np.std(original_image_np))
    
    print("Padded image statistics:")
    print("  Shape:", padded_image_np.shape)
    print("  Min pixel value:", np.min(padded_image_np))
    print("  Max pixel value:", np.max(padded_image_np))
    print("  Mean pixel value:", np.mean(padded_image_np))
    print("  Std deviation of pixel values:", np.std(padded_image_np))
    
    # Compute histograms for each channel
    def compute_histogram(image_np):
        hist_r, bins_r = np.histogram(image_np[:, :, 0], bins=256, range=(0, 256))
        hist_g, bins_g = np.histogram(image_np[:, :, 1], bins=256, range=(0, 256))
        hist_b, bins_b = np.histogram(image_np[:, :, 2], bins=256, range=(0, 256))
        return hist_r, hist_g, hist_b

    hist_r_orig, hist_g_orig, hist_b_orig = compute_histogram(original_image_np)
    hist_r_padded, hist_g_padded, hist_b_padded = compute_histogram(padded_image_np)
    
    # Plot and save histograms
    plt.figure(figsize=(18, 6))
    
    plt.subplot(2, 3, 1)
    plt.plot(hist_r_orig, color='red')
    plt.title('Original Red Channel Histogram')
    
    plt.subplot(2, 3, 2)
    plt.plot(hist_g_orig, color='green')
    plt.title('Original Green Channel Histogram')
    
    plt.subplot(2, 3, 3)
    plt.plot(hist_b_orig, color='blue')
    plt.title('Original Blue Channel Histogram')
    
    plt.subplot(2, 3, 4)
    plt.plot(hist_r_padded, color='red')
    plt.title('Padded Red Channel Histogram')
    
    plt.subplot(2, 3, 5)
    plt.plot(hist_g_padded, color='green')
    plt.title('Padded Green Channel Histogram')
    
    plt.subplot(2, 3, 6)
    plt.plot(hist_b_padded, color='blue')
    plt.title('Padded Blue Channel Histogram')
    
    plt.tight_layout()
    plt.savefig(f'{output_path}/histograms.png')
    plt.show()

def save_images(original_image, padded_image, output_path):
    """
    Save the original and padded images.

    Parameters:
    - original_image (PIL Image): The original image.
    - padded_image (PIL Image): The padded image.
    - output_path (str): Path to save the images.
    """
    original_image.save(f'{output_path}/original_image.png')
    padded_image.save(f'{output_path}/padded_image.png')

# Example usage
if __name__ == "__main__":
    input_image_path = '/dataset/Fish_Delta_Smelt/2013_Male_Session_3/DS-3040-4_3-[2013-05-28]-[09-57]-FCCL.JPG'
    output_path = 'results'
    target_size = 640
    padding_color = (0, 0, 0)  # Black padding

    # Load the original image
    original_image = Image.open(input_image_path)

    # Pad the image
    padded_image = pad_to_target_size(original_image, target_size, padding_color)

    # Save images
    save_images(original_image, padded_image, output_path)

    # Compute and plot histograms
    compute_and_plot_histograms(original_image, padded_image, output_path)
