import os
import json
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import cv2
import pdb

from collections import defaultdict

def search_ele(data:list,query_key:str,query_value:str):
    # Precompute the index
    index = defaultdict(list)
    for item in data:
        if query_key in item:
            index[item[query_key]].append(item)

    # Query efficiently
    # pdb.set_trace()
    matching_elements = index.get(query_value, [])
    # print("Matching Elements:", matching_elements)
    return matching_elements

def process_and_visualize_from_json(json_file, save_dir):
    """
    Subtract mask areas from the original images and save the results.
    Also, save the combined images with mask overlays.

    Args:
        json_file (str): Path to the JSON file.
        save_dir (str): Directory to save processed images and overlays.
    """
    # Create the save directory if it doesn't exist
    os.makedirs(save_dir, exist_ok=True)

    # Load annotations from JSON
    with open(json_file, "r") as f:
        annotations = json.load(f)
        annotations = json.loads(annotations)

    # pdb.set_trace()
    query_key = "imagePath"
    query_value = annotations[0]["imagePath"]
    query_img = search_ele(annotations,query_key,query_value)

    for annotation in annotations:
        image_path = annotation["imagePath"]
        masks = annotation["shapes"]

        # Load the original image
        full_image_path = image_path
        image = Image.open(full_image_path).convert("RGB")
        image_array = np.asarray(image)

        # Create a blank mask
        height, width = image_array.shape[:2]
        mask = np.zeros((height, width), dtype=np.uint8)

        # Create the mask from shapes
        for shape in masks:
            points = np.array(shape["points"], dtype=np.int32)
            cv2.fillPoly(mask, [points], color=255)  # Fill the mask

        # Subtract the mask area from the original image
        # Masked areas become black (0)
        # pdb.set_trace()
        # inverted_mask = cv2.bitwise_not(mask)
        subtracted_image = cv2.bitwise_and(image_array, image_array, mask = mask)

        # Save the subtracted image
        subtracted_image_path = os.path.join(save_dir, f"subtracted_{os.path.basename(image_path)}")
        Image.fromarray(subtracted_image).save(subtracted_image_path)
        print(f"Saved subtracted image: {subtracted_image_path}")

        # Combine original image and mask for saving
        combined_image = cv2.addWeighted(image_array, 0.7, cv2.applyColorMap(mask, cv2.COLORMAP_JET), 0.3, 0)
        combined_image_path = os.path.join(save_dir, f"combined_{os.path.basename(image_path)}")
        Image.fromarray(combined_image).save(combined_image_path)
        print(f"Saved combined image: {combined_image_path}")

        # Optional: Visualize the results
        plt.figure(figsize=(15, 5))

        # Show the subtracted image
        plt.subplot(1, 2, 1)
        plt.imshow(subtracted_image)
        plt.axis("off")
        plt.title(f"Subtracted: {os.path.basename(image_path)}")

        # Show the combined image with the mask overlay
        plt.subplot(1, 2, 2)
        plt.imshow(combined_image)
        plt.axis("off")
        plt.title(f"Combined with Mask: {os.path.basename(image_path)}")

        # plt.show()



if __name__ == "__main__":

    # Visualize results from the generated JSON
    json_path = "/workspace/data/txt_path_phase3/data_phase3.json"
    image_dir = "results/phase3"  # Replace with your image directory
    if not os.path.exists(image_dir):
        os.makedirs(image_dir)
    process_and_visualize_from_json(json_path, image_dir)