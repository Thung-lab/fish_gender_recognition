import torchvision.transforms as transforms
# from data import random_erasing
import torchvision.datasets as datasets
import torch.utils.data as Data
import copy
import cv2
import sys
import os
current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(current_dir, ".."))
from data.vis import plot_transformer_images
import numpy as np
from pathlib import Path
import glob

from typing import Any, Callable, cast, Dict, List, Optional, Tuple, Union
from PIL import Image
import pdb

from data.check_data_padding import pad_to_target_size
import pytz
import datetime


import torch


img_formats = ['bmp', 'jpg', 'jpeg', 'png', 'tif', 'tiff', 'dng', 'webp', 'mpo']  # acceptable image suffixes
vid_formats = ['mov', 'avi', 'mp4', 'mpg', 'mpeg', 'm4v', 'wmv', 'mkv']  # acceptable video suffixes
IMG_EXTENSIONS = (".jpg", ".jpeg", ".png", ".ppm", ".bmp", ".pgm", ".tif", ".tiff", ".webp")


def letterbox(img, new_shape=(640, 640), color=(255, 255, 255), auto=False, scaleFill=False, scaleup=True, stride=4):
    # Resize and pad image while meeting stride-multiple constraints
    shape = img.shape[:2]  # current shape [height, width]
    if isinstance(new_shape, int):
        new_shape = (new_shape, new_shape)

    # Scale ratio (new / old)
    r = min(new_shape[0] / shape[0], new_shape[1] / shape[1])
    if not scaleup:  # only scale down, do not scale up (for better test mAP)
        r = min(r, 1.0)

    # Compute padding
    ratio = r, r  # width, height ratios
    new_unpad = int(round(shape[1] * r)), int(round(shape[0] * r))
    dw, dh = new_shape[1] - new_unpad[0], new_shape[0] - new_unpad[1]  # wh padding
    if auto:  # minimum rectangle
        dw, dh = np.mod(dw, stride), np.mod(dh, stride)  # wh padding
    elif scaleFill:  # stretch
        dw, dh = 0.0, 0.0
        new_unpad = (new_shape[1], new_shape[0])
        ratio = new_shape[1] / shape[1], new_shape[0] / shape[0]  # width, height ratios

    dw /= 2  # divide padding into 2 sides
    dh /= 2

    if shape[::-1] != new_unpad:  # resize
        img = cv2.resize(img, new_unpad, interpolation=cv2.INTER_LINEAR)
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    img = cv2.copyMakeBorder(img, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color)  # add border
   #  img, ratio, (dw, dh)
    return img


def load_image(path, img_size, padding_color):

   img = cv2.imread(path)  # BGR
#    pdb.set_trace()
   assert img is not None, 'Image Not Found ' + path
   h0, w0 = img.shape[:2]  # orig hw
   r = img_size / max(h0, w0)  # ratio
   if r != 1:  # if sizes are not equal
      img = cv2.resize(img, (int(w0 * r), int(h0 * r)),
                        cv2.INTER_LINEAR)
    #   img = letterbox(img,color=(0, 0, 0))
      img = letterbox(img, new_shape= img_size, color = padding_color)
      # img = img[:, :, ::-1].transpose(2, 0, 1) # BGR to RGB
      cv2_image_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
      pil_image = Image.fromarray(cv2_image_rgb)
   return pil_image  # img, hw_original, hw_resized


def load_img_with_mask(path,img_size, padding_color):
    img0 = cv2.imread(path)  # BGR
    mask_path = path.replace("Fish_Delta_Smelt","Fish_Delta_Smelt_Mask").replace(".JPG","_mask.png")
    mask = cv2.imread(mask_path)
    img = np.where(mask != 0, img0, 0)
    # pdb.set_trace()
    assert img is not None, 'Image Not Found ' + path
    h0, w0 = img.shape[:2]  # orig hw
    r = img_size / max(h0, w0)  # ratio
    if r != 1:  # if sizes are not equal
        img = cv2.resize(img, (int(w0 * r), int(h0 * r)),
                        cv2.INTER_LINEAR)
        # img = letterbox(img)
        img = letterbox(img, new_shape= img_size, color = padding_color)
        # img = img[:, :, ::-1].transpose(2, 0, 1) # BGR to RGB
        cv2_image_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        pil_image = Image.fromarray(cv2_image_rgb)
    # pdb.set_trace()
    # cv2.imwrite('merge_img_with_mask.png',pil_image)
    save_path = 'results/demo/merge_img_with_mask.png'
    if not os.path.exists(os.path.dirname(save_path)):
        os.makedirs(os.path.dirname(save_path))
    pil_image.save(save_path)
    return pil_image  # img, hw_original, hw_resized


def load_img_with_mask_and_mark(path,img_size):
    img0 = cv2.imread(path)  # BGR
    mask_path = path.replace("Fish_Delta_Smelt","Fish_Delta_Smelt_Mask").replace(".JPG","_mask.png")
    mask = cv2.imread(mask_path)
    # pdb.set_trace()
    mark_mask = mask_mark(img0)
    img1 = np.where(mask != 0, img0, 0)
    img = np.where(mark_mask != 0, 0, img1)
    assert img is not None, 'Image Not Found ' + path
    h0, w0 = img.shape[:2]  # orig hw
    r = img_size / max(h0, w0)  # ratio
    if r != 1:  # if sizes are not equal
        img = cv2.resize(img, (int(w0 * r), int(h0 * r)),
                        cv2.INTER_LINEAR)
        img = letterbox(img)
        # img = img[:, :, ::-1].transpose(2, 0, 1) # BGR to RGB
        cv2_image_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        pil_image = Image.fromarray(cv2_image_rgb)
    # pdb.set_trace()
    # cv2.imwrite('merge_img_with_mask.png',pil_image)
    pil_image.save('merge_img_with_mask.jpg')
    return pil_image  # img, hw_original, hw_resized

def mask_mark(img):
    img_height, img_width = img.shape[:2]
    mark_mask = np.zeros(img.shape, np.uint8)
    mark_bbox = np.array([[0.3*img_width, 0.2*img_height], [0.3*img_width, 0.5*img_height], [0.4*img_width, 0.5*img_height], [0.4*img_width, 0.2*img_height]],dtype = np.int32)
    cv2.fillPoly(mark_mask, [mark_bbox], (255,255,255))
    cv2.imwrite('mark.jpg', mark_mask)
    return mark_mask


from datasets import Dataset
from transformers import ViTImageProcessor, ViTForImageClassification
from PIL import Image
import os


class FishDatasetHF:
    """Converts PyTorch Fish_Folder dataset to Hugging Face-compatible format."""
    
    def __init__(self, path_file, classes, transform=None, img_size=(224, 224), padding_color=(0, 0, 0), model_name="google/vit-base-patch16-224"):
        self.path_file = path_file
        self.classes = classes
        self.transform = transform
        self.img_size = img_size
        self.padding_color = padding_color
        
        # Load the ViT processor
        self.processor = ViTImageProcessor.from_pretrained(model_name)
        
        # Read the image paths from the file
        self.imgs_path = self.__get_paths__()
    
    def __get_paths__(self):
        """Reads image paths from the file."""
        if os.path.exists(self.path_file):
            with open(self.path_file, "r") as f:
                return [line.strip() for line in f.readlines()]
        return []

    def path_to_labelids(self, path):
        """Extracts label index from path."""
        label_class = path.split('/')[-2].split('_')[1]
        return self.classes.index(label_class) if label_class in self.classes else -1

    def load_image(self, img_path):
        """Loads and preprocesses an image."""
        image = Image.open(img_path).convert("RGB")


        # Apply custom transformation if provided
        # if self.transform:
        #     image = self.transform(image)
        
        # Process the image to match ViT input requirements
        # pdb.set_trace()
        inputs = self.processor(images=image, return_tensors="pt", size=self.img_size)
        return inputs["pixel_values"].squeeze(0)  # Remove batch dimension

    def __len__(self):
        return len(self.imgs_path)

    def __getitem__(self, index):
        """Returns processed image and label."""
        img_path = self.imgs_path[index]
        image = self.load_image(img_path)
        label = self.path_to_labelids(img_path)
        return {"pixel_values": image, "label": label}

    def to_huggingface_dataset(self):
        """Converts dataset to Hugging Face format."""
        pixel_values = []
        labels = []
        
        for i in range(len(self)):
            data_point = self[i]
            pixel_values.append(data_point["pixel_values"])
            labels.append(data_point["label"])

        # Return a Hugging Face dataset using separate lists for pixel values and labels
        return Dataset.from_dict({"pixel_values": pixel_values, "label": labels})



def collate_fn(batch):
    """Collate function to handle batching of Hugging Face dataset."""
    # We assume the batch is a list of dictionaries.
    # `batch` contains a list of dictionaries, each of the form:
    # {'pixel_values': tensor, 'label': int}
    
    # Stack all 'pixel_values' tensors in the batch
    pixel_values = torch.stack([item['pixel_values'] for item in batch])
    
    # Stack all labels in the batch
    labels = torch.tensor([item['label'] for item in batch])
    
    # Return the batched data as a dictionary
    return {"pixel_values": pixel_values, "label": labels}


def fish_dataset_kfold(train_val_path, datatime):
    classes  = ["Female", "Male"]
    classes_ids  = [0, 1]
    padding_color_specific = (0, 0, 0)  # black
    target_size = 224
    # target_size = 224 # (224,224) #(640,640) #(80,80) 
    crop_rate = 0.8
    crop_size = crop_rate*target_size
    pretrained_means = [0.485, 0.456, 0.406]
    pretrained_stds= [0.229, 0.224, 0.225]


    # train_transforms = transforms.Compose([


    #                         transforms.RandomRotation(30),
    #                         transforms.RandomHorizontalFlip(0.5),
    #                         transforms.RandomCrop(target_size, padding = 10),
                    
    #                 ])
    
    train_transforms = transforms.Compose([

                            
                            # transforms.RandomRotation(45),
                            transforms.RandomRotation(15),
                            transforms.RandomHorizontalFlip(0.5),
                            # transforms.Lambda(lambda img: pad_to_target_size(img, target_size, padding_color)),
                            
                            # transforms.ColorJitter(brightness=(0.5,1.5),contrast=(1),saturation=(0.5,1.5),hue=(-0.1,0.1)), # randomly change the brightness, contrast, saturation and hue of an image
                            transforms.RandomCrop(crop_size, padding = 10),
                            
                            transforms.ToTensor(),
                            transforms.Normalize(mean = pretrained_means, 
                                                std = pretrained_stds),
                            # random_erasing.RandomErasing()
                            transforms.RandomErasing(p=0.5, scale=(0.01, 0.1), ratio=(0.1, 1), value=0, inplace=False)
                    ])

    # train_transforms = transforms.Compose([transforms.ToTensor()])
    train_val_data = FishDatasetHF(path_file = train_val_path, classes = classes,
                                transform = train_transforms,img_size = target_size,
                                padding_color = padding_color_specific)

    # pdb.set_trace()

    # vis
    N_IMAGES = 16

    data_points = [train_val_data[i] for i in range(N_IMAGES)]
    # images = [dp["pixel_values"] for dp in data_points]
    # labels = [dp["label"] for dp in data_points]

    classes = train_val_data.classes

    plot_transformer_images(data_points, classes, datatime)

    return train_val_data
    
def fish_test_dataset(test_path):

    classes  = ["Female", "Male"]
    classes_ids  = [0, 1]

    padding_color = (0, 0, 0)  # blacl
    target_size = 224 #224 #640 #(224,224)
    pretrained_means = [0.485, 0.456, 0.406]
    pretrained_stds= [0.229, 0.224, 0.225]

    test_transforms = transforms.Compose([
                                    # transforms.Resize(target_size),
                                #    transforms.CenterCrop(pretrained_size),
                                    # transforms.ColorJitter(brightness=(0.5,1.5),contrast=(1),saturation=(0.5,1.5),hue=(-0.1,0.1)), 
                                    transforms.ToTensor(),
                                    transforms.Normalize(mean = pretrained_means, 
                                                        std = pretrained_stds)
                            ])
    test_data = FishDatasetHF(path_file = test_path, classes = classes,
                                transform = test_transforms,img_size=target_size)
    return test_data


def dataload(train_path, val_path, test_path, BATCH_SIZE = 8):
   
    classes  = ["Female", "Male"]
    classes_ids  = [0, 1]

    padding_color = (255, 255, 255)  # 白色
    target_size = 640 #(640,640)
    pretrained_means = [0.485, 0.456, 0.406]
    pretrained_stds= [0.229, 0.224, 0.225]
      
    train_transforms = transforms.Compose([

                                # transforms.Resize(target_size),
                                # transforms.RandomRotation(15),
                                transforms.RandomRotation(30),
                                transforms.RandomHorizontalFlip(0.5),
                                # transforms.ColorJitter(brightness=(0.5,1.5),contrast=(1),saturation=(0.5,1.5),hue=(-0.1,0.1)), # randomly change the brightness, contrast, saturation and hue of an image
                                transforms.RandomCrop(target_size, padding = 10),
                                transforms.ToTensor(),
                                transforms.Normalize(mean = pretrained_means, 
                                                    std = pretrained_stds),
                                # random_erasing.RandomErasing()
                        ])
    


    test_transforms = transforms.Compose([
                                # transforms.Resize(target_size),
                            #    transforms.CenterCrop(pretrained_size),
                                transforms.ToTensor(),
                                transforms.Normalize(mean = pretrained_means, 
                                                    std = pretrained_stds)
                        ])


    train_data = FishDatasetHF(path_file = train_path, classes = classes,
                                    transform = train_transforms,img_size=target_size)
   
    val_data = FishDatasetHF(path_file = val_path, classes = classes,
                                transform = test_transforms,img_size=target_size)

    test_data = FishDatasetHF(path_file = test_path, classes = classes,
                                    transform = test_transforms,img_size=target_size)

    print(f'Number of training examples: {len(train_data)}')
    print(f'Number of validation examples: {len(val_data)}')
    print(f'Number of testing examples: {len(test_data)}')


    train_iterator = Data.DataLoader(train_data, 
                                shuffle = True, 
                                batch_size = BATCH_SIZE)

    valid_iterator = Data.DataLoader(val_data, 
                                batch_size = BATCH_SIZE,shuffle=False)

    test_iterator = Data.DataLoader(test_data, 
                                batch_size = BATCH_SIZE, shuffle=False)

    # vis
    N_IMAGES = 25
    images, labels = zip(*[(image, label) for image, label in 
                            [train_data[i] for i in range(N_IMAGES)]])
    classes = test_data.classes

    # plot_images(images, labels, classes)

    return train_iterator, valid_iterator, test_iterator

def datatime(timezone = 'America/Los_Angeles'):
    # Define the time zone
    pacific_tz = pytz.timezone(timezone)
    
    # Get the current time in the specified time zone
    current_datetime = datetime.datetime.now(pacific_tz)
    
    # Format the datetime object into a string
    formatted_datetime = current_datetime.strftime("%Y%m%d_%H_%M_%S")
    
    return formatted_datetime


if __name__=="__main__":
    
    
    # data load
    train_val_path = "data/txt_path_phase3/train_val_data.txt"
    test_path = "data/txt_path_phase3/test_data.txt"

    datatime_1 = datatime()
    train_val_data = fish_dataset_kfold(train_val_path,datatime_1)
