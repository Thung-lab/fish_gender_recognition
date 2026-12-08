import torchvision.transforms as transforms
# from data import random_erasing
import torchvision.datasets as datasets
import torch.utils.data as Data
import copy
import cv2
import sys
import os

# current_dir = os.path.dirname(os.path.abspath(__file__))
# sys.path.append(os.path.join(current_dir, ".."))
# from data.vis import plot_images

import numpy as np
from pathlib import Path
import glob

from typing import Any, Callable, cast, Dict, List, Optional, Tuple, Union
from PIL import Image
import pdb

# from data.check_data_padding import pad_to_target_size
import pytz
import datetime

from torchvision.datasets.folder import make_dataset, IMG_EXTENSIONS

from util.get_img_with_lang_sam import get_img_mask, load_json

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

def load_img_from_lang_sam(path,img_size, padding_color, lang_sam_masks, save_dir):

    img = get_img_mask(lang_sam_masks, path, save_dir)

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

    # cv2.imwrite('merge_img_with_mask.png',pil_image)
    save_path = os.path.join(save_dir,'merge_img_with_mask.png')
    if not os.path.exists(os.path.dirname(save_path)):
        os.makedirs(os.path.dirname(save_path))
    pil_image.save(save_path)
    return pil_image  # img, hw_original, hw_resized

def load_img_with_mask(path,img_size, padding_color):
    img0 = cv2.imread(path)  # BGR
    # mask_path = path.replace("Fish_Delta_Smelt","Fish_Delta_Smelt_Mask").replace(".JPG","_mask.png")
    mask_path = path.replace("Fish_Delta_Smelt","Fish_Delta_Smelt_lang_sam")
    mask = cv2.imread(mask_path)
    img = np.where(mask != 0, img0, 0)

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


class Fish_Folder(datasets.VisionDataset):
    """An abstract Dataset class wrapped around Pytorch Dataset class.
    """
    def __init__(
        self,
        path_file,
        classes,
        root = None,
        transform: Optional[Callable] = None,
        target_transform: Optional[Callable] = None,
        img_size = None,
        padding_color = (0,0,0)
    ):
        super().__init__(root, transform=transform, target_transform=target_transform)
        self.path_file = path_file
        self.img_size = img_size

        self.padding_color = padding_color  # default black
        
        imgs_path = self.__getpaths__()

        # self.imgs_path = imgs_path
        self.imgs_path = [
            # path.strip().replace("dataset", "dataset/Delta_Smelt") for path in imgs_path
            path.strip() for path in imgs_path
        ]

        # self.loader = lambda path: load_image(path, self.img_size, self.padding_color)
        # self.loader = load_image
        # self.loader = load_img_with_mask

        self.save_dir = "results/input_data"

        self.lang_sam_json_path = os.path.join(*self.path_file.split("/")[:-1]) +"/data_phase" + \
                            self.path_file.split("/")[-2][-1] + ".json"
        pdb.set_trace()
        print(f"lang_sam_json:{self.lang_sam_json_path}")
        
        self.lang_sam_json = load_json(self.lang_sam_json_path)
        self.loader = load_img_from_lang_sam
        

        self.classes = classes
        self.class_to_idx = {cls_name: idx for idx, cls_name in enumerate(classes)}
        self.imgs = self.make_dataset(self.imgs_path, self.class_to_idx)
        
    def make_dataset(
        self, img_paths: List[str], class_to_idx: Dict[str, int]
    ) -> List[Tuple[str, int]]:
        """
        Generates a list of samples of the form (path_to_sample, class index).

        Args:
            img_paths (List[str]): List of image paths from the text file.
            class_to_idx (Dict[str, int]): Mapping from class names to class indices.

        Returns:
            List[Tuple[str, int]]: List of (file path, class index).
        """
        dataset = []
        for path in img_paths:
            # Infer class from the file name or path
            # Assumes the class name is in the path or file structure
            class_id = self.path_to_labelids(path)
            dataset.append((path, class_id))
        return dataset
    
    def __getpaths__(self):
    
        if self.path_file and os.path.exists(self.path_file):
            try:
                imgs_path = open(self.path_file).readlines()
            except:
                print("{self.path_file} reading exists error")

            return imgs_path
        
    def path_to_labelids(self,path):
        label_class = path.split('/')[-2].split('_')[1]
        for id, ele in enumerate(self.classes):
            if label_class == ele:
                class_id = id
        return class_id

    def __getitem__(self, index: int) -> Tuple[Any, Any]:
        """
        Args:
            index (int): Index

        Returns:
            tuple: (sample, target) where target is class_index of the target class.
        """
        # pdb.set_trace()
        img_path = self.imgs_path[index]
        # img_path = self.imgs_path[index].strip().replace("dataset","dataset/Delta_Smelt")
        target = self.path_to_labelids(img_path)
        # sample = self.loader(img_path, self.img_size)
        if not os.path.exists(img_path):
            print(f"The path does not exist: {img_path}")
        else:
            # sample = self.loader(img_path, self.img_size, self.padding_color)
            sample = self.loader(img_path, self.img_size, self.padding_color, self.lang_sam_json, self.save_dir)

            if self.transform is not None:
                sample = self.transform(sample)
            if self.target_transform is not None:
                target = self.target_transform(target)

        return sample, target

    def __len__(self) -> int:
        return len(self.imgs_path)
    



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
    train_val_data = Fish_Folder(path_file = train_val_path, classes = classes,
                                transform = train_transforms,img_size = target_size,
                                padding_color = padding_color_specific)

    # pdb.set_trace()

    # vis
    N_IMAGES = 16
    images, labels = zip(*[(image, label) for image, label in 
                            [train_val_data[i] for i in range(N_IMAGES)]])
    classes = train_val_data.classes

    # plot_images(images, labels, classes, datatime)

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
    test_data = Fish_Folder(path_file = test_path, classes = classes,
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
                                # transforms.RandomCrop(target_size, padding = 10),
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


    train_data = Fish_Folder(path_file = train_path, classes = classes,
                                    transform = train_transforms,img_size=target_size)
   
    val_data = Fish_Folder(path_file = val_path, classes = classes,
                                transform = test_transforms,img_size=target_size)

    test_data = Fish_Folder(path_file = test_path, classes = classes,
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
