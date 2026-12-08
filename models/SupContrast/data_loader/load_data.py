import torchvision.transforms as transforms
import torchvision.datasets as datasets
import torch.utils.data as Data
import copy
import cv2
import os
import sys
current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(current_dir)
# sys.path.append(os.path.join(current_dir, "vis.py"))
import pdb
# print(sys.path)
# pdb.set_trace()
# import vis
from vis import plot_images
import numpy as np
from pathlib import Path
import glob
from typing import Any, Callable, cast, Dict, List, Optional, Tuple, Union
from PIL import Image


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


def default_loader(path: str) -> Any:
   # pdb.set_trace()
   img0 = cv2.imread(path)  # BGR
   img = letterbox(img0)
   # img = img[:, :, ::-1].transpose(2, 0, 1) # BGR to RGB
   cv2_image_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
   pil_image = Image.fromarray(cv2_image_rgb)
   return pil_image  

def load_image(path,img_size):
   # pdb.set_trace()
   img = cv2.imread(path)  # BGR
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
   return pil_image  # img, hw_original, hw_resized


class TwoCropTransform:
    """Create two crops of the same image"""
    def __init__(self, transform):
        self.transform = transform

    def __call__(self, x):
        return [self.transform(x), self.transform(x)]
    
    
class Fish_Folder(datasets.DatasetFolder):
    """An abstract Dataset class wrapped around Pytorch Dataset class.
    """
    def __init__(
        self,
        root: str,
        loader: Callable[[str], Any] = load_image,
        transform: Optional[Callable] = None,
        target_transform: Optional[Callable] = None,
        is_valid_file: Optional[Callable[[str], bool]] = None,
        img_size = None
    ):
        super().__init__(
            root,
            loader,
            IMG_EXTENSIONS if is_valid_file is None else None,
            transform=transform,
            target_transform=target_transform,
            is_valid_file=is_valid_file,
        )
        self.img_size = img_size

    def __getitem__(self, index: int) -> Tuple[Any, Any]:
        """
        Args:
            index (int): Index

        Returns:
            tuple: (sample, target) where target is class_index of the target class.
        """
        # pdb.set_trace()
        path, target = self.samples[index]
        sample = self.loader(path, self.img_size)
        if self.transform is not None:
            sample = self.transform(sample)
        if self.target_transform is not None:
            target = self.target_transform(target)

        return sample, target

    def __len__(self) -> int:
        return len(self.samples)



def dataload(train_dir, test_dir, BATCH_SIZE = 8):
   

   padding_color = (255, 255, 255)  # 白色
   target_size = 224 #(640,640) (224,224)
   pretrained_means = [0.485, 0.456, 0.406]
   pretrained_stds= [0.229, 0.224, 0.225]


   train_transforms = transforms.Compose([

                              transforms.Resize(target_size),
                              transforms.RandomRotation(30),
                              transforms.RandomHorizontalFlip(0.5),
                             # transforms.ColorJitter(brightness=(0.5,1.5),contrast=(1),saturation=(0.5,1.5),hue=(-0.1,0.1)), # randomly change the brightness, contrast, saturation and hue of an image
                              transforms.RandomCrop(target_size, padding = 10),
                              transforms.ToTensor(),
                              transforms.Normalize(mean = pretrained_means, 
                                                   std = pretrained_stds)
                        ])

   test_transforms = transforms.Compose([
                              # transforms.Resize(target_size),
                           #    transforms.CenterCrop(pretrained_size),
                              transforms.ToTensor(),
                              transforms.Normalize(mean = pretrained_means, 
                                                   std = pretrained_stds)
                        ])


   train_data = Fish_Folder(root = train_dir,
                                    transform=TwoCropTransform(train_transforms),img_size=target_size)


   test_data = Fish_Folder(root = test_dir, 
                                    transform = test_transforms,img_size=target_size)

   VALID_RATIO = 0.9
   n_train_examples = int(len(train_data) * VALID_RATIO)
   n_valid_examples = len(train_data) - n_train_examples

   train_data, valid_data = Data.random_split(train_data, 
                                             [n_train_examples, n_valid_examples])

   valid_data = copy.deepcopy(valid_data)
   valid_data.dataset.transform = test_transforms


   print(f'Number of training examples: {len(train_data)}')
   print(f'Number of validation examples: {len(valid_data)}')
   print(f'Number of testing examples: {len(test_data)}')

   

   train_iterator = Data.DataLoader(train_data, 
                                    shuffle = True, 
                                    batch_size = BATCH_SIZE)

   valid_iterator = Data.DataLoader(valid_data, 
                                    batch_size = BATCH_SIZE)

   test_iterator = Data.DataLoader(test_data, 
                                 batch_size = BATCH_SIZE)

   # vis
   N_IMAGES = 25
   images, labels = zip(*[(image[0], label) for image, label in 
                              [train_data[i] for i in range(N_IMAGES)]])
   classes = test_data.classes
   plot_images(images, labels, classes)

   return train_iterator, valid_iterator, test_iterator



if __name__=="__main__":
   train_dir = "/dataset/Fish_Delta_Smelt/train_org" 
   test_dir = "/dataset/Fish_Delta_Smelt/test_org"
   dataload(train_dir, test_dir,BATCH_SIZE = 8)