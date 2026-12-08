import pdb

import numpy as np
import cv2
import os

def merge_img_with_mask(img, mask):
    img_fuse = np.where(img, mask, 0)
    
    
# mark_bbox = [[0.3,0.42]*img_width,[0.2,0.4]*img_height]

def mask_mark(img):
    img_height, img_width = img.shape[:2]
    mark_mask = np.zeros(img.shape, np.uint8)
    mark_bbox = [[0.3*img_width, 0.2*img_height], [0.42*img_width, 0.4*img_height]]
    cv2.fillPoly(mark_mask, [mark_bbox], (0,255,0))
    cv2.imwrite('mark.png', mask_mark)
    return mark_mask