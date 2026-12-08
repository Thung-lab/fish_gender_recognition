# -*- coding: utf-8 -*-
import cv2
import json
import numpy as np
import os

import pdb
# from tqdm import tqdm
import time

def ConvertPolygonToMask(jsonPath):
    with open(jsonPath, 'r', encoding = 'utf-8') as jsonf:
        json_data = json.load(jsonf)
        img_h = json_data["imageHeight"]
        img_w = json_data["imageWidth"]
        mask = np.zeros((img_h, img_w), np.uint8)

        for obj in json_data["shapes"]:
            label = obj["label"]
            polygon_points = obj["points"]  
            Polygon_points = np.array(polygon_points, np.int32)
            # cv2.drawContours(mask, [Polygon_points], -1, (0,0,255), -1)
            cv2.drawContours(mask, [Polygon_points], -1, 255, -1)
            cv2.fillPoly(mask, [Polygon_points], 255)
            # cv2.imwrite('1.png', mask)
    return mask

def save_visualization(save_path, img):
    if len(img.shape) ==2:
        np.expand_dims(img, -1).repeat(3, axis = -1)
        cv2.imwrite(save_path, img)
    elif len(img.shape) == 3:
        cv2.imwrite(save_path, img)


def main():
    jsonfileFolder = "/dataset/Fish_Delta_Smelt_Annotations/"
    maskfileFolder = jsonfileFolder.replace("Fish_Delta_Smelt_Annotations","Fish_Delta_Smelt_Mask")
    
    for dir in os.listdir(jsonfileFolder):
        # pdb.set_trace()
        if not os.path.exists(os.path.join(maskfileFolder, dir)):
            os.makedirs(os.path.join(maskfileFolder, dir))
        for file in os.listdir(os.path.join(jsonfileFolder, dir)):
            # pdb.set_trace()
            jsonfilePath = os.path.join(jsonfileFolder, dir, file)
            mask = ConvertPolygonToMask(jsonfilePath)
            save_path = os.path.join(maskfileFolder, dir, os.path.basename(jsonfilePath).replace(".json","_mask.png"))

            save_visualization(save_path, mask)
                
        
if __name__ == "__main__":
    main()            
        