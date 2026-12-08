import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from lang_sam import LangSAM
import cv2 
from lang_sam.utils import draw_image, generate_labelme_json
import time
import os
import json

import pdb



def segment_LangSAM(input_txt_path, text_prompt:str):
    # Initialize the LangSAM model
    model = LangSAM()

    json_list = []

    # Load the input image
    with open (input_txt_path) as f:
        img_paths = f.readlines()
        
        for img_path in img_paths:

            start_time = time.time()
            img_path = img_path.strip()
            image_pil = Image.open(img_path).convert("RGB")

            # Text prompt for SAM
            text_prompt = text_prompt

            # Run prediction
            pdb.set_trace()
            results = model.predict([image_pil], [text_prompt])
            print(results)
            end_time = time.time()
            process_time = end_time - start_time
            print(f"process_time:{process_time}")

            # draw_image
            results = results[0]
            image_array = np.asarray(image_pil)
            output_image = draw_image(
            image_array,
            results["masks"],
            results["boxes"],
            results["scores"],
            results["labels"],
                )
            
            # save images
            output_image = Image.fromarray(np.uint8(output_image)).convert("RGB")
            save_img_path =  img_path.replace("Fish_Delta_Smelt","Fish_Delta_Smelt_lang_sam")
            if not os.path.exists(os.path.dirname(save_img_path)):
                os.makedirs(os.path.dirname(save_img_path))
            output_image.save(save_img_path)
            print(f"save_img_path:{save_img_path}")

            # generate json file
            image_size = image_array.shape
            labels = text_prompt

            json_dict = generate_labelme_json(results["masks"], labels, image_size, image_path=img_path)
            json_list.append(json_dict)
            
        
    # json_save_path = input_txt_path.replace("txt","json")
    json_save_path = "output.json"
    with open(json_save_path, "w") as json_file:
        json_string = json.dumps(json_list)
        json.dump(json_string, json_file, indent=4)


if __name__== "__main__":
    input_txt_path = "/workspace/data/txt_path_phase1/data_phase1.txt"

    text_prompt = "fish"
    segment_LangSAM(input_txt_path, text_prompt)

