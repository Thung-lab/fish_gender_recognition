from transformers import ViTModel, ViTFeatureExtractor
import torch
from PIL import Image
import requests
from io import BytesIO


# Load a pre-trained ViT model and feature extractor
model = ViTModel.from_pretrained("google/vit-base-patch16-224-in21k")
feature_extractor = ViTFeatureExtractor.from_pretrained("google/vit-base-patch16-224-in21k")

# Load and preprocess an example image
url = "https://www.w3schools.com/w3images/fjords.jpg"  
# image = Image.open(requests.get(url, stream=True).raw)

response = requests.get(url)
# Ensure the response status is OK (200)
if response.status_code == 200:
    image = Image.open(BytesIO(response.content))
    image.show()
else:
    print("Failed to retrieve the image:", response.status_code)

# Preprocess the image
inputs = feature_extractor(images=image, return_tensors="pt")

# Extract features from the image
with torch.no_grad():
    outputs = model(**inputs)
    features = outputs.last_hidden_state  # You can also use pooler_output for pooled features

# Print feature shape
print("Feature shape:", features.shape)
