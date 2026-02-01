import os
import torch
import numpy as np
from PIL import Image

def extract_features_from_folder(folder_path, model, transform, device):
    """
    Extracts features from all images in a given folder using a pre-trained model.
    
    Args:
        folder_path (str): Path to the directory containing images.
        model: The neural network model with an 'encoder' module that outputs feature vectors.
        transform: A torchvision transform to preprocess input images.
        device: The device (CPU or GPU) on which to run inference.
    
    Returns:
        features (np.ndarray): A 2D array of shape (N, D), where N is the number of images 
                               and D is the dimensionality of the extracted features.
        image_names (list): A list of filenames corresponding to the processed images.
    """
    model.to(device)
    model.eval()  # Set model to evaluation mode

    features = []
    image_names = []  # Store original image filenames

    with torch.no_grad():  # Disable gradient computation for efficiency
        for img_name in os.listdir(folder_path):
            # Construct full image path
            image_path = os.path.join(folder_path, img_name)
            
            # Open and convert image to RGB (in case of grayscale or RGBA)
            image = Image.open(image_path).convert('RGB')
            
            # Apply preprocessing transforms and add batch dimension
            image_tensor = transform(image).unsqueeze(0)
            image_tensor = image_tensor.to(device)
            
            # Forward pass through the encoder to obtain features
            feature = model.encoder(image_tensor)
            
            # Remove batch dimension, move to CPU, and convert to NumPy array
            feature = feature.squeeze().cpu().numpy()
            
            features.append(feature)
            image_names.append(img_name)

    return np.array(features), image_names