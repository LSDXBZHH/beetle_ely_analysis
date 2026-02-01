import os
import numpy as np
import cv2
from mmseg.apis import init_model, inference_model

# Use generic placeholder paths
config_file = './config.py'
checkpoint_file = './checkpoint.pth'
device = 'cuda:0'

model = init_model(config_file, checkpoint_file, device=device)

image_folder = '/path/to/input/images/'
mask_folder = '/path/to/output/masks/'

os.makedirs(mask_folder, exist_ok=True)

for filename in os.listdir(image_folder):
    if not filename.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tiff')):
        continue  # Skip non-image files

    img_path = os.path.join(image_folder, filename)
    img_rgb = cv2.imread(img_path)
    
    if img_rgb is None:
        continue  # Skip unreadable files

    result = inference_model(model, img_rgb)
    pred_mask = result.pred_sem_seg.data[0].cpu().numpy()

    mask_name = os.path.splitext(filename)[0] + '.png'
    mask_path = os.path.join(mask_folder, mask_name)
    
    cv2.imwrite(mask_path, pred_mask.astype(np.uint8))