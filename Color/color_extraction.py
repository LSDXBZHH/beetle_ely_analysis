import os
import pandas as pd
import numpy as np
from skimage import io, color

# Predefined list of expected color categories
COLORS = [
    "Red", "Purple", "Blue", "Green",
    "Yellow", "Rufous", "Brown_Dark",
    "Brown_Light", "Grey_Dark", "Grey_Light",
    "Black", "White"
]

def classify_color(l, a, b):
    """Classify a pixel in CIELAB space"""
    if 50 <= a <= 100 and 0 <= b <= 100:
        return "Red"
    elif 17 <= a <= 100 and -100 <= b <= 0:
        return "Purple"
    elif -100 <= a <= 17 and -100 <= b <= -17:
        return "Blue"
    elif -100 <= a <= -17 and -17 <= b <= 100:
        return "Green"
    elif -17 <= a <= 17 and 17 <= b <= 100 and 75 <= l <= 100:
        return "Yellow"
    elif 17 <= a <= 50 and 0 <= b <= 100:
        return "Rufous"
    elif -17 <= a <= 17 and 17 <= b <= 100 and 0 <= l <= 50:
        return "Brown_Dark"
    elif -17 <= a <= 17 and 17 <= b <= 100 and 50 <= l <= 75:
        return "Brown_Light"
    elif -17 <= a <= 17 and -17 <= b <= 17 and 25 <= l <= 50:
        return "Grey_Dark"
    elif -17 <= a <= 17 and -17 <= b <= 17 and 50 <= l <= 75:
        return "Grey_Light"
    elif -17 <= a <= 17 and -17 <= b <= 17 and 0 <= l <= 25:
        return "Black"
    elif -17 <= a <= 17 and -17 <= b <= 17 and 75 <= l <= 100:
        return "White"
    else:
        return "Other"  # Fallback for unclassified colors (optional but safer)


def process_image(image_path, folder_name):
    """
    Process a single image to count non-white background pixels by color category.
    
    Args:
        image_path (str): Path to the input image.
        folder_name (str): Name of the parent folder (used as metadata).
    
    Returns:
        pd.DataFrame: A single-row DataFrame with color counts and metadata.
    """
    image_name = os.path.basename(image_path)
    image = io.imread(image_path)

    # Convert to grayscale and create a binary mask for non-white regions
    gray_image = color.rgb2gray(image)
    threshold = 0.95  # Treat pixels brighter than this as "white background"
    binary_image = gray_image > threshold
    mask = ~binary_image  # Invert: True where pixel is NOT white

    # Extract non-white pixels
    non_white_pixels = image[mask]
    if non_white_pixels.size == 0:
        # Handle edge case: entirely white image
        color_labels = []
    else:
        # Convert to Lab color space
        lab_pixels = color.rgb2lab(non_white_pixels)
        # Classify each pixel
        color_labels = [classify_color(l, a, b) for l, a, b in lab_pixels]

    # Count occurrences of each known color
    color_counts = pd.Series(color_labels).value_counts()

    # Extract family from filename (assumes format like "FamilyName_...")
    family = image_name.split('_')[0]

    # Initialize result dictionary with zeros for all expected colors
    data = {
        'Image_Name': image_name,
        'Family': family,
        'folder_name': folder_name,
        **{color: 0 for color in COLORS}
    }

    # Update with actual counts (ignore "Other" if present)
    for color_name, count in color_counts.items():
        if color_name in data:
            data[color_name] = count

    return pd.DataFrame([data])


# Placeholder paths – replace with actual paths when running
base_input_folder = '/path/to/input/images/'
output_base_path = '/path/to/output/csv/'

# Ensure output directory exists
os.makedirs(output_base_path, exist_ok=True)

# List all subdirectories in the input base folder
subfolders = [
    f for f in os.listdir(base_input_folder)
    if os.path.isdir(os.path.join(base_input_folder, f))
]

# Supported image extensions
IMAGE_EXTENSIONS = {'.jpg', '.jpeg', '.png'}

# Process each subfolder
for subfolder in subfolders:
    input_folder = os.path.join(base_input_folder, subfolder)
    output_path = os.path.join(output_base_path, f'{subfolder}.csv')

    # Collect image paths with valid extensions
    image_paths = [
        os.path.join(input_folder, filename)
        for filename in os.listdir(input_folder)
        if os.path.splitext(filename)[1].lower() in IMAGE_EXTENSIONS
    ]

    # Process all images in the current folder
    dfs = []
    for path in image_paths:
        folder_name = os.path.basename(os.path.dirname(path))
        dfs.append(process_image(path, folder_name))

    # Combine results
    combined_df = pd.concat(dfs, ignore_index=True) if dfs else pd.DataFrame(columns=['Image_Name', 'Family', 'folder_name'] + COLORS)

    # Ensure all color columns exist (in case no image contained certain colors)
    for color in COLORS:
        if color not in combined_df.columns:
            combined_df[color] = 0

    # Save to CSV
    combined_df.to_csv(output_path, index=False)
    print(f"Processing complete for {subfolder}. Results saved to: {output_path}")