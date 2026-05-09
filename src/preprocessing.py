import cv2
import numpy as np

def load_and_clean(image_path):
    # Load image in grayscale
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"Could not find image at {image_path}")

    # Resize for faster DFS processing (keeping it manageable)
    img = cv2.resize(img, (256, 256))

    # Apply Gaussian Blur to remove 'salt and pepper' noise
    blurred = cv2.GaussianBlur(img, (5, 5), 0)
    
    return blurred