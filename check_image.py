import cv2
import numpy as np
from pathlib import Path

# Paths
img_path = Path("dataset/normal/brain_normal_01.jpg")
if not img_path.exists():
    print("Run generate_test_image.py first.")
    exit(1)

# Preprocessing steps
img = cv2.imread(str(img_path))
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
resized = cv2.resize(gray, (512, 512), interpolation=cv2.INTER_AREA)
blurred = cv2.GaussianBlur(resized, (5, 5), 0)
clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
equalized = clahe.apply(blurred)

# Otsu's thresholding
thresh_val, binary = cv2.threshold(equalized, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
print(f"Otsu's Threshold value on equalized image: {thresh_val}")

# Let's count white pixels
total_pixels = binary.size
white_pixels = np.sum(binary == 255)
print(f"Total pixels: {total_pixels}, White pixels: {white_pixels} ({white_pixels/total_pixels*100:.2f}%)")

# Let's see brain mask
contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
largest = max(contours, key=cv2.contourArea)
brain_mask = np.zeros_like(binary)
cv2.drawContours(brain_mask, [largest], -1, 255, thickness=cv2.FILLED)
brain_pixels = np.sum(brain_mask == 255)
print(f"Brain mask pixels: {brain_pixels} ({brain_pixels/total_pixels*100:.2f}%)")

# Let's see what happens inside the brain mask
brain_only_gray = cv2.bitwise_and(equalized, equalized, mask=brain_mask)
non_zero_brain_vals = brain_only_gray[brain_mask == 255]
print(f"Brain intensity min: {non_zero_brain_vals.min()}, max: {non_zero_brain_vals.max()}, mean: {non_zero_brain_vals.mean():.2f}, std: {non_zero_brain_vals.std():.2f}")

# What if we apply Otsu's only on the non-zero pixels inside the brain mask?
for test_img_path in [
    "dataset/normal/brain_normal_01.jpg",
    "dataset/tumor/brain_sample_02.jpg",
    "dataset/tumor/brain_sample_01.jpg"
]:
    t_img = cv2.imread(test_img_path)
    t_gray = cv2.cvtColor(t_img, cv2.COLOR_BGR2GRAY)
    t_resized = cv2.resize(t_gray, (512, 512), interpolation=cv2.INTER_AREA)
    t_blurred = cv2.GaussianBlur(t_resized, (5, 5), 0)
    t_equalized = clahe.apply(t_blurred)
    
    # Brain mask
    _, t_bin = cv2.threshold(t_equalized, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    t_contours, _ = cv2.findContours(t_bin, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    t_largest = max(t_contours, key=cv2.contourArea)
    t_brain_mask = np.zeros_like(t_bin)
    cv2.drawContours(t_brain_mask, [t_largest], -1, 255, thickness=cv2.FILLED)
    
    # Extract brain pixels only
    brain_pixels = t_equalized[t_brain_mask == 255]
    
    # Compute adaptive threshold
    thresh = int(brain_pixels.mean() + 2.0 * brain_pixels.std())
    thresh = max(150, thresh)
    
    # Segment using adaptive threshold
    _, t_tumor_bin = cv2.threshold(t_equalized, thresh, 255, cv2.THRESH_BINARY)
    t_tumor_bin = cv2.bitwise_and(t_tumor_bin, t_tumor_bin, mask=t_brain_mask)
    
    # Erode like the actual pipeline does
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    eroded = cv2.erode(t_tumor_bin, kernel, iterations=1)
    
    # Find components (using the same DFS logic)
    # We can use cv2.connectedComponentsWithStats to quickly simulate find_all_components
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(eroded, connectivity=4)
    
    # stats contains [left, top, width, height, area]
    # label 0 is the background
    component_sizes = [stats[i, cv2.CC_STAT_AREA] for i in range(1, num_labels)]
    valid_sizes = [size for size in component_sizes if size >= 50]
    
    print(f"\nImage: {test_img_path}")
    print(f"  Adaptive Threshold (mean + 2.0*std): {thresh}")
    print(f"  Total component count (any size): {len(component_sizes)}")
    print(f"  Component sizes: {component_sizes}")
    print(f"  Components >= 50 pixels: {valid_sizes}")



