import cv2
import numpy as np
from preprocessing import load_and_clean
from dfs_segmentation import perform_dfs
import matplotlib.pyplot as plt

def main():
    # 1. Setup paths
    image_path = 'dataset/tumor/brain_sample.jpg' 
    
    # 2. Preprocess
    print("Pre-processing image...")
    img = load_and_clean(image_path)

    # ---------------------------------------------------------
    # 3. NEW & IMPROVED Seed Point Selection 
    # ---------------------------------------------------------
    # Create a mask to ignore the outer 20% (skull/noise)
    h, w = img.shape
    border = int(h * 0.2)
    roi = img[border:-border, border:-border]
    
    # Find the brightest spot only within the inner region
    _, _, _, max_loc = cv2.minMaxLoc(roi)
    
    # Adjust the coordinates back to the full image scale
    seed = (max_loc[1] + border, max_loc[0] + border)
    # ---------------------------------------------------------

    # 4. Run DFS
    print(f"Starting DFS segmentation at seed {seed}...")
    pixels, mask = perform_dfs(img, seed, threshold=160)

    # 5. Visualize and Save
    plt.figure(figsize=(10, 5))
    plt.subplot(1, 2, 1)
    plt.title("Original (Grayscale)")
    plt.imshow(img, cmap='gray')
    
    plt.subplot(1, 2, 2)
    plt.title("DFS Segmentation Result")
    plt.imshow(mask, cmap='jet')
    
    plt.savefig('outputs/segmented/result.png')
    print("Success! Result saved to outputs/segmented/result.png")
    plt.show()

if __name__ == "__main__":
    main()