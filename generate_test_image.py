# generate_test_image.py
import os
import cv2
import numpy as np

# Create the directories if they don't exist
os.makedirs('dataset/tumor', exist_ok=True)

# 1. Create a dark background matrix representing space (256x256)
canvas = np.zeros((256, 256), dtype=np.uint8)

# 2. Draw a smooth oval to simulate a healthy skull/brain boundary (gray)
cv2.ellipse(canvas, (128, 128), (80, 100), 0, 0, 360, 70, -1)
# Add a slightly brighter inner brain matter region
cv2.ellipse(canvas, (128, 128), (75, 95), 0, 0, 360, 110, -1)

# 3. Simulate an affected cell cluster (A bright, high-intensity Tumor)
# We place it away from the edges so your 20% border mask doesn't cut it out
tumor_center = (110, 115) 
cv2.circle(canvas, tumor_center, 22, 225, -1) # High intensity 225 passes threshold

# 4. Add realistic soft edges to the tumor using a minor localized blur
canvas = cv2.GaussianBlur(canvas, (3, 3), 0)

# Save it to your path
output_path = 'dataset/tumor/brain_sample.jpg'
cv2.imwrite(output_path, canvas)
print(f"Generated synthetic test MRI successfully at: {output_path}")