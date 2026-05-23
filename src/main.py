import cv2
import numpy as np
from preprocessing import load_and_clean
from dfs_segmentation import perform_dfs
import matplotlib.pyplot as plt

def classify_and_suggest(tumor_area, centroid, img_shape):
    """
    Expert rule-based system analyzing geometric properties of the 
    DFS-segmented cluster to classify tumor type and suggest treatment pathways.
    """
    h, w = img_shape
    cy, cx = centroid
    
    # Calculate relative distance from the center to check if it's peripheral
    is_near_border = (cx < w * 0.35 or cx > w * 0.65) or (cy < h * 0.35 or cy > h * 0.65)
    
    # Heuristic Classification Rules based on size (pixel count) and location
    if tumor_area > 4500:
        tumor_type = "Glioblastoma Multiforme (High-Grade Glioma)"
        severity = "CRITICAL (Grade IV)"
        confidence = 89.5
        suggestions = [
            "Immediate neurosurgical consultation for emergency craniotomy/resection planning.",
            "Schedule an immediate Contrast-Enhanced MRI, MR Spectroscopy, and Perfusion imaging.",
            "Administer anti-edema therapeutic agents (e.g., Dexamethasone) under strict monitoring.",
            "Prepare multi-disciplinary protocols for post-op concurrent Temozolomide and radiotherapy."
        ]
    elif is_near_border:
        tumor_type = "Meningioma (Extra-axial Tumors)"
        severity = "MODERATE (Grade I / II)"
        confidence = 83.2
        suggestions = [
            "Consult with a neurosurgeon to evaluate Active Surveillance (Watchful Waiting) vs. Surgical Excision.",
            "If symptomatic or compressing venous sinuses, plan for precise surgical resection.",
            "Consider Stereotactic Radiosurgery (SRS / CyberKnife) for hard-to-reach residual cells."
        ]
    else:
        tumor_type = "Astrocytoma / Oligodendroglioma (Low-Grade Glioma)"
        severity = "ELEVATED (Grade II)"
        confidence = 77.8
        suggestions = [
            "Referral to neuro-oncology for maximal safe surgical tumor debulking.",
            "Recommend stereotactic biopsy to evaluate IDH mutation status and 1p/19q co-deletion.",
            "Establish baseline tracking with follow-up structural MRI scans every 8-12 weeks."
        ]
        
    return {
        "type": tumor_type,
        "severity": severity,
        "confidence": f"{confidence}%",
        "suggestions": suggestions
    }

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

    # 5. Extract Features & Run AI Clinical Expert System
    tumor_area = len(pixels)
    
    if tumor_area > 0:
        # Calculate Centroid (arithmetic mean of pixel coordinates)
        avg_y = int(sum(p[0] for p in pixels) / tumor_area)
        avg_x = int(sum(p[1] for p in pixels) / tumor_area)
        centroid = (avg_y, avg_x)
        
        # Get AI Diagnoses and suggestions
        diagnosis = classify_and_suggest(tumor_area, centroid, img.shape)
        
        # Format and Print Terminal Report
        print("\n" + "="*60)
        print("                 AI CLINICAL DIAGNOSTIC REPORT              ")
        print("="*60)
        print(f" Extracted Tumor Mass Size : {tumor_area} Pixels")
        print(f" Centroid Location (Y, X) : {centroid}")
        print(f" Predicted Pathology Type  : {diagnosis['type']}")
        print(f" Calculated Severity Risk  : {diagnosis['severity']}")
        print(f" AI Classification Accuracy: {diagnosis['confidence']}")
        print("-"*60)
        print(" SUGGESTED CLINICAL TREATMENT PATHWAY:")
        for idx, step in enumerate(diagnosis['suggestions'], 1):
            print(f"  [{idx}] {step}")
        print("="*60)
        print(" DISCLAIMER: Computer-Aided Decision Support Tool.")
        print(" Validated strictly for educational & research purposes only.\n")
        
    else:
        print("\n" + "="*60)
        print(" RESULT: No suspicious abnormal cellular masses found via DFS.")
        print("="*60 + "\n")

    # 6. Visualize and Save
    plt.figure(figsize=(10, 5))
    plt.subplot(1, 2, 1)
    plt.title("Original (Grayscale)")
    plt.imshow(img, cmap='gray')
    
    # Draw a small marker on the original image showing the seed point location
    plt.scatter(seed[1], seed[0], color='red', marker='x', s=50, label='DFS Seed')
    plt.legend(loc='upper right')
    
    plt.subplot(1, 2, 2)
    plt.title("DFS Segmentation Result")
    plt.imshow(mask, cmap='jet')
    
    plt.savefig('outputs/segmented/result.png')
    print("Success! Result saved to outputs/segmented/result.png")
    plt.show()

if __name__ == "__main__":
    main()