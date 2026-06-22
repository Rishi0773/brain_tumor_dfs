import os
import cv2
import numpy as np
from pathlib import Path
ROOT = Path(__file__).resolve().parent
TUMOR_DIR = ROOT / 'dataset' / 'tumor'
NORMAL_DIR = ROOT / 'dataset' / 'normal'
TUMOR_DIR.mkdir(parents=True, exist_ok=True)
NORMAL_DIR.mkdir(parents=True, exist_ok=True)

def add_noise(img: np.ndarray, intensity: float=0.03) -> np.ndarray:
    noise = np.random.normal(0, intensity * 255, img.shape).astype(np.int16)
    return np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)

def draw_brain(canvas: np.ndarray) -> np.ndarray:
    h, w = canvas.shape[:2]
    cx, cy = (w // 2, h // 2)
    cv2.ellipse(canvas, (cx, cy), (105, 125), 0, 0, 360, 85, -1)
    cv2.ellipse(canvas, (cx, cy), (95, 115), 0, 0, 360, 120, -1)
    cv2.ellipse(canvas, (cx, cy), (80, 100), 0, 0, 360, 105, -1)
    cv2.ellipse(canvas, (cx, cy), (65, 85), 0, 0, 360, 130, -1)
    cv2.ellipse(canvas, (cx - 12, cy - 5), (10, 18), 20, 0, 360, 75, -1)
    cv2.ellipse(canvas, (cx + 12, cy - 5), (10, 18), -20, 0, 360, 75, -1)
    return canvas

def generate_tumor_image_large() -> np.ndarray:
    canvas = np.zeros((256, 256), dtype=np.uint8)
    canvas = draw_brain(canvas)
    tumor_center = (128, 120)
    cv2.circle(canvas, tumor_center, 28, 235, -1)
    cv2.circle(canvas, tumor_center, 32, 190, -1)
    cv2.circle(canvas, tumor_center, 28, 235, -1)
    canvas = cv2.GaussianBlur(canvas, (3, 3), 0)
    canvas = add_noise(canvas)
    return canvas

def generate_tumor_image_small() -> np.ndarray:
    canvas = np.zeros((256, 256), dtype=np.uint8)
    canvas = draw_brain(canvas)
    tumor_center = (60, 100)
    cv2.circle(canvas, tumor_center, 14, 220, -1)
    cv2.circle(canvas, tumor_center, 18, 185, -1)
    cv2.circle(canvas, tumor_center, 14, 220, -1)
    canvas = cv2.GaussianBlur(canvas, (3, 3), 0)
    canvas = add_noise(canvas)
    return canvas

def generate_normal_image() -> np.ndarray:
    canvas = np.zeros((256, 256), dtype=np.uint8)
    canvas = draw_brain(canvas)
    cv2.circle(canvas, (145, 110), 8, 145, -1)
    canvas = cv2.GaussianBlur(canvas, (5, 5), 0)
    canvas = add_noise(canvas, intensity=0.04)
    return canvas

def main():
    print('=' * 50)
    print('  Brain Tumor DFS - Test Image Generator')
    print('=' * 50)
    images = [(generate_tumor_image_large(), TUMOR_DIR / 'brain_sample_01.jpg', 'Large tumor'), (generate_tumor_image_small(), TUMOR_DIR / 'brain_sample_02.jpg', 'Small peripheral tumor'), (generate_normal_image(), NORMAL_DIR / 'brain_normal_01.jpg', 'Normal (no tumor)')]
    for img, path, label in images:
        cv2.imwrite(str(path), img)
        print(f'  [OK]  [{label}] -> {path.relative_to(ROOT)}')
    print('=' * 50)
    print('  Done! Test images ready in dataset/')
    print('=' * 50)
if __name__ == '__main__':
    main()