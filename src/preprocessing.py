import cv2
import numpy as np
import logging
from pathlib import Path
from typing import TypedDict
logger = logging.getLogger('BrainTumorDFS.preprocessing')
TARGET_SIZE: tuple[int, int] = (512, 512)

class PreprocessResult(TypedDict):
    original_bgr: np.ndarray
    original_gray: np.ndarray
    resized: np.ndarray
    blurred: np.ndarray
    equalized: np.ndarray
    binary: np.ndarray
    brain_mask: np.ndarray
    brain_only: np.ndarray

def load_image(path: str | Path) -> np.ndarray:
    img = cv2.imread(str(path))
    if img is None:
        raise FileNotFoundError(f'Cannot load image: {path}')
    logger.debug('Loaded image from %s — shape: %s', path, img.shape)
    return img

def to_grayscale(img: np.ndarray) -> np.ndarray:
    if len(img.shape) == 2:
        return img.copy()
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

def resize_image(img: np.ndarray, size: tuple[int, int]=TARGET_SIZE) -> np.ndarray:
    return cv2.resize(img, size, interpolation=cv2.INTER_AREA)

def apply_gaussian_blur(img: np.ndarray, kernel: tuple[int, int]=(5, 5)) -> np.ndarray:
    return cv2.GaussianBlur(img, kernel, sigmaX=0)

def apply_clahe(img: np.ndarray) -> np.ndarray:
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    return clahe.apply(img)

def apply_otsu_threshold(img: np.ndarray) -> np.ndarray:
    _, binary = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return binary

def get_brain_mask(binary: np.ndarray) -> np.ndarray:
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    mask = np.zeros_like(binary)
    if not contours:
        logger.warning('No contours found — returning empty brain mask.')
        return mask
    largest = max(contours, key=cv2.contourArea)
    cv2.drawContours(mask, [largest], -1, 255, thickness=cv2.FILLED)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    return mask

def apply_brain_mask(gray: np.ndarray, mask: np.ndarray) -> np.ndarray:
    return cv2.bitwise_and(gray, gray, mask=mask)

def preprocess_pipeline(image_path: str | Path) -> PreprocessResult:
    logger.info('Starting preprocessing: %s', image_path)
    original_bgr = load_image(image_path)
    original_gray = to_grayscale(original_bgr)
    resized_bgr = resize_image(original_bgr)
    resized_gray = to_grayscale(resized_bgr)
    blurred = apply_gaussian_blur(resized_gray)
    equalized = apply_clahe(blurred)
    binary = apply_otsu_threshold(equalized)
    brain_mask = get_brain_mask(binary)
    brain_only = apply_brain_mask(equalized, brain_mask)
    logger.info('Preprocessing complete. Image shape: %s', resized_gray.shape)
    return PreprocessResult(original_bgr=original_bgr, original_gray=original_gray, resized=resized_gray, blurred=blurred, equalized=equalized, binary=binary, brain_mask=brain_mask, brain_only=brain_only)