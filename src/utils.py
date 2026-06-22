import os
import logging
import datetime
import cv2
import numpy as np
from pathlib import Path
from typing import Optional

def get_project_root() -> Path:
    return Path(__file__).resolve().parent.parent

def get_output_dir(sub: str='') -> Path:
    path = get_project_root() / 'outputs' / sub
    path.mkdir(parents=True, exist_ok=True)
    return path

def get_dataset_dir(sub: str='') -> Path:
    path = get_project_root() / 'dataset' / sub
    return path
OUTPUT_SUBDIRS = ['segmented', 'reports', 'comparison', 'charts', 'logs']

def ensure_dirs() -> None:
    root = get_project_root()
    dirs = [root / 'dataset' / 'tumor', root / 'dataset' / 'normal', root / 'docs', root / 'ui' / 'assets']
    for sub in OUTPUT_SUBDIRS:
        dirs.append(root / 'outputs' / sub)
    for d in dirs:
        d.mkdir(parents=True, exist_ok=True)

def timestamp_str(fmt: str='%Y_%m_%d_%H%M%S') -> str:
    return datetime.datetime.now().strftime(fmt)

def readable_timestamp(fmt: str='%Y-%m-%d %H:%M:%S') -> str:
    return datetime.datetime.now().strftime(fmt)

def format_seconds(seconds: float) -> str:
    if seconds < 1.0:
        return f'{seconds * 1000:.1f} ms'
    return f'{seconds:.2f} s'

def save_image(img: np.ndarray, path: str | Path) -> bool:
    try:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(path), img)
        return True
    except Exception as e:
        logging.error(f'[utils] Failed to save image to {path}: {e}')
        return False

def load_image_safe(path: str | Path) -> Optional[np.ndarray]:
    try:
        img = cv2.imread(str(path))
        if img is None:
            raise FileNotFoundError(f'cv2.imread returned None for: {path}')
        return img
    except Exception as e:
        logging.error(f'[utils] Could not load image {path}: {e}')
        return None

def setup_logging() -> logging.Logger:
    log_dir = get_output_dir('logs')
    log_file = log_dir / f"app_{timestamp_str('%Y_%m_%d')}.log"
    logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(name)s — %(message)s', datefmt='%Y-%m-%d %H:%M:%S', handlers=[logging.FileHandler(str(log_file), encoding='utf-8'), logging.StreamHandler()])
    logger = logging.getLogger('BrainTumorDFS')
    logger.info('Logging initialized. Log file: %s', log_file)
    return logger

def is_valid_image_path(path: str | Path) -> bool:
    p = Path(path)
    return p.is_file() and p.suffix.lower() in {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif'}

def get_image_files(folder: str | Path) -> list[Path]:
    folder = Path(folder)
    exts = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif'}
    return sorted([f for f in folder.iterdir() if f.suffix.lower() in exts])

def clamp(value: float, min_val: float, max_val: float) -> float:
    return max(min_val, min(max_val, value))