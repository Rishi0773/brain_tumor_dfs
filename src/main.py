import time
import logging
import sys
import os
from pathlib import Path
_SRC_DIR = Path(__file__).resolve().parent
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))
from utils import get_output_dir, get_project_root, timestamp_str, readable_timestamp, format_seconds, get_image_files, is_valid_image_path, save_image
from preprocessing import preprocess_pipeline
from dfs_segmentation import segment_tumor
from metrics import compute_all_metrics
from classifier import run_diagnosis
from charts import generate_pie_chart
from history_manager import HistoryManager
from report_generator import generate_pdf_report, generate_csv_report
logger = logging.getLogger('BrainTumorDFS.main')

def analyze_single(image_path: str | Path) -> dict:
    image_path = Path(image_path)
    if not image_path.exists():
        raise FileNotFoundError(f'Image not found: {image_path}')
    logger.info('=' * 60)
    logger.info('Analyzing: %s', image_path.name)
    t_start = time.perf_counter()
    prep = preprocess_pipeline(image_path)
    seg = segment_tumor(binary_img=prep['binary'], equalized_gray=prep['equalized'], brain_mask=prep['brain_mask'])
    all_metrics = compute_all_metrics(tumor_pixels=seg['tumor_pixels'], brain_mask=prep['brain_mask'], bounding_box=seg['bounding_box'])
    area_m = all_metrics['area']
    geo_m = all_metrics['geometry']
    diagnosis = run_diagnosis(tumor_pct=area_m['tumor_percentage'], position=geo_m['relative_position'], circularity=geo_m['circularity'], num_components=seg['num_components'])
    chart_dir = get_output_dir('charts')
    pie_img = generate_pie_chart(tumor_pct=area_m['tumor_percentage'], image_name=image_path.stem, save_dir=chart_dir)
    t_elapsed = time.perf_counter() - t_start
    logger.info('Analysis complete in %s', format_seconds(t_elapsed))
    import cv2
    orig_resized = cv2.resize(prep['original_bgr'], (512, 512))
    result = {'timestamp': readable_timestamp(), 'image_name': image_path.name, 'image_path': str(image_path), 'tumor_pixels': area_m['tumor_pixels'], 'brain_pixels': area_m['brain_pixels'], 'healthy_pixels': area_m['healthy_pixels'], 'tumor_percentage': area_m['tumor_percentage'], 'healthy_percentage': area_m['healthy_percentage'], 'centroid_row': geo_m['centroid_row'], 'centroid_col': geo_m['centroid_col'], 'position': geo_m['relative_position'], 'circularity': geo_m['circularity'], 'aspect_ratio': geo_m['aspect_ratio'], 'bounding_box': seg['bounding_box'], 'num_components': seg['num_components'], 'tumor_detected': diagnosis['tumor_detected'], 'tumor_type': diagnosis['tumor_type'], 'severity': diagnosis['severity'], 'confidence': diagnosis['confidence'], 'prediction_label': diagnosis['prediction_label'], 'findings': diagnosis['findings'], 'recommendations': diagnosis['recommendations'], 'processing_time_s': round(t_elapsed, 3), 'processing_time_str': format_seconds(t_elapsed), 'original_bgr': orig_resized, 'grayscale': prep['resized'], 'binary': prep['binary'], 'highlighted': seg['highlighted'], 'pie_chart': pie_img}
    return result

def analyze_batch(folder_path: str | Path, progress_callback=None) -> list[dict]:
    folder_path = Path(folder_path)
    image_files = get_image_files(folder_path)
    if not image_files:
        logger.warning('No image files found in: %s', folder_path)
        return []
    logger.info('Batch analysis: %d images in %s', len(image_files), folder_path)
    results: list[dict] = []
    for i, img_path in enumerate(image_files, 1):
        logger.info('[%d/%d] Processing: %s', i, len(image_files), img_path.name)
        try:
            result = analyze_single(img_path)
            results.append(result)
        except Exception as e:
            logger.error('Failed to analyze %s: %s', img_path.name, e)
            results.append({'image_name': img_path.name, 'image_path': str(img_path), 'error': str(e), 'tumor_detected': False, 'tumor_percentage': 0.0, 'severity': 'Error', 'tumor_type': 'Processing Error', 'confidence': 'N/A', 'timestamp': readable_timestamp()})
        if progress_callback:
            try:
                progress_callback(i, len(image_files), img_path.name)
            except Exception:
                pass
    logger.info('Batch complete: %d/%d succeeded.', len([r for r in results if 'error' not in r]), len(image_files))
    return results

def save_results(result: dict, output_dir: Path | None=None) -> dict[str, Path]:
    saved: dict[str, Path] = {}
    stem = Path(result.get('image_name', 'result')).stem
    ts = timestamp_str()
    seg_dir = get_output_dir('segmented')
    seg_path = seg_dir / f'{stem}_segmented_{ts}.png'
    if result.get('highlighted') is not None:
        save_image(result['highlighted'], seg_path)
        saved['segmented'] = seg_path
    comp_dir = get_output_dir('comparison')
    comp_path = comp_dir / f'{stem}_comparison_{ts}.png'
    comp_img = build_comparison_image(result)
    if comp_img is not None:
        save_image(comp_img, comp_path)
        saved['comparison'] = comp_path
    logger.info('Results saved: %s', list(saved.keys()))
    return saved

def build_comparison_image(result: dict):
    import cv2
    import numpy as np
    panels = [result.get('original_bgr'), result.get('grayscale'), result.get('binary'), result.get('highlighted')]
    labels = ['Original MRI', 'Grayscale', 'Binary (Otsu)', 'DFS Segmented']
    if any((p is None for p in panels)):
        logger.warning('Missing panels for comparison image.')
        return None
    processed = []
    for panel, label in zip(panels, labels):
        if len(panel.shape) == 2:
            panel_bgr = cv2.cvtColor(panel, cv2.COLOR_GRAY2BGR)
        else:
            panel_bgr = panel.copy()
        panel_bgr = cv2.resize(panel_bgr, (256, 256))
        cv2.rectangle(panel_bgr, (0, 230), (256, 256), (26, 37, 64), -1)
        cv2.putText(panel_bgr, label, (4, 248), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
        processed.append(panel_bgr)
    top = np.hstack(processed[:2])
    bottom = np.hstack(processed[2:])
    return np.vstack([top, bottom])

def log_to_history(result: dict, history_manager: HistoryManager) -> None:
    history_manager.add_entry(result)
if __name__ == '__main__':
    import sys
    from utils import setup_logging, ensure_dirs
    ensure_dirs()
    setup_logging()
    if len(sys.argv) < 2:
        print('Usage: python main.py <image_path>')
        sys.exit(1)
    img_path = sys.argv[1]
    try:
        result = analyze_single(img_path)
        print('\n' + '=' * 60)
        print('  BRAIN TUMOR DFS - ANALYSIS REPORT')
        print('=' * 60)
        print(f"  Image        : {result['image_name']}")
        print(f"  Prediction   : {result['prediction_label']}")
        print(f"  Type         : {result['tumor_type']}")
        print(f"  Severity     : {result['severity']}")
        print(f"  Tumor Area   : {result['tumor_pixels']:,} px")
        print(f"  Brain Area   : {result['brain_pixels']:,} px")
        print(f"  Tumor %      : {result['tumor_percentage']:.2f}%")
        print(f"  Confidence   : {result['confidence']}")
        print(f"  Processed in : {result['processing_time_str']}")
        print('=' * 60)
        print('\nRecommendations:')
        for i, r in enumerate(result['recommendations'], 1):
            print(f'  [{i}] {r}')
    except Exception as e:
        print(f'Error: {e}')
        sys.exit(1)