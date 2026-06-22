import numpy as np
import logging
from typing import TypedDict
logger = logging.getLogger('BrainTumorDFS.metrics')

class AreaMetrics(TypedDict):
    tumor_pixels: int
    brain_pixels: int
    healthy_pixels: int
    total_pixels: int
    tumor_percentage: float
    healthy_percentage: float

class GeometricMetrics(TypedDict):
    centroid_row: int
    centroid_col: int
    bbox_x: int
    bbox_y: int
    bbox_w: int
    bbox_h: int
    aspect_ratio: float
    circularity: float
    relative_position: str

class AllMetrics(TypedDict):
    area: AreaMetrics
    geometry: GeometricMetrics

def compute_area_metrics(tumor_pixels: list[tuple[int, int]], brain_mask: np.ndarray) -> AreaMetrics:
    tumor_count = len(tumor_pixels)
    brain_count = int(np.count_nonzero(brain_mask))
    total = brain_mask.size
    healthy = max(0, brain_count - tumor_count)
    tumor_pct = tumor_count / brain_count * 100 if brain_count > 0 else 0.0
    healthy_pct = 100.0 - tumor_pct
    return AreaMetrics(tumor_pixels=tumor_count, brain_pixels=brain_count, healthy_pixels=healthy, total_pixels=total, tumor_percentage=round(tumor_pct, 2), healthy_percentage=round(max(0.0, healthy_pct), 2))

def compute_centroid(pixels: list[tuple[int, int]]) -> tuple[int, int]:
    if not pixels:
        return (0, 0)
    rows = [p[0] for p in pixels]
    cols = [p[1] for p in pixels]
    return (int(np.mean(rows)), int(np.mean(cols)))

def compute_circularity(pixels: list[tuple[int, int]], bbox_w: int, bbox_h: int) -> float:
    if not pixels or bbox_w == 0 or bbox_h == 0:
        return 0.0
    area = len(pixels)
    a = bbox_w / 2
    b = bbox_h / 2
    h = (a - b) ** 2 / (a + b) ** 2
    perimeter = np.pi * (a + b) * (1 + 3 * h / (10 + np.sqrt(4 - 3 * h)))
    if perimeter == 0:
        return 0.0
    circularity = 4 * np.pi * area / perimeter ** 2
    return round(min(1.0, circularity), 3)

def compute_relative_position(centroid_row: int, centroid_col: int, img_shape: tuple[int, int], border_fraction: float=0.3) -> str:
    rows, cols = img_shape
    is_peripheral = centroid_col < cols * border_fraction or centroid_col > cols * (1 - border_fraction) or centroid_row < rows * border_fraction or (centroid_row > rows * (1 - border_fraction))
    return 'Peripheral' if is_peripheral else 'Central'

def compute_geometric_metrics(tumor_pixels: list[tuple[int, int]], bounding_box: dict | None, img_shape: tuple[int, int]) -> GeometricMetrics:
    if not tumor_pixels or bounding_box is None:
        return GeometricMetrics(centroid_row=0, centroid_col=0, bbox_x=0, bbox_y=0, bbox_w=0, bbox_h=0, aspect_ratio=0.0, circularity=0.0, relative_position='N/A')
    cr, cc = compute_centroid(tumor_pixels)
    bx = bounding_box['x']
    by = bounding_box['y']
    bw = bounding_box['w']
    bh = bounding_box['h']
    aspect = round(bw / bh, 3) if bh > 0 else 0.0
    circularity = compute_circularity(tumor_pixels, bw, bh)
    position = compute_relative_position(cr, cc, img_shape)
    return GeometricMetrics(centroid_row=cr, centroid_col=cc, bbox_x=bx, bbox_y=by, bbox_w=bw, bbox_h=bh, aspect_ratio=aspect, circularity=circularity, relative_position=position)

def compute_all_metrics(tumor_pixels: list[tuple[int, int]], brain_mask: np.ndarray, bounding_box: dict | None) -> AllMetrics:
    area = compute_area_metrics(tumor_pixels, brain_mask)
    geometry = compute_geometric_metrics(tumor_pixels, bounding_box, brain_mask.shape)
    logger.info('Metrics: tumor=%.2f%% (%d px) | centroid=(%d,%d) | position=%s', area['tumor_percentage'], area['tumor_pixels'], geometry['centroid_row'], geometry['centroid_col'], geometry['relative_position'])
    return AllMetrics(area=area, geometry=geometry)