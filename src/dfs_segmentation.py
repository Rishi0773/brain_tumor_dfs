import cv2
import numpy as np
import logging
from typing import TypedDict

logger = logging.getLogger('BrainTumorDFS.segmentation')

DIRECTIONS_4 = [(-1, 0), (1, 0), (0, -1), (0, 1)]
DIRECTIONS_8 = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]

# ── Size gates (fraction of brain area) ──────────────────────────────────────
MIN_COMPONENT_FRACTION = 0.002   # 0.2%  — ignore noise specks
MAX_COMPONENT_FRACTION = 0.15    # 15%   — ignore whole-brain over-segmentation

# ── Adaptive threshold multiplier ────────────────────────────────────────────
# 1.8σ above mean captures true hyper-intense lesions while keeping normal
# brain (which has a lower max brightness cap) below the gate.
THRESHOLD_MULTIPLIER = 1.8


class BoundingBox(TypedDict):
    x: int
    y: int
    w: int
    h: int


class ComponentInfo(TypedDict):
    """Per-component feature record used for candidate scoring."""
    pixels: list[tuple[int, int]]
    area: int
    area_fraction: float       # fraction of brain area
    mean_intensity: float      # mean CLAHE-equalised intensity
    border_contact: float      # fraction of bounding-box perimeter touching image edge
    centroid_row: int
    centroid_col: int
    interiority: float         # 0=on image edge, 1=perfectly centred


class SegmentationResult(TypedDict):
    tumor_pixels: list[tuple[int, int]]
    tumor_mask: np.ndarray
    highlighted: np.ndarray
    bounding_box: BoundingBox | None
    all_components: list[list[tuple[int, int]]]
    num_components: int
    largest_component_index: int


# ─────────────────────────────────────────────────────────────────────────────
# Core DFS primitives
# ─────────────────────────────────────────────────────────────────────────────

def perform_dfs(
    binary_img: np.ndarray,
    seed: tuple[int, int],
    visited: np.ndarray,
    directions: list[tuple[int, int]] = DIRECTIONS_4,
) -> list[tuple[int, int]]:
    rows, cols = binary_img.shape
    component: list[tuple[int, int]] = []
    stack: list[tuple[int, int]] = [seed]
    while stack:
        r, c = stack.pop()
        if r < 0 or r >= rows or c < 0 or c >= cols:
            continue
        if visited[r, c] or binary_img[r, c] == 0:
            continue
        visited[r, c] = True
        component.append((r, c))
        for dr, dc in directions:
            nr, nc = r + dr, c + dc
            if 0 <= nr < rows and 0 <= nc < cols and not visited[nr, nc]:
                stack.append((nr, nc))
    return component


def find_all_components(
    binary_img: np.ndarray,
    min_component_size: int = 50,
) -> list[list[tuple[int, int]]]:
    rows, cols = binary_img.shape
    visited = np.zeros((rows, cols), dtype=bool)
    components: list[list[tuple[int, int]]] = []
    for r in range(rows):
        for c in range(cols):
            if binary_img[r, c] > 0 and not visited[r, c]:
                comp = perform_dfs(binary_img, (r, c), visited)
                if len(comp) >= min_component_size:
                    components.append(comp)
    logger.debug('DFS found %d components (min size: %d)', len(components), min_component_size)
    return components


def find_largest_component(
    components: list[list[tuple[int, int]]],
) -> tuple[int, list[tuple[int, int]]]:
    if not components:
        return (-1, [])
    idx = max(range(len(components)), key=lambda i: len(components[i]))
    return (idx, components[idx])


def get_bounding_box(pixels: list[tuple[int, int]]) -> BoundingBox | None:
    if not pixels:
        return None
    rows_arr = [p[0] for p in pixels]
    cols_arr = [p[1] for p in pixels]
    min_r, max_r = min(rows_arr), max(rows_arr)
    min_c, max_c = min(cols_arr), max(cols_arr)
    return BoundingBox(x=min_c, y=min_r, w=max_c - min_c + 1, h=max_r - min_r + 1)


def build_tumor_mask(
    shape: tuple[int, int],
    tumor_pixels: list[tuple[int, int]],
) -> np.ndarray:
    mask = np.zeros(shape, dtype=np.uint8)
    for r, c in tumor_pixels:
        mask[r, c] = 255
    return mask


def build_highlighted_overlay(
    gray_img: np.ndarray,
    tumor_pixels: list[tuple[int, int]],
    bounding_box: BoundingBox | None = None,
    alpha: float = 0.55,
) -> np.ndarray:
    overlay_base = cv2.cvtColor(gray_img, cv2.COLOR_GRAY2BGR)
    highlight = overlay_base.copy()
    for r, c in tumor_pixels:
        highlight[r, c] = (0, 0, 220)
    result = cv2.addWeighted(overlay_base, 1 - alpha, highlight, alpha, 0)
    if bounding_box:
        x, y, w, h = (
            bounding_box['x'],
            bounding_box['y'],
            bounding_box['w'],
            bounding_box['h'],
        )
        cv2.rectangle(result, (x, y), (x + w, y + h), (0, 255, 0), 2)
        cv2.putText(
            result,
            'Suspicious Region',
            (x, max(y - 8, 12)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 0),
            1,
            cv2.LINE_AA,
        )
    return result


# ─────────────────────────────────────────────────────────────────────────────
# Suspicious-region binary generation
# ─────────────────────────────────────────────────────────────────────────────

def _build_suspicious_binary(
    equalized_gray: np.ndarray,
    brain_mask: np.ndarray,
) -> np.ndarray:
    """
    Produce a binary image of hyper-intense regions within the brain.

    Strategy
    --------
    1.  Compute mean + std of brain-interior pixel intensities.
    2.  Threshold at mean + THRESHOLD_MULTIPLIER * std (1.8σ by default).
        This captures genuinely bright lesions without flagging uniform
        normal tissue.
    3.  Apply morphological CLOSE (to bridge small intra-lesion gaps) then
        OPEN with a tiny kernel (to remove isolated noise specks).
    4.  Restrict result strictly to brain mask.
    """
    brain_only = cv2.bitwise_and(equalized_gray, equalized_gray, mask=brain_mask)
    brain_pixel_vals = equalized_gray[brain_mask > 0]

    if len(brain_pixel_vals) == 0:
        return np.zeros_like(equalized_gray)

    mean_val = float(np.mean(brain_pixel_vals))
    std_val  = float(np.std(brain_pixel_vals))
    threshold = min(mean_val + THRESHOLD_MULTIPLIER * std_val, 250.0)

    logger.debug(
        'Adaptive threshold: mean=%.1f  std=%.1f  mult=%.1f  -> %.1f',
        mean_val, std_val, THRESHOLD_MULTIPLIER, threshold,
    )

    _, suspicious = cv2.threshold(brain_only, threshold, 255, cv2.THRESH_BINARY)

    # CLOSE first: fills small holes and bridges narrow gaps inside a lesion.
    # This preserves large continuous tumor blobs that would otherwise be
    # fragmented by a leading erosion step.
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    suspicious = cv2.morphologyEx(suspicious, cv2.MORPH_CLOSE, k_close, iterations=1)

    # OPEN second (small kernel): removes isolated noise specks that survived.
    k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    suspicious = cv2.morphologyEx(suspicious, cv2.MORPH_OPEN, k_open, iterations=1)

    # Confine to brain interior
    suspicious = cv2.bitwise_and(suspicious, suspicious, mask=brain_mask)
    return suspicious


# ─────────────────────────────────────────────────────────────────────────────
# Per-component feature extraction and scoring
# ─────────────────────────────────────────────────────────────────────────────

def _compute_border_contact(pixels: list[tuple[int, int]], img_shape: tuple[int, int]) -> float:
    """
    Returns the fraction of the component's bounding-box perimeter pixels
    that lie on the image border (top/bottom/left/right edge rows/cols).
    A value close to 0 means the region is fully interior; 1 means it hugs
    the image edge — typical of scalp/skull artefacts.
    """
    rows_img, cols_img = img_shape
    border_px = sum(
        1 for (r, c) in pixels
        if r == 0 or r == rows_img - 1 or c == 0 or c == cols_img - 1
    )
    return border_px / max(1, len(pixels))


def _compute_interiority(
    centroid_row: int, centroid_col: int, img_shape: tuple[int, int]
) -> float:
    """
    How interior is the centroid?  1.0 = exact centre, 0.0 = on the edge.
    Uses a simple normalised distance to the nearest image border.
    """
    rows, cols = img_shape
    dist_top    = centroid_row
    dist_bottom = rows - 1 - centroid_row
    dist_left   = centroid_col
    dist_right  = cols - 1 - centroid_col
    min_dist = min(dist_top, dist_bottom, dist_left, dist_right)
    max_possible = min(rows, cols) / 2.0
    return float(min_dist / max(1, max_possible))


def _extract_component_info(
    pixels: list[tuple[int, int]],
    equalized_gray: np.ndarray,
    brain_area: int,
    img_shape: tuple[int, int],
) -> ComponentInfo:
    arr = np.array(pixels, dtype=np.int32)
    rows_arr = arr[:, 0]
    cols_arr = arr[:, 1]
    area = len(pixels)
    area_fraction = area / max(1, brain_area)

    intensities = equalized_gray[rows_arr, cols_arr].astype(np.float32)
    mean_intensity = float(np.mean(intensities))

    cr = int(np.mean(rows_arr))
    cc = int(np.mean(cols_arr))

    border_contact = _compute_border_contact(pixels, img_shape)
    interiority    = _compute_interiority(cr, cc, img_shape)

    return ComponentInfo(
        pixels=pixels,
        area=area,
        area_fraction=area_fraction,
        mean_intensity=mean_intensity,
        border_contact=border_contact,
        centroid_row=cr,
        centroid_col=cc,
        interiority=interiority,
    )


def _score_component(info: ComponentInfo, brain_pixel_mean: float) -> float:
    """
    Heuristic lesion score — higher = more suspicious.

    Factors
    -------
    * area_fraction      — larger lesions score higher (dominant factor)
    * mean_intensity     — brighter than average brain tissue is more suspicious
    * interiority        — interior regions more likely to be lesions than scalp
    * border_contact     — penalise components touching image edges (skull/artefact)

    All factors are normalised to [0, 1] before combining.
    """
    # Area factor: map [0, 15%] → [0, 1]
    area_score = min(info['area_fraction'] / MAX_COMPONENT_FRACTION, 1.0)

    # Intensity factor: how much brighter than average brain?  Cap at 50 pts above.
    intensity_excess = max(0.0, info['mean_intensity'] - brain_pixel_mean)
    intensity_score = min(intensity_excess / 50.0, 1.0)

    # Interiority is already in [0, 1]
    interiority_score = info['interiority']

    # Border penalty — heavily penalise edge-touching components
    border_penalty = info['border_contact']  # [0, 1], 1 = fully on edge

    score = (
        0.55 * area_score
        + 0.25 * intensity_score
        + 0.15 * interiority_score
        - 0.20 * border_penalty
    )
    return float(score)


# ─────────────────────────────────────────────────────────────────────────────
# Public entry point
# ─────────────────────────────────────────────────────────────────────────────

def segment_tumor(
    binary_img: np.ndarray,
    equalized_gray: np.ndarray,
    brain_mask: np.ndarray,
    min_component_size: int = 50,
) -> SegmentationResult:
    logger.info('Starting DFS segmentation...')

    # ── Step 1: brain area reference ─────────────────────────────────────────
    brain_area = int(np.count_nonzero(brain_mask))
    if brain_area == 0:
        brain_area = brain_mask.size

    min_px = max(min_component_size, int(MIN_COMPONENT_FRACTION * brain_area))
    max_px = int(MAX_COMPONENT_FRACTION * brain_area)

    brain_pixel_vals = equalized_gray[brain_mask > 0]
    brain_pixel_mean = float(np.mean(brain_pixel_vals)) if len(brain_pixel_vals) > 0 else 128.0

    logger.debug(
        'Brain: area=%d px  mean_intensity=%.1f  gates=[%d, %d] px',
        brain_area, brain_pixel_mean, min_px, max_px,
    )

    # ── Step 2: adaptive suspicious-region binary ─────────────────────────────
    suspicious_binary = _build_suspicious_binary(equalized_gray, brain_mask)

    # ── Step 3: DFS — find all connected components ───────────────────────────
    all_components_raw = find_all_components(
        suspicious_binary, min_component_size=min_component_size
    )

    # ── Step 4: size-gate filtering ───────────────────────────────────────────
    filtered_components: list[list[tuple[int, int]]] = []
    for comp in all_components_raw:
        size = len(comp)
        if size < min_px:
            logger.debug('Rejected (noise): %d px < min %d px', size, min_px)
            continue
        if size > max_px:
            logger.debug(
                'Rejected (normal tissue): %d px > max %d px (%.1f%% brain)',
                size, max_px, size / brain_area * 100,
            )
            continue
        filtered_components.append(comp)

    num_components = len(filtered_components)
    logger.info('Total components found: %d', num_components)

    if num_components == 0:
        logger.info('No suspicious localized regions detected — normal scan.')
        empty_mask = np.zeros(binary_img.shape, dtype=np.uint8)
        highlighted = cv2.cvtColor(equalized_gray, cv2.COLOR_GRAY2BGR)
        return SegmentationResult(
            tumor_pixels=[],
            tumor_mask=empty_mask,
            highlighted=highlighted,
            bounding_box=None,
            all_components=[],
            num_components=0,
            largest_component_index=-1,
        )

    # ── Step 5: extract features and score every candidate ───────────────────
    img_shape = equalized_gray.shape
    infos: list[ComponentInfo] = [
        _extract_component_info(comp, equalized_gray, brain_area, img_shape)
        for comp in filtered_components
    ]

    scores = [_score_component(info, brain_pixel_mean) for info in infos]

    for i, (info, sc) in enumerate(zip(infos, scores)):
        logger.debug(
            'Component %d: area=%d (%.2f%%)  intensity=%.1f  interior=%.2f  border=%.3f  score=%.4f',
            i,
            info['area'],
            info['area_fraction'] * 100,
            info['mean_intensity'],
            info['interiority'],
            info['border_contact'],
            sc,
        )

    # ── Step 6: select the best-scoring (most suspicious) component ──────────
    best_idx = int(np.argmax(scores))
    best_info = infos[best_idx]
    tumor_pixels = best_info['pixels']

    logger.info(
        'Best component: idx=%d  area=%d px (%.2f%%)  score=%.4f',
        best_idx,
        best_info['area'],
        best_info['area_fraction'] * 100,
        scores[best_idx],
    )

    tumor_mask   = build_tumor_mask(binary_img.shape, tumor_pixels)
    bounding_box = get_bounding_box(tumor_pixels)
    highlighted  = build_highlighted_overlay(equalized_gray, tumor_pixels, bounding_box)

    return SegmentationResult(
        tumor_pixels=tumor_pixels,
        tumor_mask=tumor_mask,
        highlighted=highlighted,
        bounding_box=bounding_box,
        all_components=filtered_components,
        num_components=num_components,
        largest_component_index=best_idx,
    )