import io
import logging
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from pathlib import Path
from typing import Optional
logger = logging.getLogger('BrainTumorDFS.charts')
COLOR_TUMOR = '#E74C3C'
COLOR_HEALTHY = '#2ECC71'
COLOR_BG = '#1E2A3A'
COLOR_TEXT = '#ECF0F1'
COLOR_ACCENT = '#3498DB'
COLOR_GRID = '#2C3E50'

def _fig_to_bgr(fig: plt.Figure) -> np.ndarray:
    buf = io.BytesIO()
    fig.savefig(buf, format='png', dpi=120, bbox_inches='tight')
    buf.seek(0)
    arr = np.frombuffer(buf.getvalue(), dtype=np.uint8)
    buf.close()
    import cv2
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    return img

def _apply_dark_style(fig: plt.Figure, ax: plt.Axes) -> None:
    fig.patch.set_facecolor(COLOR_BG)
    ax.set_facecolor(COLOR_BG)
    ax.tick_params(colors=COLOR_TEXT)
    ax.xaxis.label.set_color(COLOR_TEXT)
    ax.yaxis.label.set_color(COLOR_TEXT)
    ax.title.set_color(COLOR_TEXT)
    for spine in ax.spines.values():
        spine.set_edgecolor(COLOR_GRID)

def generate_pie_chart(tumor_pct: float, image_name: str='MRI', save_dir: Optional[Path]=None) -> np.ndarray:
    healthy_pct = max(0.0, 100.0 - tumor_pct)
    sizes = [tumor_pct, healthy_pct]
    labels = [f'Tumor\n{tumor_pct:.2f}%', f'Healthy\n{healthy_pct:.2f}%']
    colors = [COLOR_TUMOR, COLOR_HEALTHY]
    explode = (0.05, 0.0)
    fig, ax = plt.subplots(figsize=(5, 4))
    wedges, texts, autotexts = ax.pie(sizes, labels=labels, colors=colors, explode=explode, autopct='%1.1f%%', startangle=90, wedgeprops={'edgecolor': COLOR_BG, 'linewidth': 2}, textprops={'color': COLOR_TEXT, 'fontsize': 10})
    for at in autotexts:
        at.set_color(COLOR_BG)
        at.set_fontweight('bold')
    ax.set_title(f'Brain Area Distribution\n{image_name}', color=COLOR_TEXT, fontsize=11, pad=12)
    fig.patch.set_facecolor(COLOR_BG)
    ax.set_facecolor(COLOR_BG)
    plt.tight_layout()
    if save_dir:
        save_path = Path(save_dir) / f"pie_{image_name.replace(' ', '_')}.png"
        fig.savefig(str(save_path), dpi=120, bbox_inches='tight', facecolor=COLOR_BG)
        logger.info('Pie chart saved: %s', save_path)
    img_bgr = _fig_to_bgr(fig)
    plt.close(fig)
    return img_bgr

def generate_bar_chart(results: list[dict], save_dir: Optional[Path]=None) -> np.ndarray:
    if not results:
        logger.warning('No results to plot in bar chart.')
        return np.zeros((300, 500, 3), dtype=np.uint8)
    names = [r.get('image_name', f'Image {i}') for i, r in enumerate(results)]
    pcts = [r.get('tumor_percentage', 0.0) for r in results]
    names = [n[:20] + '…' if len(n) > 20 else n for n in names]
    bar_colors = []
    for p in pcts:
        if p < 5:
            bar_colors.append(COLOR_HEALTHY)
        elif p < 15:
            bar_colors.append('#F39C12')
        else:
            bar_colors.append(COLOR_TUMOR)
    fig_h = max(4, len(names) * 0.5 + 2)
    fig, ax = plt.subplots(figsize=(8, fig_h))
    _apply_dark_style(fig, ax)
    bars = ax.barh(names, pcts, color=bar_colors, edgecolor=COLOR_BG, height=0.6)
    for bar, pct in zip(bars, pcts):
        ax.text(bar.get_width() + 0.3, bar.get_y() + bar.get_height() / 2, f'{pct:.1f}%', va='center', ha='left', color=COLOR_TEXT, fontsize=9)
    ax.axvline(x=5, color='#F39C12', linestyle='--', linewidth=1, alpha=0.7, label='Low/Medium (5%)')
    ax.axvline(x=15, color=COLOR_TUMOR, linestyle='--', linewidth=1, alpha=0.7, label='Medium/High (15%)')
    ax.set_xlabel('Tumor Percentage (%)', color=COLOR_TEXT)
    ax.set_title('Tumor % — Batch Comparison', color=COLOR_TEXT, fontsize=13, pad=10)
    ax.set_xlim(0, max(max(pcts) + 5, 25))
    ax.grid(axis='x', color=COLOR_GRID, alpha=0.5, linestyle=':')
    ax.legend(loc='lower right', facecolor=COLOR_BG, labelcolor=COLOR_TEXT, fontsize=8)
    plt.tight_layout()
    if save_dir:
        save_path = Path(save_dir) / 'batch_comparison.png'
        fig.savefig(str(save_path), dpi=120, bbox_inches='tight', facecolor=COLOR_BG)
        logger.info('Bar chart saved: %s', save_path)
    img_bgr = _fig_to_bgr(fig)
    plt.close(fig)
    return img_bgr

def generate_severity_distribution(results: list[dict], save_dir: Optional[Path]=None) -> np.ndarray:
    from collections import Counter
    severities = [r.get('severity', 'Unknown') for r in results]
    counts = Counter(severities)
    labels = list(counts.keys())
    sizes = list(counts.values())
    color_map = {'None': COLOR_HEALTHY, 'Low Risk': '#2ECC71', 'Medium Risk': '#F39C12', 'High Risk': COLOR_TUMOR, 'Unknown': '#95A5A6'}
    colors = [color_map.get(l, COLOR_ACCENT) for l in labels]
    fig, ax = plt.subplots(figsize=(5, 4))
    wedges, texts, autotexts = ax.pie(sizes, labels=labels, colors=colors, autopct='%1.0f%%', startangle=90, wedgeprops={'edgecolor': COLOR_BG, 'linewidth': 2, 'width': 0.5}, textprops={'color': COLOR_TEXT, 'fontsize': 10})
    for at in autotexts:
        at.set_color(COLOR_BG)
        at.set_fontweight('bold')
    ax.set_title('Severity Distribution', color=COLOR_TEXT, fontsize=11, pad=12)
    fig.patch.set_facecolor(COLOR_BG)
    plt.tight_layout()
    if save_dir:
        save_path = Path(save_dir) / 'severity_distribution.png'
        fig.savefig(str(save_path), dpi=120, bbox_inches='tight', facecolor=COLOR_BG)
        logger.info('Severity chart saved: %s', save_path)
    img_bgr = _fig_to_bgr(fig)
    plt.close(fig)
    return img_bgr