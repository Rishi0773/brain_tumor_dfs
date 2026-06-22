import sys
import os
import time
import threading
import queue
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from pathlib import Path
import cv2
import numpy as np
import customtkinter as ctk
from PIL import Image, ImageTk
_ROOT = Path(__file__).resolve().parent.parent
_SRC = _ROOT / 'src'
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))
from utils import get_output_dir, get_project_root, setup_logging, ensure_dirs, readable_timestamp
from history_manager import HistoryManager
from report_generator import generate_pdf_report, generate_csv_report
from charts import generate_bar_chart, generate_severity_distribution
import main as analysis_engine
ctk.set_appearance_mode('dark')
ctk.set_default_color_theme('blue')
APP_TITLE = 'Brain Tumor Detection — DFS Analysis'
APP_W, APP_H = (1280, 780)
C_BG_DARK = '#0F1923'
C_BG_PANEL = '#1A2540'
C_BG_CARD = '#1E2D45'
C_ACCENT = '#2E86AB'
C_ACCENT2 = '#3FA8D0'
C_SUCCESS = '#27AE60'
C_WARNING = '#F39C12'
C_DANGER = '#E74C3C'
C_TEXT = '#ECF0F1'
C_TEXT_MUTED = '#95A5A6'
C_BORDER = '#2C3E50'
FONT_TITLE = ('Segoe UI', 20, 'bold')
FONT_H2 = ('Segoe UI', 14, 'bold')
FONT_H3 = ('Segoe UI', 11, 'bold')
FONT_BODY = ('Segoe UI', 10)
FONT_SMALL = ('Segoe UI', 9)
FONT_MONO = ('Consolas', 9)

def cv2_to_ctk(img: np.ndarray, w: int, h: int) -> ctk.CTkImage:
    if len(img.shape) == 2:
        img_rgb = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    else:
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(img_rgb)
    return ctk.CTkImage(light_image=pil_img, dark_image=pil_img, size=(w, h))

def severity_color(severity: str) -> str:
    return {'None': C_SUCCESS, 'Low Risk': C_SUCCESS, 'Medium Risk': C_WARNING, 'High Risk': C_DANGER}.get(severity, C_ACCENT)

class StatCard(ctk.CTkFrame):

    def __init__(self, master, label: str, value: str='—', value_color: str=C_TEXT, **kwargs):
        super().__init__(master, fg_color=C_BG_CARD, corner_radius=10, **kwargs)
        self._lbl = ctk.CTkLabel(self, text=label, font=FONT_SMALL, text_color=C_TEXT_MUTED)
        self._lbl.pack(padx=12, pady=(10, 2), anchor='w')
        self._val = ctk.CTkLabel(self, text=value, font=FONT_H3, text_color=value_color)
        self._val.pack(padx=12, pady=(0, 10), anchor='w')

    def update_value(self, value: str, color: str=C_TEXT):
        self._val.configure(text=value, text_color=color)

class SectionHeader(ctk.CTkLabel):

    def __init__(self, master, text: str, **kwargs):
        super().__init__(master, text=text, font=FONT_H2, text_color=C_ACCENT, **kwargs)


class ImagePanel(ctk.CTkFrame):

    def __init__(self, master, label: str, width: int=220, height: int=220, **kwargs):
        super().__init__(master, fg_color=C_BG_CARD, corner_radius=10, **kwargs)
        self.panel_width = width
        self.panel_height = height
        ctk.CTkLabel(self, text=label, font=FONT_SMALL, text_color=C_TEXT_MUTED).pack(pady=(8, 2))
        self._img_label = ctk.CTkLabel(self, text='No Image', width=width, height=height, fg_color=C_BG_DARK, corner_radius=8, text_color=C_TEXT_MUTED)
        self._img_label.pack(padx=8, pady=(0, 8))

    def set_image(self, img: np.ndarray):
        ctk_img = cv2_to_ctk(img, self.panel_width, self.panel_height)
        self._img_label.configure(image=ctk_img, text='')
        self._img_label.image = ctk_img

    def clear(self):
        self._img_label.configure(image=None, text='No Image')


class FeatureCard(ctk.CTkFrame):
    """Clickable feature card with hover-glow animation and hand cursor."""

    # Colour ramp for the animated hover border-glow
    _HOVER_STEPS = [
        '#1E2D45', '#203050', '#233460', '#263870',
        '#2E86AB', '#3FA8D0', '#2E86AB',
    ]
    _NORMAL_COLOR = '#1E2D45'   # == C_BG_CARD
    _HOVER_COLOR  = '#263870'   # deep-blue tint when fully hovered
    _ANIM_MS      = 30          # ms between animation frames

    def __init__(self, master, title: str, desc: str, command=None, **kwargs):
        super().__init__(
            master,
            fg_color=self._NORMAL_COLOR,
            corner_radius=12,
            border_width=2,
            border_color=C_BORDER,
            **kwargs,
        )
        self._command  = command
        self._anim_job = None
        self._step     = 0
        self._hovering = False

        # ── title row ──────────────────────────────────────────────────────
        self._arrow = ctk.CTkLabel(
            self, text='›', font=('Segoe UI', 18, 'bold'), text_color=C_ACCENT,
        )
        self._arrow.pack(side='right', padx=(0, 14), pady=0)

        self._title_lbl = ctk.CTkLabel(
            self, text=title, font=FONT_H3, text_color=C_ACCENT,
        )
        self._title_lbl.pack(padx=16, pady=(14, 2), anchor='w')

        self._desc_lbl = ctk.CTkLabel(
            self, text=desc, font=FONT_SMALL, text_color=C_TEXT_MUTED, justify='left',
        )
        self._desc_lbl.pack(padx=16, pady=(0, 14), anchor='w')

        # ── bind click + cursor to every child widget ───────────────────────
        self._bind_recursive(self)

    # ── helpers ──────────────────────────────────────────────────────────────

    def _bind_recursive(self, widget):
        """Apply bindings to widget and all children so clicks propagate."""
        widget.configure(cursor='hand2')
        widget.bind('<Enter>',          self._on_enter,  add='+')
        widget.bind('<Leave>',          self._on_leave,  add='+')
        widget.bind('<ButtonRelease-1>', self._on_click,  add='+')
        for child in widget.winfo_children():
            self._bind_recursive(child)

    # ── animation ────────────────────────────────────────────────────────────

    def _animate_in(self):
        """Stepwise forward through the colour ramp."""
        if self._anim_job:
            self.after_cancel(self._anim_job)
        if self._step < len(self._HOVER_STEPS):
            color = self._HOVER_STEPS[self._step]
            self.configure(fg_color=color, border_color=C_ACCENT)
            self._title_lbl.configure(text_color='#5CC8F0')
            self._arrow.configure(text_color='#5CC8F0')
            self._step += 1
            self._anim_job = self.after(self._ANIM_MS, self._animate_in)

    def _animate_out(self):
        """Stepwise backward through the colour ramp."""
        if self._anim_job:
            self.after_cancel(self._anim_job)
        if self._step > 0:
            self._step -= 1
            color = self._HOVER_STEPS[self._step]
            self.configure(fg_color=color, border_color=C_BORDER)
            self._title_lbl.configure(text_color=C_ACCENT)
            self._arrow.configure(text_color=C_ACCENT)
            self._anim_job = self.after(self._ANIM_MS, self._animate_out)
        else:
            self.configure(fg_color=self._NORMAL_COLOR, border_color=C_BORDER)

    # ── event handlers ───────────────────────────────────────────────────────

    def _on_enter(self, _event=None):
        self._hovering = True
        self._animate_in()

    def _on_leave(self, _event=None):
        # Only fire if the pointer really left the outer frame
        try:
            x = self.winfo_pointerx() - self.winfo_rootx()
            y = self.winfo_pointery() - self.winfo_rooty()
            if 0 <= x < self.winfo_width() and 0 <= y < self.winfo_height():
                return  # still inside — child widget fired Leave
        except Exception:
            pass
        self._hovering = False
        self._animate_out()

    def _on_click(self, _event=None):
        if self._command:
            self._command()

class BrainTumorApp(ctk.CTk):

    def __init__(self):
        super().__init__()
        self.title(APP_TITLE)
        self.geometry(f'{APP_W}x{APP_H}')
        self.minsize(1100, 680)
        self.configure(fg_color=C_BG_DARK)
        self._current_result: dict | None = None
        self._batch_results: list[dict] = []
        self._analysis_queue: queue.Queue = queue.Queue()
        self._history_manager = HistoryManager(get_output_dir('logs') / 'history.csv')
        self._build_topbar()
        self._build_layout()
        self._show_page('home')
        self.after(200, self._poll_queue)

    def _build_topbar(self):
        bar = ctk.CTkFrame(self, fg_color=C_BG_PANEL, height=52, corner_radius=0)
        bar.pack(fill='x', side='top')
        bar.pack_propagate(False)
        ctk.CTkLabel(bar, text='🧠  Brain Tumor Detection System', font=('Segoe UI', 16, 'bold'), text_color=C_TEXT).pack(side='left', padx=20, pady=12)
        self._status_frame = ctk.CTkFrame(bar, fg_color='transparent')
        self._status_frame.pack(side='right', padx=20)
        self._status_dot = ctk.CTkLabel(self._status_frame, text='●', font=('Segoe UI', 14), text_color=C_SUCCESS, width=20)
        self._status_dot.pack(side='left')
        self._status_lbl = ctk.CTkLabel(self._status_frame, text='Ready', font=FONT_SMALL, text_color=C_TEXT_MUTED)
        self._status_lbl.pack(side='left', padx=(4, 0))
        ctk.CTkLabel(bar, text='DFS Algorithm Engine  |  v2.0', font=FONT_SMALL, text_color=C_TEXT_MUTED).pack(side='right', padx=8)

    def _set_status(self, text: str, color: str=C_SUCCESS):
        self._status_dot.configure(text_color=color)
        self._status_lbl.configure(text=text)

    def _build_layout(self):
        container = ctk.CTkFrame(self, fg_color=C_BG_DARK)
        container.pack(fill='both', expand=True)
        self._sidebar = ctk.CTkFrame(container, fg_color=C_BG_PANEL, width=200, corner_radius=0)
        self._sidebar.pack(fill='y', side='left')
        self._sidebar.pack_propagate(False)
        self._build_sidebar()
        self._content = ctk.CTkFrame(container, fg_color=C_BG_DARK, corner_radius=0)
        self._content.pack(fill='both', expand=True, side='left')
        self._pages: dict[str, ctk.CTkFrame] = {}
        for name in ('home', 'analyze', 'batch', 'compare', 'history', 'charts'):
            frame = ctk.CTkScrollableFrame(self._content, fg_color=C_BG_DARK, corner_radius=0)
            frame.place(relx=0, rely=0, relwidth=1, relheight=1)
            self._pages[name] = frame
        self._build_home_page()
        self._build_analyze_page()
        self._build_batch_page()
        self._build_compare_page()
        self._build_history_page()
        self._build_charts_page()

    def _build_sidebar(self):
        ctk.CTkLabel(self._sidebar, text='Navigation', font=FONT_SMALL, text_color=C_TEXT_MUTED).pack(padx=16, pady=(20, 8), anchor='w')
        nav_items = [('🏠  Home', 'home'), ('🔬  Analyze MRI', 'analyze'), ('📂  Batch Analyze', 'batch'), ('🖼️  Compare Images', 'compare'), ('📋  History', 'history'), ('📊  Charts', 'charts')]
        self._nav_buttons: dict[str, ctk.CTkButton] = {}
        for label, page in nav_items:
            btn = ctk.CTkButton(self._sidebar, text=label, anchor='w', fg_color='transparent', hover_color=C_BG_CARD, text_color=C_TEXT, font=FONT_BODY, height=38, corner_radius=8, command=lambda p=page: self._show_page(p))
            btn.pack(fill='x', padx=10, pady=2)
            self._nav_buttons[page] = btn
        ctk.CTkFrame(self._sidebar, fg_color=C_BORDER, height=1).pack(fill='x', padx=16, pady=16)
        ctk.CTkButton(self._sidebar, text='📁  Open Outputs', anchor='w', fg_color='transparent', hover_color=C_BG_CARD, text_color=C_TEXT_MUTED, font=FONT_SMALL, height=34, command=self._open_outputs_folder).pack(fill='x', padx=10, pady=2)
        ctk.CTkButton(self._sidebar, text='❌  Exit', anchor='w', fg_color='transparent', hover_color='#3D1515', text_color=C_DANGER, font=FONT_SMALL, height=34, command=self.destroy).pack(fill='x', padx=10, pady=2, side='bottom')

    def _show_page(self, name: str):
        for pname, frame in self._pages.items():
            frame.lower()
            self._nav_buttons.get(pname, ctk.CTkButton(self)).configure(fg_color='transparent', text_color=C_TEXT)
        self._pages[name].lift()
        btn = self._nav_buttons.get(name)
        if btn:
            btn.configure(fg_color=C_ACCENT, text_color='white')

    def _build_home_page(self):
        p = self._pages['home']
        hero = ctk.CTkFrame(p, fg_color=C_BG_PANEL, corner_radius=16)
        hero.pack(fill='x', padx=20, pady=20)
        ctk.CTkLabel(hero, text='🧠', font=('Segoe UI', 48)).pack(pady=(30, 8))
        ctk.CTkLabel(hero, text='Brain Tumor Detection System', font=('Segoe UI', 26, 'bold'), text_color=C_TEXT).pack()
        ctk.CTkLabel(hero, text='Powered by Depth-First Search (DFS) Algorithm\nImage Processing  •  Rule-Based Diagnosis  •  PDF Reports', font=('Segoe UI', 11), text_color=C_TEXT_MUTED).pack(pady=(6, 30))
        btn_frame = ctk.CTkFrame(hero, fg_color='transparent')
        btn_frame.pack(pady=(0, 30))
        actions = [('🔬  Analyze MRI', 'analyze', C_ACCENT), ('📂  Batch Analyze', 'batch', C_BG_CARD), ('📋  View History', 'history', C_BG_CARD), ('📊  View Charts', 'charts', C_BG_CARD)]
        for label, page, color in actions:
            ctk.CTkButton(btn_frame, text=label, fg_color=color, hover_color=C_ACCENT2, font=FONT_H3, height=42, width=160, command=lambda p=page: self._show_page(p)).pack(side='left', padx=8)
        feat_frame = ctk.CTkFrame(p, fg_color='transparent')
        feat_frame.pack(fill='x', padx=20, pady=(0, 20))
        features = [
            ('🔍 DFS Segmentation',  'Stack-based iterative DFS\nfor connected component detection',  self.show_dfs_page),
            ('📐 Tumor Metrics',      'Pixel count, percentage,\ncentroid & bounding box',              self.show_metrics_page),
            ('🧪 Rule-Based Diagnosis','Expert system classifying\nlow, medium & high risk',             self.show_diagnosis_page),
            ('📄 PDF Reports',        'Professional medical reports\nwith embedded MRI images',          self.show_reports_page),
            ('📊 Visual Analytics',   'Pie & bar charts\nfor area distribution',                         self.show_analytics_page),
            ('📋 History Tracking',   'Persistent CSV log\nof all analyses',                             self.show_history_page),
        ]
        for i, (title, desc, cmd) in enumerate(features):
            card = FeatureCard(feat_frame, title=title, desc=desc, command=cmd)
            card.grid(row=i // 3, column=i % 3, padx=8, pady=8, sticky='nsew')
            feat_frame.columnconfigure(i % 3, weight=1)

    def _build_analyze_page(self):
        p = self._pages['analyze']
        top = ctk.CTkFrame(p, fg_color=C_BG_PANEL, corner_radius=14)
        top.pack(fill='x', padx=20, pady=(20, 10))
        SectionHeader(top, 'Single MRI Analysis').pack(padx=20, pady=(16, 8), anchor='w')
        ctrl = ctk.CTkFrame(top, fg_color='transparent')
        ctrl.pack(fill='x', padx=20, pady=(0, 16))
        self._analyze_path_var = tk.StringVar(value='No image selected')
        ctk.CTkEntry(ctrl, textvariable=self._analyze_path_var, state='readonly', width=500, font=FONT_SMALL, fg_color=C_BG_DARK, border_color=C_BORDER, text_color=C_TEXT_MUTED).pack(side='left', padx=(0, 10))
        ctk.CTkButton(ctrl, text='📁  Browse Image', width=150, fg_color=C_BG_CARD, hover_color=C_ACCENT, command=self._browse_image).pack(side='left', padx=(0, 10))
        self._analyze_btn = ctk.CTkButton(ctrl, text='▶  Run Analysis', width=150, fg_color=C_ACCENT, hover_color=C_ACCENT2, font=FONT_H3, command=self._run_analysis)
        self._analyze_btn.pack(side='left')
        self._analyze_progress = ctk.CTkProgressBar(top, mode='indeterminate', fg_color=C_BG_DARK, progress_color=C_ACCENT)
        self._analyze_progress.pack(fill='x', padx=20, pady=(0, 12))
        self._analyze_progress.set(0)
        img_row = ctk.CTkFrame(p, fg_color='transparent')
        img_row.pack(fill='x', padx=20, pady=(0, 10))
        self._panel_orig = ImagePanel(img_row, 'Original MRI', width=220, height=220)
        self._panel_gray = ImagePanel(img_row, 'Grayscale', width=220, height=220)
        self._panel_bin = ImagePanel(img_row, 'Binary (Otsu)', width=220, height=220)
        self._panel_seg = ImagePanel(img_row, 'DFS Segmented', width=220, height=220)
        for panel in (self._panel_orig, self._panel_gray, self._panel_bin, self._panel_seg):
            panel.pack(side='left', padx=6, pady=6)
        res_row = ctk.CTkFrame(p, fg_color='transparent')
        res_row.pack(fill='x', padx=20, pady=(0, 10))
        card_frame = ctk.CTkFrame(res_row, fg_color='transparent')
        card_frame.pack(side='left', fill='both', expand=True)
        self._card_pred = StatCard(card_frame, 'Prediction', '—')
        self._card_type = StatCard(card_frame, 'Tumor Type', '—')
        self._card_sev = StatCard(card_frame, 'Severity', '—')
        self._card_conf = StatCard(card_frame, 'Confidence', '—')
        self._card_tpct = StatCard(card_frame, 'Tumor %', '—')
        self._card_tpx = StatCard(card_frame, 'Tumor Pixels', '—')
        self._card_bpx = StatCard(card_frame, 'Brain Pixels', '—')
        self._card_time = StatCard(card_frame, 'Processing Time', '—')
        cards = [self._card_pred, self._card_type, self._card_sev, self._card_conf, self._card_tpct, self._card_tpx, self._card_bpx, self._card_time]
        for i, c in enumerate(cards):
            c.grid(row=i // 4, column=i % 4, padx=5, pady=5, sticky='nsew')
            card_frame.columnconfigure(i % 4, weight=1)
        self._pie_panel = ImagePanel(res_row, 'Area Distribution', width=240, height=240)
        self._pie_panel.pack(side='right', padx=10)
        rec_frame = ctk.CTkFrame(p, fg_color=C_BG_CARD, corner_radius=12)
        rec_frame.pack(fill='x', padx=20, pady=(0, 10))
        SectionHeader(rec_frame, 'Clinical Recommendations').pack(padx=16, pady=(12, 6), anchor='w')
        self._rec_text = ctk.CTkTextbox(rec_frame, height=120, font=FONT_BODY, fg_color=C_BG_DARK, text_color=C_TEXT, state='disabled')
        self._rec_text.pack(fill='x', padx=16, pady=(0, 12))
        exp_frame = ctk.CTkFrame(p, fg_color='transparent')
        exp_frame.pack(fill='x', padx=20, pady=(0, 20))
        ctk.CTkButton(exp_frame, text='📄  Export PDF Report', width=180, fg_color=C_DANGER, hover_color='#C0392B', command=self._export_pdf).pack(side='left', padx=(0, 10))
        ctk.CTkButton(exp_frame, text='💾  Save Segmented Image', width=200, fg_color=C_BG_CARD, hover_color=C_ACCENT, command=self._save_segmented).pack(side='left', padx=(0, 10))
        ctk.CTkButton(exp_frame, text='🖼️  Save Comparison', width=180, fg_color=C_BG_CARD, hover_color=C_ACCENT, command=self._save_comparison).pack(side='left')

    def _build_batch_page(self):
        p = self._pages['batch']
        top = ctk.CTkFrame(p, fg_color=C_BG_PANEL, corner_radius=14)
        top.pack(fill='x', padx=20, pady=(20, 10))
        SectionHeader(top, 'Batch MRI Analysis').pack(padx=20, pady=(16, 8), anchor='w')
        ctrl = ctk.CTkFrame(top, fg_color='transparent')
        ctrl.pack(fill='x', padx=20, pady=(0, 16))
        self._batch_path_var = tk.StringVar(value='No folder selected')
        ctk.CTkEntry(ctrl, textvariable=self._batch_path_var, state='readonly', width=500, font=FONT_SMALL, fg_color=C_BG_DARK, border_color=C_BORDER, text_color=C_TEXT_MUTED).pack(side='left', padx=(0, 10))
        ctk.CTkButton(ctrl, text='📂  Select Folder', width=150, fg_color=C_BG_CARD, hover_color=C_ACCENT, command=self._browse_batch_folder).pack(side='left', padx=(0, 10))
        self._batch_btn = ctk.CTkButton(ctrl, text='▶  Run Batch', width=150, fg_color=C_ACCENT, hover_color=C_ACCENT2, font=FONT_H3, command=self._run_batch)
        self._batch_btn.pack(side='left')
        self._batch_progress = ctk.CTkProgressBar(top, fg_color=C_BG_DARK, progress_color=C_ACCENT)
        self._batch_progress.pack(fill='x', padx=20, pady=(0, 4))
        self._batch_progress.set(0)
        self._batch_status_lbl = ctk.CTkLabel(top, text='', font=FONT_SMALL, text_color=C_TEXT_MUTED)
        self._batch_status_lbl.pack(padx=20, pady=(0, 12))
        stat_row = ctk.CTkFrame(p, fg_color='transparent')
        stat_row.pack(fill='x', padx=20, pady=(0, 10))
        self._batch_total_card = StatCard(stat_row, 'Total Images', '—')
        self._batch_detect_card = StatCard(stat_row, 'Tumors Detected', '—', C_DANGER)
        self._batch_avg_card = StatCard(stat_row, 'Avg Tumor %', '—', C_WARNING)
        self._batch_time_card = StatCard(stat_row, 'Total Time', '—')
        for c in (self._batch_total_card, self._batch_detect_card, self._batch_avg_card, self._batch_time_card):
            c.pack(side='left', padx=5, expand=True, fill='x')
        table_frame = ctk.CTkFrame(p, fg_color=C_BG_CARD, corner_radius=12)
        table_frame.pack(fill='both', expand=True, padx=20, pady=(0, 10))
        SectionHeader(table_frame, 'Results Table').pack(padx=16, pady=(12, 6), anchor='w')
        cols = ('Image', 'Tumor %', 'Prediction', 'Severity', 'Confidence', 'Time')
        self._batch_tree = ttk.Treeview(table_frame, columns=cols, show='headings', height=12)
        style = ttk.Style()
        style.theme_use('default')
        style.configure('Treeview', background=C_BG_DARK, foreground=C_TEXT, fieldbackground=C_BG_DARK, rowheight=28, font=FONT_SMALL)
        style.configure('Treeview.Heading', background=C_BG_PANEL, foreground=C_ACCENT, font=FONT_H3, relief='flat')
        style.map('Treeview', background=[('selected', C_ACCENT)])
        for col in cols:
            self._batch_tree.heading(col, text=col)
            self._batch_tree.column(col, width=150, anchor='center')
        self._batch_tree.column('Image', width=250, anchor='w')
        vsb = ttk.Scrollbar(table_frame, orient='vertical', command=self._batch_tree.yview)
        self._batch_tree.configure(yscrollcommand=vsb.set)
        self._batch_tree.pack(side='left', fill='both', expand=True, padx=(16, 0), pady=(0, 16))
        vsb.pack(side='right', fill='y', pady=(0, 16))
        ctk.CTkButton(p, text='📥  Export CSV Report', width=200, fg_color=C_BG_CARD, hover_color=C_ACCENT, command=self._export_batch_csv).pack(anchor='e', padx=20, pady=(0, 20))

    def _build_compare_page(self):
        p = self._pages['compare']
        top = ctk.CTkFrame(p, fg_color=C_BG_PANEL, corner_radius=14)
        top.pack(fill='x', padx=20, pady=(20, 10))
        SectionHeader(top, 'Before vs After Comparison').pack(padx=20, pady=(16, 8), anchor='w')
        ctrl = ctk.CTkFrame(top, fg_color='transparent')
        ctrl.pack(fill='x', padx=20, pady=(0, 16))
        ctk.CTkButton(ctrl, text='📁  Load Image', width=150, fg_color=C_BG_CARD, hover_color=C_ACCENT, command=self._compare_load).pack(side='left', padx=(0, 10))
        ctk.CTkButton(ctrl, text='💾  Save Comparison', width=180, fg_color=C_ACCENT, hover_color=C_ACCENT2, command=self._compare_save).pack(side='left')
        grid = ctk.CTkFrame(p, fg_color='transparent')
        grid.pack(padx=20, pady=10)
        self._cmp_orig = ImagePanel(grid, 'Original MRI', width=270, height=270)
        self._cmp_gray = ImagePanel(grid, 'Grayscale MRI', width=270, height=270)
        self._cmp_bin = ImagePanel(grid, 'Binary (Otsu)', width=270, height=270)
        self._cmp_seg = ImagePanel(grid, 'DFS Segmented', width=270, height=270)
        self._cmp_orig.grid(row=0, column=0, padx=8, pady=8)
        self._cmp_gray.grid(row=0, column=1, padx=8, pady=8)
        self._cmp_bin.grid(row=1, column=0, padx=8, pady=8)
        self._cmp_seg.grid(row=1, column=1, padx=8, pady=8)

    def _build_history_page(self):
        p = self._pages['history']
        top = ctk.CTkFrame(p, fg_color=C_BG_PANEL, corner_radius=14)
        top.pack(fill='x', padx=20, pady=(20, 10))
        SectionHeader(top, 'Analysis History').pack(padx=20, pady=(16, 8), anchor='w')
        ctrl = ctk.CTkFrame(top, fg_color='transparent')
        ctrl.pack(fill='x', padx=20, pady=(0, 16))
        ctk.CTkButton(ctrl, text='🔄  Refresh', width=120, fg_color=C_BG_CARD, hover_color=C_ACCENT, command=self._load_history).pack(side='left', padx=(0, 10))
        ctk.CTkButton(ctrl, text='📥  Export CSV', width=140, fg_color=C_BG_CARD, hover_color=C_ACCENT, command=self._export_history_csv).pack(side='left', padx=(0, 10))
        ctk.CTkButton(ctrl, text='🗑  Clear History', width=140, fg_color='#3D1515', hover_color=C_DANGER, text_color=C_DANGER, command=self._clear_history).pack(side='left')
        table_frame = ctk.CTkFrame(p, fg_color=C_BG_CARD, corner_radius=12)
        table_frame.pack(fill='both', expand=True, padx=20, pady=(0, 20))
        h_cols = ('Date', 'Image', 'Tumor %', 'Type', 'Severity', 'Confidence', 'Time (s)')
        self._hist_tree = ttk.Treeview(table_frame, columns=h_cols, show='headings', height=20)
        for col in h_cols:
            self._hist_tree.heading(col, text=col)
            self._hist_tree.column(col, width=130, anchor='center')
        self._hist_tree.column('Image', width=200, anchor='w')
        self._hist_tree.column('Type', width=220, anchor='w')
        vsb2 = ttk.Scrollbar(table_frame, orient='vertical', command=self._hist_tree.yview)
        self._hist_tree.configure(yscrollcommand=vsb2.set)
        self._hist_tree.pack(side='left', fill='both', expand=True, padx=(16, 0), pady=16)
        vsb2.pack(side='right', fill='y', pady=16)
        self._load_history()

    def _build_charts_page(self):
        p = self._pages['charts']
        top = ctk.CTkFrame(p, fg_color=C_BG_PANEL, corner_radius=14)
        top.pack(fill='x', padx=20, pady=(20, 10))
        SectionHeader(top, 'Visual Analytics').pack(padx=20, pady=(16, 8), anchor='w')
        ctk.CTkButton(top, text='🔄  Refresh Charts from History', width=240, fg_color=C_ACCENT, hover_color=C_ACCENT2, command=self._refresh_charts).pack(padx=20, pady=(0, 16), anchor='w')
        chart_row = ctk.CTkFrame(p, fg_color='transparent')
        chart_row.pack(fill='both', expand=True, padx=20, pady=10)
        self._chart_bar_panel = ImagePanel(chart_row, 'Tumor % — Batch Bar Chart', width=560, height=380)
        self._chart_bar_panel.pack(side='left', padx=(0, 10))
        self._chart_sev_panel = ImagePanel(chart_row, 'Severity Distribution', width=320, height=380)
        self._chart_sev_panel.pack(side='left')

    def _browse_image(self):
        path = filedialog.askopenfilename(title='Select MRI Image', filetypes=[('Image Files', '*.jpg *.jpeg *.png *.bmp *.tiff *.tif'), ('All Files', '*.*')])
        if path:
            self._analyze_path_var.set(path)
            self._show_page('analyze')

    def _browse_batch_folder(self):
        path = filedialog.askdirectory(title='Select Folder Containing MRI Images')
        if path:
            self._batch_path_var.set(path)
            self._show_page('batch')

    def _run_analysis(self):
        path = self._analyze_path_var.get()
        if path == 'No image selected' or not Path(path).exists():
            messagebox.showwarning('No Image', 'Please select a valid MRI image first.')
            return
        self._set_status('Analyzing…', C_WARNING)
        self._analyze_btn.configure(state='disabled', text='⏳  Running…')
        self._analyze_progress.start()

        def _worker():
            try:
                result = analysis_engine.analyze_single(path)
                self._analysis_queue.put(('single_done', result))
            except Exception as e:
                self._analysis_queue.put(('single_error', str(e)))
        threading.Thread(target=_worker, daemon=True).start()

    def _run_batch(self):
        folder = self._batch_path_var.get()
        if folder == 'No folder selected' or not Path(folder).is_dir():
            messagebox.showwarning('No Folder', 'Please select a valid image folder first.')
            return
        self._batch_btn.configure(state='disabled', text='⏳  Running…')
        self._batch_progress.set(0)
        self._batch_status_lbl.configure(text='Starting batch…')
        self._set_status('Batch processing…', C_WARNING)

        def _progress_cb(current, total, name):
            self._analysis_queue.put(('batch_progress', (current, total, name)))

        def _worker():
            try:
                t0 = time.perf_counter()
                results = analysis_engine.analyze_batch(folder, progress_callback=_progress_cb)
                elapsed = time.perf_counter() - t0
                self._analysis_queue.put(('batch_done', (results, elapsed)))
            except Exception as e:
                self._analysis_queue.put(('batch_error', str(e)))
        threading.Thread(target=_worker, daemon=True).start()

    def _compare_load(self):
        path = filedialog.askopenfilename(title='Select MRI Image for Comparison', filetypes=[('Image Files', '*.jpg *.jpeg *.png *.bmp *.tiff *.tif')])
        if not path:
            return
        try:
            result = analysis_engine.analyze_single(path)
            self._cmp_orig.set_image(result['original_bgr'])
            self._cmp_gray.set_image(result['grayscale'])
            self._cmp_bin.set_image(result['binary'])
            self._cmp_seg.set_image(result['highlighted'])
            self._current_result = result
        except Exception as e:
            messagebox.showerror('Error', str(e))

    def _compare_save(self):
        if self._current_result is None:
            messagebox.showinfo('No Data', 'Please load and analyze an image first.')
            return
        saved = analysis_engine.save_results(self._current_result)
        comp_path = saved.get('comparison')
        if comp_path:
            messagebox.showinfo('Saved', f'Comparison image saved to:\n{comp_path}')

    def _export_pdf(self):
        if self._current_result is None:
            messagebox.showinfo('No Data', 'Please analyze an image first.')
            return
        try:
            pdf_path = generate_pdf_report(self._current_result, get_output_dir('reports'))
            messagebox.showinfo('PDF Saved', f'Report saved to:\n{pdf_path}')
        except Exception as e:
            messagebox.showerror('Error', f'Failed to generate PDF:\n{e}')

    def _save_segmented(self):
        if self._current_result is None:
            messagebox.showinfo('No Data', 'Please analyze an image first.')
            return
        saved = analysis_engine.save_results(self._current_result)
        if 'segmented' in saved:
            messagebox.showinfo('Saved', f"Segmented image saved to:\n{saved['segmented']}")

    def _save_comparison(self):
        if self._current_result is None:
            messagebox.showinfo('No Data', 'Please analyze an image first.')
            return
        saved = analysis_engine.save_results(self._current_result)
        if 'comparison' in saved:
            messagebox.showinfo('Saved', f"Comparison image saved to:\n{saved['comparison']}")

    def _export_batch_csv(self):
        if not self._batch_results:
            messagebox.showinfo('No Data', 'Run a batch analysis first.')
            return
        from utils import timestamp_str
        out_path = get_output_dir('reports') / f'batch_report_{timestamp_str()}.csv'
        generate_csv_report(self._batch_results, out_path)
        messagebox.showinfo('Exported', f'CSV saved to:\n{out_path}')

    def _export_history_csv(self):
        path = self._history_manager.export_history()
        messagebox.showinfo('Exported', f'History exported to:\n{path}')

    def _clear_history(self):
        if messagebox.askyesno('Clear History', 'Delete all history records?'):
            self._history_manager.clear_history()
            self._load_history()

    def _load_history(self):
        for row in self._hist_tree.get_children():
            self._hist_tree.delete(row)
        records = self._history_manager.get_history()
        for r in reversed(records):
            self._hist_tree.insert('', 'end', values=(r.get('timestamp', ''), r.get('image_name', ''), f"{float(r.get('tumor_percentage', 0)):.2f}%", r.get('tumor_type', ''), r.get('severity', ''), r.get('confidence', ''), r.get('processing_time_s', '')))

    def _refresh_charts(self):
        records = self._history_manager.get_history()
        if not records:
            messagebox.showinfo('No Data', 'No history records found. Run some analyses first.')
            return
        chart_results = []
        for r in records:
            try:
                chart_results.append({'image_name': r.get('image_name', '?'), 'tumor_percentage': float(r.get('tumor_percentage', 0)), 'severity': r.get('severity', 'Unknown')})
            except ValueError:
                pass
        chart_dir = get_output_dir('charts')
        bar_img = generate_bar_chart(chart_results, save_dir=chart_dir)
        sev_img = generate_severity_distribution(chart_results, save_dir=chart_dir)
        self._chart_bar_panel.set_image(bar_img)
        self._chart_sev_panel.set_image(sev_img)

    def _open_outputs_folder(self):
        outputs = str(get_output_dir())
        os.startfile(outputs)

    # ── Feature-card navigation methods ──────────────────────────────────────

    def show_dfs_page(self):
        """Navigate to the Analyze MRI page (DFS segmentation is run there)."""
        self._show_page('analyze')

    def show_metrics_page(self):
        """Navigate to the Analyze MRI page where all metrics are displayed."""
        self._show_page('analyze')

    def show_diagnosis_page(self):
        """Navigate to the Analyze MRI page which shows the rule-based diagnosis."""
        self._show_page('analyze')

    def show_reports_page(self):
        """Navigate to the Analyze MRI page — PDF export is available there."""
        self._show_page('analyze')

    def show_analytics_page(self):
        """Navigate to the Charts / Visual Analytics page."""
        self._show_page('charts')

    def show_history_page(self):
        """Navigate to the History page."""
        self._show_page('history')

    def _poll_queue(self):
        try:
            while True:
                msg_type, payload = self._analysis_queue.get_nowait()
                if msg_type == 'single_done':
                    self._on_analysis_done(payload)
                elif msg_type == 'single_error':
                    self._analyze_btn.configure(state='normal', text='▶  Run Analysis')
                    self._analyze_progress.stop()
                    self._analyze_progress.set(0)
                    self._set_status('Error', C_DANGER)
                    messagebox.showerror('Analysis Error', str(payload))
                elif msg_type == 'batch_progress':
                    cur, total, name = payload
                    pct = cur / total
                    self._batch_progress.set(pct)
                    self._batch_status_lbl.configure(text=f'Processing {cur}/{total}: {name}')
                elif msg_type == 'batch_done':
                    self._on_batch_done(*payload)
                elif msg_type == 'batch_error':
                    self._batch_btn.configure(state='normal', text='▶  Run Batch')
                    self._set_status('Batch Error', C_DANGER)
                    messagebox.showerror('Batch Error', str(payload))
        except queue.Empty:
            pass
        finally:
            self.after(200, self._poll_queue)

    def _on_analysis_done(self, result: dict):
        self._current_result = result
        self._analyze_btn.configure(state='normal', text='▶  Run Analysis')
        self._analyze_progress.stop()
        self._analyze_progress.set(1)
        self._set_status('Analysis Complete', C_SUCCESS)
        self._panel_orig.set_image(result['original_bgr'])
        self._panel_gray.set_image(result['grayscale'])
        self._panel_bin.set_image(result['binary'])
        self._panel_seg.set_image(result['highlighted'])
        sc = severity_color(result['severity'])
        pc = C_DANGER if result['tumor_detected'] else C_SUCCESS
        self._card_pred.update_value(result['prediction_label'], pc)
        self._card_type.update_value(result['tumor_type'], C_TEXT)
        self._card_sev.update_value(result['severity'], sc)
        self._card_conf.update_value(result['confidence'], C_TEXT)
        self._card_tpct.update_value(f"{result['tumor_percentage']:.2f}%", sc)
        self._card_tpx.update_value(f"{result['tumor_pixels']:,} px")
        self._card_bpx.update_value(f"{result['brain_pixels']:,} px")
        self._card_time.update_value(result['processing_time_str'])
        self._pie_panel.set_image(result['pie_chart'])
        self._rec_text.configure(state='normal')
        self._rec_text.delete('1.0', 'end')
        for i, rec in enumerate(result['recommendations'], 1):
            self._rec_text.insert('end', f'[{i}] {rec}\n\n')
        self._rec_text.configure(state='disabled')
        self._cmp_orig.set_image(result['original_bgr'])
        self._cmp_gray.set_image(result['grayscale'])
        self._cmp_bin.set_image(result['binary'])
        self._cmp_seg.set_image(result['highlighted'])
        self._history_manager.add_entry(result)
        self._load_history()

    def _on_batch_done(self, results: list[dict], elapsed: float):
        self._batch_results = results
        self._batch_btn.configure(state='normal', text='▶  Run Batch')
        self._set_status('Batch Complete', C_SUCCESS)
        detected = sum((1 for r in results if r.get('tumor_detected')))
        pcts = [r.get('tumor_percentage', 0) for r in results if 'error' not in r]
        avg_pct = sum(pcts) / len(pcts) if pcts else 0
        self._batch_total_card.update_value(str(len(results)))
        self._batch_detect_card.update_value(str(detected), C_DANGER if detected else C_SUCCESS)
        self._batch_avg_card.update_value(f'{avg_pct:.2f}%')
        self._batch_time_card.update_value(f'{elapsed:.1f} s')
        self._batch_status_lbl.configure(text=f'✔  Complete — {len(results)} images processed')
        self._batch_progress.set(1)
        for row in self._batch_tree.get_children():
            self._batch_tree.delete(row)
        for r in results:
            self._batch_tree.insert('', 'end', values=(r.get('image_name', '?'), f"{r.get('tumor_percentage', 0):.2f}%", r.get('prediction_label', r.get('tumor_type', 'Error')), r.get('severity', 'N/A'), r.get('confidence', 'N/A'), f"{r.get('processing_time_s', 0):.2f}s"))
        for r in results:
            if 'error' not in r:
                self._history_manager.add_entry(r)
        self._load_history()

def run_app():
    ensure_dirs()
    setup_logging()
    app = BrainTumorApp()
    app.mainloop()
if __name__ == '__main__':
    run_app()