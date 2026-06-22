import io
import cv2
import logging
import csv
import numpy as np
from pathlib import Path
from typing import Optional
from datetime import datetime
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import cm, mm
from reportlab.lib import colors
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, HRFlowable, Image as RLImage, KeepTogether
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_RIGHT
logger = logging.getLogger('BrainTumorDFS.reports')
BRAND_DARK = colors.HexColor('#1A2540')
BRAND_BLUE = colors.HexColor('#2E86AB')
BRAND_LIGHT = colors.HexColor('#F0F4F8')
ACCENT_RED = colors.HexColor('#E74C3C')
ACCENT_GREEN = colors.HexColor('#27AE60')
ACCENT_ORANGE = colors.HexColor('#F39C12')
TEXT_DARK = colors.HexColor('#2C3E50')
TEXT_GRAY = colors.HexColor('#7F8C8D')

def _severity_color(severity: str) -> colors.Color:
    mapping = {'None': ACCENT_GREEN, 'Low Risk': ACCENT_GREEN, 'Medium Risk': ACCENT_ORANGE, 'High Risk': ACCENT_RED}
    return mapping.get(severity, BRAND_BLUE)

def _ndarray_to_rl_image(img: np.ndarray, width: float, height: float) -> Optional[RLImage]:
    try:
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        import PIL.Image as PILImage
        pil_img = PILImage.fromarray(rgb)
        buf = io.BytesIO()
        pil_img.save(buf, format='PNG')
        buf.seek(0)
        return RLImage(buf, width=width, height=height)
    except Exception as e:
        logger.error('Failed to convert image for PDF: %s', e)
        return None

def generate_pdf_report(analysis_result: dict, output_dir: Path) -> Path:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime('%Y_%m_%d_%H%M%S')
    pdf_path = output_dir / f'report_{ts}.pdf'
    doc = SimpleDocTemplate(str(pdf_path), pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm, topMargin=2 * cm, bottomMargin=2 * cm)
    styles = getSampleStyleSheet()
    story: list = []
    header_style = ParagraphStyle('Header', fontSize=20, textColor=colors.white, alignment=TA_CENTER, fontName='Helvetica-Bold', leading=24)
    sub_style = ParagraphStyle('Sub', fontSize=10, textColor=colors.white, alignment=TA_CENTER, fontName='Helvetica')
    header_table = Table([[Paragraph('🧠 Brain Tumor Detection Report', header_style), Paragraph('Powered by DFS Algorithm Analysis', sub_style)]], colWidths=[17 * cm])
    header_table.setStyle(TableStyle([('BACKGROUND', (0, 0), (-1, -1), BRAND_DARK), ('TOPPADDING', (0, 0), (-1, -1), 14), ('BOTTOMPADDING', (0, 0), (-1, -1), 14), ('LEFTPADDING', (0, 0), (-1, -1), 10), ('ROUNDEDCORNERS', [8])]))
    story.append(header_table)
    story.append(Spacer(1, 0.4 * cm))
    meta_style = ParagraphStyle('Meta', fontSize=9, textColor=TEXT_GRAY, alignment=TA_RIGHT)
    story.append(Paragraph(f"Generated: {datetime.now().strftime('%B %d, %Y at %H:%M:%S')}  |  Image: {analysis_result.get('image_name', 'N/A')}", meta_style))
    story.append(HRFlowable(width='100%', thickness=1, color=BRAND_BLUE, spaceAfter=6))
    severity = analysis_result.get('severity', 'N/A')
    sev_color = _severity_color(severity)
    tumor_det = analysis_result.get('tumor_detected', False)
    pred_text = '✔ Tumor Detected' if tumor_det else '✘ No Tumor Detected'
    pred_color = ACCENT_RED if tumor_det else ACCENT_GREEN
    section_style = ParagraphStyle('Section', fontSize=13, textColor=BRAND_DARK, fontName='Helvetica-Bold', spaceBefore=10, spaceAfter=4)
    story.append(Paragraph('Diagnosis Summary', section_style))
    label_style = ParagraphStyle('Label', fontSize=9, textColor=TEXT_GRAY, fontName='Helvetica-Bold')
    value_style = ParagraphStyle('Value', fontSize=10, textColor=TEXT_DARK, fontName='Helvetica')
    pred_style = ParagraphStyle('Pred', fontSize=11, textColor=pred_color, fontName='Helvetica-Bold')
    sev_style = ParagraphStyle('Sev', fontSize=10, textColor=sev_color, fontName='Helvetica-Bold')
    summary_data = [[Paragraph('Prediction', label_style), Paragraph(pred_text, pred_style), Paragraph('Severity', label_style), Paragraph(severity, sev_style)], [Paragraph('Region Classification', label_style), Paragraph(analysis_result.get('tumor_type', 'N/A'), value_style), Paragraph('Confidence', label_style), Paragraph(analysis_result.get('confidence', 'N/A'), value_style)], [Paragraph('Suspicious Area', label_style), Paragraph(f"{analysis_result.get('tumor_pixels', 0):,} px", value_style), Paragraph('Brain Area', label_style), Paragraph(f"{analysis_result.get('brain_pixels', 0):,} px", value_style)], [Paragraph('Suspicious %', label_style), Paragraph(f"{analysis_result.get('tumor_percentage', 0):.2f}%", value_style), Paragraph('Components Found', label_style), Paragraph(str(analysis_result.get('num_components', 0)), value_style)], [Paragraph('Processing Time', label_style), Paragraph(analysis_result.get('processing_time_str', 'N/A'), value_style), Paragraph('Location', label_style), Paragraph(analysis_result.get('position', 'N/A'), value_style)]]
    summary_table = Table(summary_data, colWidths=[3.5 * cm, 5 * cm, 3.5 * cm, 5 * cm])
    summary_table.setStyle(TableStyle([('BACKGROUND', (0, 0), (-1, 0), BRAND_LIGHT), ('BACKGROUND', (0, 2), (-1, 2), BRAND_LIGHT), ('BACKGROUND', (0, 4), (-1, 4), BRAND_LIGHT), ('ROWBACKGROUNDS', (0, 0), (-1, -1), [BRAND_LIGHT, colors.white]), ('GRID', (0, 0), (-1, -1), 0.3, colors.HexColor('#D5DCE8')), ('TOPPADDING', (0, 0), (-1, -1), 6), ('BOTTOMPADDING', (0, 0), (-1, -1), 6), ('LEFTPADDING', (0, 0), (-1, -1), 8), ('VALIGN', (0, 0), (-1, -1), 'MIDDLE')]))
    story.append(summary_table)
    story.append(Spacer(1, 0.4 * cm))
    story.append(Paragraph('MRI Analysis Images', section_style))
    orig_img = analysis_result.get('original_bgr')
    seg_img = analysis_result.get('highlighted')
    img_cells = []
    if orig_img is not None:
        rl_orig = _ndarray_to_rl_image(orig_img, 7.5 * cm, 7.5 * cm)
        if rl_orig:
            img_cells.append([Paragraph('Original MRI', ParagraphStyle('ImgLabel', fontSize=9, textColor=TEXT_GRAY, alignment=TA_CENTER)), Paragraph('DFS Segmented MRI', ParagraphStyle('ImgLabel2', fontSize=9, textColor=TEXT_GRAY, alignment=TA_CENTER))])
            rl_seg = _ndarray_to_rl_image(seg_img, 7.5 * cm, 7.5 * cm) if seg_img is not None else Paragraph('N/A', value_style)
            img_cells.append([rl_orig, rl_seg])
    if img_cells:
        img_table = Table(img_cells, colWidths=[8.5 * cm, 8.5 * cm])
        img_table.setStyle(TableStyle([('ALIGN', (0, 0), (-1, -1), 'CENTER'), ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'), ('TOPPADDING', (0, 0), (-1, -1), 4), ('BOTTOMPADDING', (0, 0), (-1, -1), 4), ('GRID', (0, 0), (-1, -1), 0.3, colors.HexColor('#D5DCE8'))]))
        story.append(img_table)
    story.append(Spacer(1, 0.4 * cm))
    findings = analysis_result.get('findings', [])
    if findings:
        story.append(Paragraph('Clinical Findings', section_style))
        bullet_style = ParagraphStyle('Bullet', fontSize=9, textColor=TEXT_DARK, leftIndent=12, spaceAfter=3, leading=14)
        for finding in findings:
            story.append(Paragraph(f'• {finding}', bullet_style))
        story.append(Spacer(1, 0.3 * cm))
    recs = analysis_result.get('recommendations', [])
    if recs:
        story.append(Paragraph('Clinical Recommendations', section_style))
        rec_style = ParagraphStyle('Rec', fontSize=9, textColor=TEXT_DARK, leftIndent=12, spaceAfter=4, leading=14)
        for i, rec in enumerate(recs, 1):
            story.append(Paragraph(f'[{i}] {rec}', rec_style))
        story.append(Spacer(1, 0.4 * cm))
    story.append(HRFlowable(width='100%', thickness=1, color=TEXT_GRAY, spaceBefore=6))
    disclaimer_style = ParagraphStyle('Disc', fontSize=8, textColor=TEXT_GRAY, alignment=TA_CENTER, leading=12)
    story.append(Paragraph('⚠ DISCLAIMER: This report is generated by a Computer-Aided Decision Support Tool for educational and research purposes ONLY. It does NOT constitute a medical diagnosis. All findings must be validated by a qualified medical professional.', disclaimer_style))
    doc.build(story)
    logger.info('PDF report saved: %s', pdf_path)
    return pdf_path

def generate_csv_report(results: list[dict], output_path: Path) -> Path:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    columns = ['image_name', 'tumor_detected', 'tumor_type', 'severity', 'tumor_percentage', 'brain_pixels', 'tumor_pixels', 'num_components', 'confidence', 'processing_time_s', 'timestamp']
    try:
        with open(output_path, 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=columns, extrasaction='ignore')
            writer.writeheader()
            writer.writerows(results)
        logger.info('CSV report saved: %s', output_path)
    except Exception as e:
        logger.error('Failed to write CSV report: %s', e)
    return output_path