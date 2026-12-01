"""
Report generation utility for Intelligent Ore Image Analysis System:
- Generates publication-ready PDF reports via ReportLab
- Generates structured JSON reports
- Embeds specimen image, Grad-CAM heatmap, probability table, and geological profile
"""

import io
import json
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, Optional
from PIL import Image

from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image as RLImage, KeepTogether, HRFlowable
)

import config


def generate_json_report(analysis_result: Dict[str, Any], filename: str = "ore_analysis_report.json") -> str:
    """Serializes analysis results to JSON string for downloading."""
    serializable = {
        "timestamp": datetime.now().isoformat(),
        "input_filename": filename,
        "prediction_summary": {
            "predicted_class": analysis_result["predicted_class"],
            "display_label": analysis_result["display_label"],
            "confidence": analysis_result["confidence"],
            "confidence_percentage": analysis_result["confidence_percentage"],
            "is_uncertain": analysis_result["is_uncertain"],
            "threshold_applied": analysis_result["confidence_threshold"],
            "inference_latency_ms": analysis_result["inference_time_ms"]
        },
        "all_class_probabilities": analysis_result["probabilities"],
        "geological_metadata": analysis_result.get("geological_info", {}),
        "system_information": {
            "backbone": "MobileNetV3-Small",
            "supported_classes": config.CLASS_NAMES,
            "xai_method": "Grad-CAM (Gradient-weighted Class Activation Mapping)"
        }
    }
    return json.dumps(serializable, indent=4)


def generate_pdf_report(
    analysis_result: Dict[str, Any],
    sample_name: str = "Uploaded_Specimen"
) -> io.BytesIO:
    """
    Constructs an executive PDF analysis report using ReportLab.
    Returns in-memory BytesIO buffer ready for download.
    """
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=letter,
        rightMargin=40,
        leftMargin=40,
        topMargin=36,
        bottomMargin=36
    )

    styles = getSampleStyleSheet()

    # Custom styles
    title_style = ParagraphStyle(
        "DocTitle",
        parent=styles["Heading1"],
        fontName="Helvetica-Bold",
        fontSize=20,
        leading=24,
        textColor=colors.HexColor("#1A365D"),
        spaceAfter=4
    )
    subtitle_style = ParagraphStyle(
        "DocSubtitle",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=10,
        textColor=colors.HexColor("#4A5568"),
        spaceAfter=12
    )
    section_heading = ParagraphStyle(
        "SectionHeading",
        parent=styles["Heading2"],
        fontName="Helvetica-Bold",
        fontSize=13,
        leading=16,
        textColor=colors.HexColor("#2B6CB0"),
        spaceBefore=10,
        spaceAfter=6
    )
    body_style = ParagraphStyle(
        "BodyDark",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=9,
        leading=13,
        textColor=colors.HexColor("#2D3748")
    )
    bold_body_style = ParagraphStyle(
        "BoldBody",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=9,
        leading=13,
        textColor=colors.HexColor("#1A202C")
    )

    elements = []

    # Title & Subtitle Header
    elements.append(Paragraph("Intelligent Ore Image Analysis System", title_style))
    elements.append(Paragraph(
        "Deep Learning Identification with Attention Mechanisms, Grad-CAM XAI & Uncertainty Rejection",
        subtitle_style
    ))
    elements.append(HRFlowable(width="100%", thickness=1.5, color=colors.HexColor("#2B6CB0"), spaceAfter=10))

    # Meta Info Row
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    meta_data = [
        [
            Paragraph("<b>Sample ID / Name:</b>", body_style),
            Paragraph(str(sample_name), body_style),
            Paragraph("<b>Analysis Date:</b>", body_style),
            Paragraph(now_str, body_style)
        ],
        [
            Paragraph("<b>Backbone Model:</b>", body_style),
            Paragraph("MobileNetV3-Small", body_style),
            Paragraph("<b>Inference Latency:</b>", body_style),
            Paragraph(f"{analysis_result['inference_time_ms']:.2f} ms", body_style)
        ]
    ]
    meta_table = Table(meta_data, colWidths=[110, 150, 110, 160])
    meta_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#EDF2F7")),
        ("PADDING", (0, 0), (-1, -1), 5),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E0")),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
    ]))
    elements.append(meta_table)
    elements.append(Spacer(1, 12))

    # 1. Prediction & Uncertainty Status
    elements.append(Paragraph("1. Classification & Uncertainty Assessment", section_heading))
    is_uncertain = analysis_result["is_uncertain"]
    pred_cls = analysis_result["predicted_class"]
    conf_pct = analysis_result["confidence_percentage"]
    thresh_pct = round(analysis_result["confidence_threshold"] * 100, 1)

    status_color = colors.HexColor("#C53030") if is_uncertain else colors.HexColor("#276749")
    status_text = "UNCERTAIN / REJECTED (Below Confidence Threshold)" if is_uncertain else "CONFIDENT CLASSIFICATION"

    pred_summary_data = [
        [
            Paragraph("<b>Predicted Mineral:</b>", body_style),
            Paragraph(f"<font size=12 color='#1A365D'><b>{pred_cls}</b></font>", body_style),
            Paragraph("<b>Confidence Score:</b>", body_style),
            Paragraph(f"<font size=12><b>{conf_pct:.2f}%</b></font>", body_style),
        ],
        [
            Paragraph("<b>Uncertainty Status:</b>", body_style),
            Paragraph(f"<b><font color='{status_color.hexval()}'>{status_text}</font></b>", body_style),
            Paragraph("<b>Decision Threshold (\u03c4):</b>", body_style),
            Paragraph(f"{thresh_pct}%", body_style),
        ]
    ]
    pred_table = Table(pred_summary_data, colWidths=[120, 170, 120, 120])
    pred_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#F7FAFC")),
        ("PADDING", (0, 0), (-1, -1), 6),
        ("BOX", (0, 0), (-1, -1), 1, colors.HexColor("#CBD5E0")),
        ("INNERGRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#E2E8F0")),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
    ]))
    elements.append(pred_table)
    elements.append(Spacer(1, 10))

    # 2. Specimen and Grad-CAM Images Side-by-Side
    elements.append(Paragraph("2. Visual Inspection and Grad-CAM Heatmap Explanation", section_heading))

    img_col_width = 250
    img_row = []

    # Prepare Original Specimen Image
    orig_pil = analysis_result.get("original_image")
    if orig_pil is not None:
        orig_buf = io.BytesIO()
        orig_pil.resize((240, 240)).save(orig_buf, format="JPEG")
        orig_buf.seek(0)
        img_row.append(RLImage(orig_buf, width=2.4*inch, height=2.4*inch))
    else:
        img_row.append(Paragraph("Original image not available", body_style))

    # Prepare Grad-CAM Overlay
    overlay_np = analysis_result.get("gradcam_overlay")
    if overlay_np is not None:
        overlay_pil = Image.fromarray(overlay_np)
        overlay_buf = io.BytesIO()
        overlay_pil.resize((240, 240)).save(overlay_buf, format="JPEG")
        overlay_buf.seek(0)
        img_row.append(RLImage(overlay_buf, width=2.4*inch, height=2.4*inch))
    else:
        img_row.append(Paragraph("Grad-CAM visualization not available", body_style))

    images_table = Table(
        [
            [Paragraph("<b>Original Specimen Image</b>", bold_body_style),
             Paragraph("<b>Grad-CAM Explainability Heatmap</b>", bold_body_style)],
            img_row
        ],
        colWidths=[265, 265]
    )
    images_table.setStyle(TableStyle([
        ("ALIGN", (0, 0), (-1, -1), "CENTER"),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("BOTTOMPADDING", (0, 0), (-1, 0), 4),
        ("TOPPADDING", (0, 1), (-1, 1), 2),
    ]))
    elements.append(images_table)
    elements.append(Spacer(1, 12))

    # 3. Probability Distribution Table
    elements.append(Paragraph("3. Seven-Class Softmax Probability Distribution", section_heading))
    prob_headers = [Paragraph("<b>Mineral Class</b>", bold_body_style), Paragraph("<b>Probability (%)</b>", bold_body_style), Paragraph("<b>Status</b>", bold_body_style)]
    prob_rows = [prob_headers]

    for cls_name, p in analysis_result["ranked_probabilities"]:
        pct = p * 100.0
        highlight = (cls_name == pred_cls)
        status_str = "Top Prediction" if highlight else "-"
        cls_cell = Paragraph(f"<b>{cls_name}</b>" if highlight else cls_name, body_style)
        pct_cell = Paragraph(f"<b>{pct:.2f}%</b>" if highlight else f"{pct:.2f}%", body_style)
        stat_cell = Paragraph(f"<font color='#2B6CB0'><b>{status_str}</b></font>" if highlight else status_str, body_style)
        prob_rows.append([cls_cell, pct_cell, stat_cell])

    prob_table = Table(prob_rows, colWidths=[200, 160, 170])
    prob_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#2B6CB0")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("PADDING", (0, 0), (-1, -1), 4),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#E2E8F0")),
        ("BACKGROUND", (0, 1), (-1, 1), colors.HexColor("#EBF8FF")),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
    ]))
    elements.append(prob_table)
    elements.append(Spacer(1, 12))

    # 4. Geological Profile & Properties
    elements.append(Paragraph("4. Mineralogical & Geological Reference Profile", section_heading))
    geo = analysis_result.get("geological_info", {})
    if geo:
        geo_data = [
            [Paragraph("<b>Chemical Formula:</b>", body_style), Paragraph(geo.get("formula", "-"), body_style)],
            [Paragraph("<b>Category / Group:</b>", body_style), Paragraph(geo.get("category", "-"), body_style)],
            [Paragraph("<b>Color & Appearance:</b>", body_style), Paragraph(geo.get("color", "-"), body_style)],
            [Paragraph("<b>Streak & Hardness:</b>", body_style), Paragraph(f"Streak: {geo.get('streak', '-')} | Mohs Hardness: {geo.get('hardness', '-')}", body_style)],
            [Paragraph("<b>Luster & Crystal System:</b>", body_style), Paragraph(f"Luster: {geo.get('luster', '-')} | System: {geo.get('crystal_system', '-')}", body_style)],
            [Paragraph("<b>Diagnostic Visuals:</b>", body_style), Paragraph(geo.get("visual_features", "-"), body_style)],
            [Paragraph("<b>Economic Significance:</b>", body_style), Paragraph(geo.get("economic_uses", "-"), body_style)],
        ]
        geo_table = Table(geo_data, colWidths=[150, 380])
        geo_table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#EDF2F7")),
            ("PADDING", (0, 0), (-1, -1), 4),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E0")),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ]))
        elements.append(geo_table)

    # Disclaimer footer
    elements.append(Spacer(1, 14))
    disclaimer_text = (
        "<i>Disclaimer: This automated mineral analysis is powered by MobileNetV3 with attention mechanisms and Grad-CAM. "
        "Grad-CAM indicates regions salient to the neural network and does not substitute for laboratory XRD, XRF, or thin-section petrographic analysis.</i>"
    )
    elements.append(Paragraph(disclaimer_text, ParagraphStyle("Footer", parent=styles["Italic"], fontSize=7.5, textColor=colors.HexColor("#718096"))))

    # Build PDF
    doc.build(elements)
    buffer.seek(0)
    return buffer
