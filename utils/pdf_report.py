from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path

import numpy as np
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas
import reportlab

from utils.analysis import analyze_result
from utils.localization import (
    experiment_description,
    experiment_name,
    localize_result,
    parameter_label,
)


REPORT_TEXT = {
    "en": {
        "subtitle": "Academic experiment report",
        "description": "Experiment description",
        "parameters": "Initial parameters",
        "equation": "Physical model and equation",
        "results": "Calculated results",
        "observations": "Observations and conclusion",
        "graph": "Simulation graph",
        "related": "Related quantities",
        "date": "Date",
        "student": "Student",
        "samples": "Samples",
        "minimum": "Minimum",
        "maximum": "Maximum",
        "mean": "Mean",
        "final": "Final value",
        "quantity": "Quantity",
        "range": "Range",
        "page": "Page",
        "unnamed_student": "Not specified",
    },
    "fr": {
        "subtitle": "Rapport académique d'expérience",
        "description": "Description de l'expérience",
        "parameters": "Paramètres initiaux",
        "equation": "Modèle physique et équation",
        "results": "Résultats calculés",
        "observations": "Observations et conclusion",
        "graph": "Graphique de simulation",
        "related": "Grandeurs associées",
        "date": "Date",
        "student": "Étudiant",
        "samples": "Échantillons",
        "minimum": "Minimum",
        "maximum": "Maximum",
        "mean": "Moyenne",
        "final": "Valeur finale",
        "quantity": "Grandeur",
        "range": "Intervalle",
        "page": "Page",
        "unnamed_student": "Non indiqué",
    },
}


def _font_name():
    font_path = Path(reportlab.__file__).resolve().parent / "fonts" / "Vera.ttf"
    if font_path.is_file():
        if "VPLabVera" not in pdfmetrics.getRegisteredFontNames():
            pdfmetrics.registerFont(TTFont("VPLabVera", str(font_path)))
        return "VPLabVera"
    return "Helvetica"


def _wrap_lines(text, font_name, font_size, max_width):
    words = str(text).split()
    lines = []
    current = ""
    for word in words:
        candidate = f"{current} {word}".strip()
        if current and pdfmetrics.stringWidth(candidate, font_name, font_size) > max_width:
            lines.append(current)
            current = word
        else:
            current = candidate
    if current:
        lines.append(current)
    return lines or [""]


def _paragraph(pdf, text, x, y, width, font_name, font_size=10, color=colors.HexColor("#263449")):
    pdf.setFont(font_name, font_size)
    pdf.setFillColor(color)
    leading = font_size * 1.45
    for line in _wrap_lines(text, font_name, font_size, width):
        pdf.drawString(x, y, line)
        y -= leading
    return y


def _section(pdf, title, x, y, width, font_name):
    pdf.setFillColor(colors.HexColor("#173b70"))
    pdf.setFont(font_name, 12)
    pdf.drawString(x, y, title)
    pdf.setStrokeColor(colors.HexColor("#bfdbfe"))
    pdf.setLineWidth(1)
    pdf.line(x, y - 6, x + width, y - 6)
    return y - 22


def _draw_header(pdf, page_number, labels, font_name):
    page_width, page_height = A4
    pdf.setFillColor(colors.HexColor("#102a56"))
    pdf.rect(0, page_height - 58, page_width, 58, fill=1, stroke=0)
    pdf.setFillColor(colors.white)
    pdf.setFont(font_name, 17)
    pdf.drawString(48, page_height - 35, "VPLab")
    pdf.setFont(font_name, 9)
    pdf.drawRightString(page_width - 48, page_height - 34, labels["subtitle"])
    pdf.setStrokeColor(colors.HexColor("#dbeafe"))
    pdf.line(48, 34, page_width - 48, 34)
    pdf.setFillColor(colors.HexColor("#64748b"))
    pdf.setFont(font_name, 8)
    pdf.drawRightString(
        page_width - 48, 22, f"{labels['page']} {page_number} / 2"
    )


def _draw_chart(pdf, result, x, y, width, height, font_name):
    values_x = np.asarray(result.x, dtype=float)
    values_y = np.asarray(result.y, dtype=float)
    finite = np.isfinite(values_x) & np.isfinite(values_y)
    values_x, values_y = values_x[finite], values_y[finite]
    left, bottom = x + 52, y + 34
    chart_width, chart_height = width - 68, height - 58
    pdf.setFillColor(colors.white)
    pdf.setStrokeColor(colors.HexColor("#cbd5e1"))
    pdf.rect(left, bottom, chart_width, chart_height, fill=1, stroke=1)
    if not values_x.size:
        return
    x_min, x_max = float(np.min(values_x)), float(np.max(values_x))
    y_min, y_max = float(np.min(values_y)), float(np.max(values_y))
    if x_min == x_max:
        x_min, x_max = x_min - 0.5, x_max + 0.5
    if y_min == y_max:
        padding = max(abs(y_min) * 0.05, 1.0)
        y_min, y_max = y_min - padding, y_max + padding
    pdf.setStrokeColor(colors.HexColor("#e2e8f0"))
    pdf.setLineWidth(0.5)
    for fraction in (0.25, 0.5, 0.75):
        grid_y = bottom + chart_height * fraction
        pdf.line(left, grid_y, left + chart_width, grid_y)
    pdf.setStrokeColor(colors.HexColor("#2563eb"))
    pdf.setLineWidth(1.7)
    path = pdf.beginPath()
    for index, (sample_x, sample_y) in enumerate(zip(values_x, values_y)):
        px = left + (sample_x - x_min) / (x_max - x_min) * chart_width
        py = bottom + (sample_y - y_min) / (y_max - y_min) * chart_height
        if index == 0:
            path.moveTo(px, py)
        else:
            path.lineTo(px, py)
    pdf.drawPath(path, stroke=1, fill=0)
    pdf.setFillColor(colors.HexColor("#334155"))
    pdf.setFont(font_name, 8)
    pdf.drawCentredString(left + chart_width / 2, y + 8, result.x_label)
    pdf.saveState()
    pdf.translate(x + 10, bottom + chart_height / 2)
    pdf.rotate(90)
    pdf.drawCentredString(0, 0, result.y_label)
    pdf.restoreState()
    pdf.drawString(left, bottom - 14, f"{x_min:.5g}")
    pdf.drawRightString(left + chart_width, bottom - 14, f"{x_max:.5g}")
    pdf.drawString(x + 4, bottom, f"{y_min:.5g}")
    pdf.drawString(x + 4, bottom + chart_height - 3, f"{y_max:.5g}")


def create_pdf_report(experiment, parameters, result, language="en", student_name=""):
    if language not in REPORT_TEXT:
        raise ValueError("PDF report language must be French or English.")
    labels = REPORT_TEXT[language]
    font_name = _font_name()
    display_result = localize_result(result, experiment, language)
    x_values = np.asarray(result.x, dtype=float)
    y_values = np.asarray(result.y, dtype=float)
    finite = np.isfinite(x_values) & np.isfinite(y_values)
    x_values, y_values = x_values[finite], y_values[finite]
    if not y_values.size:
        raise ValueError("Cannot create a report without finite simulation results.")

    buffer = BytesIO()
    pdf = canvas.Canvas(buffer, pagesize=A4)
    pdf.setTitle(f"VPLab - {experiment_name(experiment, language)}")
    page_width, page_height = A4
    margin = 48
    content_width = page_width - 2 * margin

    _draw_header(pdf, 1, labels, font_name)
    y = page_height - 86
    pdf.setFillColor(colors.HexColor("#0f172a"))
    pdf.setFont(font_name, 19)
    for line in _wrap_lines(
        experiment_name(experiment, language), font_name, 19, content_width
    ):
        pdf.drawString(margin, y, line)
        y -= 25
    y = _paragraph(
        pdf,
        f"{labels['date']}: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}  ·  "
        f"{labels['student']}: {student_name or labels['unnamed_student']}",
        margin, y - 2, content_width, font_name, 9,
        colors.HexColor("#64748b"),
    ) - 8

    y = _section(pdf, labels["description"], margin, y, content_width, font_name)
    y = _paragraph(
        pdf, experiment_description(experiment, language), margin, y,
        content_width, font_name,
    ) - 8

    y = _section(pdf, labels["parameters"], margin, y, content_width, font_name)
    for parameter in experiment.parameters:
        if parameter.key not in parameters:
            continue
        line = (
            f"{parameter_label(parameter, language, experiment.key)}: "
            f"{parameters[parameter.key]}"
        )
        y = _paragraph(pdf, line, margin, y, content_width, font_name, 9)
    if "formula" in parameters:
        line = (
            f"{'Custom function' if language == 'en' else 'Fonction personnalisée'}: "
            f"{parameters['formula']}"
        )
        y = _paragraph(pdf, line, margin, y, content_width, font_name, 9)
    y -= 6

    y = _section(pdf, labels["equation"], margin, y, content_width, font_name)
    y = _paragraph(
        pdf, result.equation or "—", margin, y, content_width, font_name, 11,
        colors.HexColor("#173b70"),
    ) - 8
    if display_result.notes:
        y = _paragraph(
            pdf, display_result.notes, margin, y, content_width, font_name, 9
        ) - 5

    y = _section(pdf, labels["results"], margin, y, content_width, font_name)
    statistics = (
        f"{labels['samples']}: {len(y_values)}   "
        f"{labels['minimum']}: {np.min(y_values):.6g}   "
        f"{labels['maximum']}: {np.max(y_values):.6g}   "
        f"{labels['mean']}: {np.mean(y_values):.6g}   "
        f"{labels['final']}: {y_values[-1]:.6g}"
    )
    y = _paragraph(pdf, statistics, margin, y, content_width, font_name, 9) - 7

    y = _section(pdf, labels["observations"], margin, y, content_width, font_name)
    analysis = analyze_result(display_result, language)
    for paragraph in analysis.split("\n\n"):
        clean_text = paragraph.replace("**", "").replace("`", "")
        y = _paragraph(
            pdf, clean_text, margin, y, content_width, font_name, 9
        ) - 3

    pdf.showPage()
    _draw_header(pdf, 2, labels, font_name)
    y = page_height - 92
    y = _section(pdf, labels["graph"], margin, y, content_width, font_name)
    _draw_chart(
        pdf,
        display_result,
        margin,
        y - 300,
        content_width,
        290,
        font_name,
    )
    y -= 330
    if display_result.series:
        y = _section(pdf, labels["related"], margin, y, content_width, font_name)
        for name, series in display_result.series.items():
            values = np.asarray(series, dtype=float)
            values = values[np.isfinite(values)]
            if values.size:
                row = (
                    f"{name}: {labels['minimum']} {np.min(values):.5g}, "
                    f"{labels['maximum']} {np.max(values):.5g}, "
                    f"{labels['mean']} {np.mean(values):.5g}"
                )
                y = _paragraph(pdf, row, margin, y, content_width, font_name, 9)
                if y < 52:
                    break
    pdf.save()
    return buffer.getvalue()
