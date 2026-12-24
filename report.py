from datetime import datetime
from io import BytesIO

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from prediction_helper import HIGH_FROM, MEDIUM_FROM

TINTS = {"Low": "#dcefdc", "Medium": "#fdf0c4", "High": "#f8d7d7"}


def table(rows, widths, extra=()):
    t = Table(rows, colWidths=widths, repeatRows=1, hAlign="LEFT")
    t.setStyle(TableStyle([
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("LINEBELOW", (0, 0), (-1, 0), 1, colors.black),
        ("LINEBELOW", (0, 1), (-1, -1), 0.25, colors.lightgrey),
        *extra,
    ]))
    return t


def build_report(inputs, probability, category, contributions, labels):
    """Return the assessment as PDF bytes."""
    styles = getSampleStyleSheet()
    shown = "below 0.1%" if probability < 0.001 else f"{probability:.1%}"
    banner = Table([[f"{category} risk. Estimated probability of default: {shown}"]], colWidths=[450])
    banner.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor(TINTS[category])),
        ("FONTNAME", (0, 0), (-1, -1), "Helvetica-Bold"),
        ("TOPPADDING", (0, 0), (-1, -1), 8), ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
    ]))

    factors = sorted(contributions.items(), key=lambda kv: abs(kv[1]), reverse=True)[:6]
    factor_rows = [["Factor", "Value", "Effect", "SHAP (log-odds)"]] + [
        [labels[k], str(inputs[k]), "Raised risk" if v > 0 else "Lowered risk", f"{v:+.2f}"]
        for k, v in factors]
    input_rows = [["Field", "Value"]] + [[labels[k], str(v)] for k, v in inputs.items()]

    story = [
        Paragraph("Credit risk assessment report", styles["Title"]),
        Paragraph(f"Generated {datetime.now().astimezone():%d %b %Y, %H:%M %Z}", styles["Normal"]),
        Spacer(1, 12), banner,
        Paragraph("Main factors", styles["Heading2"]),
        table(factor_rows, [165, 95, 95, 95]),
        Paragraph("Applicant details", styles["Heading2"]),
        table(input_rows, [225, 225]),
        Spacer(1, 14),
        Paragraph(
            f"Categories: Low below {MEDIUM_FROM:.0%}, Medium {MEDIUM_FROM:.0%} to below "
            f"{HIGH_FROM:.0%}, High {HIGH_FROM:.0%} and above. SHAP values describe the model's "
            "behaviour, not proven causes. This report supports a decision and should not be the "
            "only basis for approving or rejecting an application.", styles["Italic"]),
    ]
    buffer = BytesIO()
    SimpleDocTemplate(buffer, pagesize=A4, title="Credit risk assessment report").build(story)
    return buffer.getvalue()
