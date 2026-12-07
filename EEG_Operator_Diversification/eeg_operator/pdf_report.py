"""Readable report PDF fallback when a TeX installation is unavailable."""
from pathlib import Path
import re
from xml.sax.saxutils import escape


def render_pdf(folder):
    try:
        from reportlab.lib import colors
        from reportlab.lib.enums import TA_LEFT
        from reportlab.lib.pagesizes import letter
        from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
        from reportlab.pdfbase import pdfmetrics
        from reportlab.pdfbase.ttfonts import TTFont
        from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak, Image, KeepTogether
    except ImportError:
        return False
    folder = Path(folder)
    styles = getSampleStyleSheet()
    font = "Helvetica"
    bold = "Helvetica-Bold"
    normal_font = Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")
    bold_font = normal_font.with_name("DejaVuSans-Bold.ttf")
    if normal_font.exists() and bold_font.exists():
        pdfmetrics.registerFont(TTFont("ReportSans", str(normal_font)))
        pdfmetrics.registerFont(TTFont("ReportSansBold", str(bold_font)))
        pdfmetrics.registerFontFamily("ReportSans", normal="ReportSans", bold="ReportSansBold", italic="ReportSans", boldItalic="ReportSansBold")
        font, bold = "ReportSans", "ReportSansBold"
    navy = colors.HexColor("#16344b")
    styles.add(ParagraphStyle(name="ReportTitle", fontName=bold, fontSize=21, leading=27, textColor=navy, spaceAfter=13))
    styles.add(ParagraphStyle(name="ReportBody", fontName=font, fontSize=9, leading=13.4, spaceAfter=8))
    styles.add(ParagraphStyle(name="ReportSection", fontName=bold, fontSize=12, leading=16, textColor=navy, spaceBefore=13, spaceAfter=7, keepWithNext=True))
    styles.add(ParagraphStyle(name="ReportCell", fontName=font, fontSize=7, leading=9, spaceAfter=0))
    styles.add(ParagraphStyle(name="ReportCaption", fontName=font, fontSize=8, leading=11, textColor=colors.HexColor("#425b6c"), spaceAfter=13))
    styles.add(ParagraphStyle(name="ReportSmall", fontName=font, fontSize=8, leading=11, textColor=colors.HexColor("#526a7c"), spaceAfter=7))
    pdf = folder / "PRELIMINARY_PAPER.pdf"
    doc = SimpleDocTemplate(str(pdf), pagesize=letter, leftMargin=48, rightMargin=48, topMargin=48, bottomMargin=43,
                            title="Small-data Fourier neural operators for controlled EEG corruption removal",
                            author="Nourchene Bargaoui")
    def markup(text):
        text = escape(text).replace("−", "-").replace("–", "-")
        text = re.sub(r"`([^`]+)`", r"<font color='#365c75'>\1</font>", text)
        text = re.sub(r"\*\*([^*]+)\*\*", r"<b>\1</b>", text)
        return text
    story = []
    lines = (folder / "PRELIMINARY_REPORT.md").read_text().splitlines()
    references = []
    if "## References" in lines:
        index = lines.index("## References")
        references, lines = lines[index+1:], lines[:index]
    i = 0
    while i < len(lines):
        line = lines[i]
        if not line.strip():
            i += 1
            continue
        if line.startswith("# "):
            story.append(Paragraph(markup(line[2:]), styles["ReportTitle"]))
            story.append(Paragraph("Nourchene Bargaoui | Preliminary research homework | 30 November 2026", styles["ReportSmall"]))
        elif line == "## Figures":
            # The report already appends all six figures with full captions.
            # Avoid a repeated filename inventory taking a separate text page.
            while i + 1 < len(lines) and not lines[i+1].startswith("## "):
                i += 1
        elif line.startswith("## "):
            story.append(Paragraph(markup(line[3:]), styles["ReportSection"]))
        elif line.startswith("|"):
            table_rows = []
            while i < len(lines) and lines[i].startswith("|"):
                cells = [c.strip() for c in lines[i].strip("|").split("|")]
                if not all(re.fullmatch(r"[-: ]+", c) for c in cells):
                    table_rows.append([Paragraph(markup(c), styles["ReportCell"]) for c in cells])
                i += 1
            widths = [150, 48, 126, 60, 60, 72] if len(table_rows[0]) == 6 else None
            table = Table(table_rows, colWidths=widths, repeatRows=1, hAlign="LEFT")
            table.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e8f0f5")),
                ("VALIGN", (0, 0), (-1, -1), "TOP"), ("LINEBELOW", (0, 0), (-1, 0), .7, navy),
                ("LINEBELOW", (0, -1), (-1, -1), .5, colors.HexColor("#acbec9")),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f6f9fb")]),
                ("LEFTPADDING", (0, 0), (-1, -1), 5), ("RIGHTPADDING", (0, 0), (-1, -1), 5),
                ("TOPPADDING", (0, 0), (-1, -1), 6), ("BOTTOMPADDING", (0, 0), (-1, -1), 6)]))
            story.extend([table, Spacer(1, 12)])
            continue
        elif not line.startswith("Preliminary research homework"):
            story.append(Paragraph(markup(line), styles["ReportBody"]))
        i += 1
    captions = [
        ("figure_1_main_results", "Figure 1. Primary reconstruction result. Intervals resample eight participant averages, conditional on fitted models and fixed corruption views."),
        ("figure_2_noise_robustness", "Figure 2. Gaussian, impulsive and drift corruption at all three SNR levels. Shaded intervals are conditional participant-bootstrap intervals."),
        ("figure_3_component_ablations", "Figure 3. Component ablations. All models receive the same optimization budget; parameter counts change when modules are removed."),
        ("figure_4_waveform_and_spectrum", "Figure 4. The fixed first evaluation window at Gaussian 5 dB corruption. The example is preselected rather than chosen for favorable performance."),
        ("figure_5_learning_curves", "Figure 5. Validation learning curves. Shaded ranges show the minimum and maximum across three seeds, not confidence intervals."),
        ("figure_6_study_overview", "Figure 6. Study overview, inference pipeline and fixed participant separation. The observed target is not asserted to be artifact-free EEG.")]
    from PIL import Image as PILImage
    for j in range(0, len(captions), 2):
        story.append(PageBreak())
        story.append(Paragraph("Research figures", styles["ReportSection"]))
        for name, caption in captions[j:j+2]:
            path = folder / "figures" / (name + ".png")
            with PILImage.open(path) as image:
                width, height = image.size
            display_width = doc.width
            display_height = height * display_width / width
            if display_height > 275:
                display_width *= 275 / display_height
                display_height = 275
            story.append(KeepTogether([Image(str(path), width=display_width, height=display_height),
                                      Paragraph(caption, styles["ReportCaption"])]))
    if references:
        story.append(Paragraph("References", styles["ReportSection"]))
        for line in references:
            if line.strip():
                story.append(Paragraph(markup(line), styles["ReportSmall"]))
    def footer(canvas, doc):
        canvas.saveState()
        canvas.setStrokeColor(colors.HexColor("#cad7df")); canvas.line(48, 31, 564, 31)
        canvas.setFont(font, 7); canvas.setFillColor(colors.HexColor("#567083"))
        canvas.drawString(48, 20, "SAM40 | Controlled added-corruption reconstruction | Preliminary study")
        canvas.drawRightString(564, 20, str(doc.page))
        canvas.restoreState()
    doc.build(story, onFirstPage=footer, onLaterPages=footer)
    return True
