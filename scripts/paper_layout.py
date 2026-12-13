"""Restrained journal-style typesetting for the ABIL methods report."""

import html
import re
from pathlib import Path

from pypdf import PdfReader
from reportlab.lib import colors
from reportlab.lib.enums import TA_JUSTIFY, TA_LEFT, TA_RIGHT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import (
    Image,
    KeepTogether,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

RESEARCH = Path(__file__).resolve().parents[1] / "research"


def markup(text):
    text = html.escape(text)
    text = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", text)
    text = re.sub(r"`(.+?)`", r'<font name="Courier" size="8">\1</font>', text)
    text = re.sub(r"^(Figure \d+\.|Table \d+\.)", r"<b>\1</b>", text)
    return re.sub(r"(https://[^\s<]+)", r'<link href="\1" color="#263f58">\1</link>', text)


def make_pdf(text, output):
    width = A4[0] - 112
    base = dict(
        fontName="Times-Roman",
        fontSize=10.5,
        leading=13.5,
        textColor=colors.HexColor("#171717"),
        spaceAfter=6,
        alignment=TA_JUSTIFY,
        allowWidows=0,
        allowOrphans=0,
    )
    styles = {"body": ParagraphStyle("body", **base)}
    for name, changes in {
        "title": dict(
            fontName="Times-Bold",
            fontSize=21,
            leading=23.5,
            spaceAfter=11,
            alignment=TA_LEFT,
            keepWithNext=True,
        ),
        "meta": dict(
            fontName="Helvetica",
            fontSize=8.5,
            leading=11,
            spaceAfter=4,
            alignment=TA_LEFT,
            textColor=colors.HexColor("#505050"),
            keepWithNext=True,
        ),
        "h1": dict(
            fontName="Times-Bold",
            fontSize=12,
            leading=15,
            spaceBefore=12,
            spaceAfter=5,
            alignment=TA_LEFT,
            keepWithNext=True,
        ),
        "h2": dict(
            fontName="Times-Bold",
            fontSize=10.5,
            leading=13.5,
            spaceBefore=7,
            spaceAfter=4,
            alignment=TA_LEFT,
            keepWithNext=True,
        ),
        "abstract": dict(fontSize=10, leading=12.5, leftIndent=10, rightIndent=10, spaceAfter=9),
        "caption": dict(fontSize=9, leading=11.3, spaceAfter=9, alignment=TA_LEFT),
        "table": dict(fontSize=9, leading=11, alignment=TA_RIGHT, spaceAfter=0),
        "table_header": dict(
            fontName="Times-Bold", fontSize=9, leading=11, alignment=TA_RIGHT, spaceAfter=0
        ),
        "reference": dict(
            fontSize=9,
            leading=11.5,
            spaceAfter=5,
            leftIndent=12,
            firstLineIndent=-12,
            alignment=TA_LEFT,
        ),
    }.items():
        styles[name] = ParagraphStyle(name, **(base | changes))
    blocks = [block.strip() for block in text.split("\n\n") if block.strip()]
    story = []
    section = ""
    for block in blocks:
        if block.startswith("!["):
            path = re.search(r"\]\((.+?)\)", block).group(1)
            im = Image(str(RESEARCH / path))
            scale = min(width / im.imageWidth, 280 / im.imageHeight)
            im.drawWidth, im.drawHeight = im.imageWidth * scale, im.imageHeight * scale
            im.keepWithNext = True
            after = Spacer(1, 5)
            after.keepWithNext = True
            story.extend([Spacer(1, 5), im, after])
        elif block.startswith("|"):
            rows = [
                line.strip().strip("|").split("|")
                for line in block.splitlines()
                if not re.match(r"^\|[\s:|\-]+\|$", line)
            ]
            cells = [
                [
                    Paragraph(markup(c.strip()), styles["table_header" if i == 0 else "table"])
                    for c in row
                ]
                for i, row in enumerate(rows)
            ]
            table = Table(cells, colWidths=[width / 6] * 6, repeatRows=1, splitByRow=0)
            table.setStyle(
                TableStyle(
                    [
                        ("LINEABOVE", (0, 0), (-1, 0), 0.8, colors.black),
                        ("LINEBELOW", (0, 0), (-1, 0), 0.4, colors.black),
                        ("LINEBELOW", (0, -1), (-1, -1), 0.8, colors.black),
                        ("VALIGN", (0, 0), (-1, -1), "TOP"),
                        ("TOPPADDING", (0, 0), (-1, -1), 5),
                        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
                    ]
                )
            )
            table.keepWithNext = True
            after = Spacer(1, 5)
            after.keepWithNext = True
            if story and getattr(getattr(story[-1], "style", None), "name", None) == "h2":
                heading = story.pop()
                story.extend([KeepTogether([heading, table]), after])
            else:
                story.extend([table, after])
        elif block.startswith("# "):
            story.append(Paragraph(markup(block[2:]), styles["title"]))
        elif block.startswith("## "):
            section = block[3:]
            if section == "3. Results":
                story.append(PageBreak())
            story.append(Paragraph(markup(section), styles["h1"]))
        elif block.startswith("### "):
            story.append(Paragraph(markup(block[4:]), styles["h2"]))
        else:
            style = (
                "meta"
                if not section
                else "abstract"
                if section == "Abstract"
                else "reference"
                if section == "References"
                else "caption"
                if re.match(r"^(Figure|Table) \d+\.", block)
                else "body"
            )
            story.append(Paragraph(markup(block.replace("\n", " ")), styles[style]))

    def furniture(canvas, doc):
        canvas.saveState()
        canvas.setFillColor(colors.HexColor("#555555"))
        canvas.setFont("Helvetica", 7.5)
        if doc.page > 1:
            canvas.drawString(56, A4[1] - 28, "PREPROCESSING BIAS IN ANIMAL TRACKING")
            canvas.drawRightString(A4[0] - 56, A4[1] - 28, "ABIL · Methods report")
        canvas.setFont("Times-Roman", 9)
        canvas.drawCentredString(A4[0] / 2, 27, str(doc.page))
        canvas.restoreState()

    SimpleDocTemplate(
        str(output),
        pagesize=A4,
        rightMargin=56,
        leftMargin=56,
        topMargin=48,
        bottomMargin=46,
        title="Preprocessing bias in animal tracking: a simulation study with ABIL",
        author="Animal Behavior Intelligence Lab / Abhi190702",
    ).build(story, onFirstPage=furniture, onLaterPages=furniture)
    reader = PdfReader(output)
    extracted = "\n".join(page.extract_text() for page in reader.pages)
    for required in ["Abstract", "2. Methods", "3. Results", "4. Discussion", "References"]:
        if required not in extracted:
            raise ValueError(f"Missing manuscript section: {required}")
    if "{{" in extracted:
        raise ValueError("Unresolved manuscript placeholders")
    return len(reader.pages)
