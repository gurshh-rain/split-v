"""Typeset the result narrative and append the vector budget figure without rasterizing it."""

from __future__ import annotations

import re
from io import BytesIO
from pathlib import Path
from xml.sax.saxutils import escape

from pypdf import PdfReader, PdfWriter
from reportlab.lib.colors import HexColor
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas
from reportlab.platypus import Paragraph

ROOT = Path("../lean_study")
TARGET = ROOT / "SPLIT_V_Three_Datasets_RTX5070.pdf"
WIDTH, HEIGHT = A4
X = 44.0
SPAN = WIDTH - 2 * X
DARK, TEXT, TEAL, GREY = "#142F49", "#19394D", "#006C61", "#48647C"
HEADINGS = ("RESULTS", "LATENCY", "METHODS", "MEASUREMENT", "VERIFICATION")
COLS = { "Dataset": [23, 22, 14, 25, 16], "Batch": [15, 21, 21, 21, 22],
         "Implementation": [25, 15, 13, 12, 20, 15], "Selector, ms per clip": [40, 20, 20, 20] }


def label(c: Canvas, x: float, y: float, body: str, size: float, shade: str, font: str) -> None:
    c.setFont(font, size)
    c.setFillColor(HexColor(shade))
    c.drawString(x, y, body)


def page_header(c: Canvas, title: str, i: int) -> None:
    c.setFillColor(HexColor(TEAL))
    c.rect(X, HEIGHT-43, 15, 9, stroke=0, fill=1)
    label(c, X+23, HEIGHT-43, "SPLIT-V     /     RTX 5070     /     " + HEADINGS[i], 9.1, TEAL, "SB")
    label(c, WIDTH-X-76, HEIGHT-43, "30 DEC 2026", 9.1, GREY, "SB")
    label(c, X, HEIGHT-85, title, 24.0, DARK, "SB")
    c.setStrokeColor(HexColor("#CBDAE4"))
    c.line(X, 43, WIDTH-X, 43)
    label(c, X, 26, "SPLIT-V     /     Three datasets, three seeds, seven implementations", 8.5, GREY, "S")
    label(c, WIDTH-X-33, 26, f"{i+1:02d} / 06", 8.5, TEAL, "SB")


def table(c: Canvas, block: str, top: float, h: float) -> float:
    data = [[k.strip() for k in row.strip("|").split("|")] for row in block.splitlines()]
    head, _, *body = data
    percents = [12, 27, 27, 34] if len(head) == 4 and head[0] == "Batch" else COLS[head[0]]
    for i, row in enumerate([head, *body]):
        fill = DARK if not i else ("#E9F2F5" if i % 2 else "#F5F8FA")
        c.setFillColor(HexColor(fill))
        c.rect(X, top - h, SPAN, h, fill=1, stroke=0)
        x = X
        for j, (item, pct) in enumerate(zip(row, percents, strict=True)):
            size = 9.35 if i else 9.0
            font = "S" if i and j else "SB"
            length = pdfmetrics.stringWidth(item, font, size)
            col = SPAN * pct / 100
            if length > col - 10:
                raise ValueError(f"Text exceeds column at {item}")
            offset = 8 if j == 0 else col - 8 - length
            label(c, x + offset, top-h*.5-3.2, item, size, TEXT if i else "#FFFFFF", font)
            x += col
        top -= h
    return top - 12


def draw_page(c: Canvas, text: str, index: int) -> None:
    title, *blocks = text.strip().split("\n\n")
    page_header(c, title, index)
    y = HEIGHT - 104
    size, leading, row = [(10.8,15.0,21.0), (10.8,15.0,21.0), (11,15.4,21.0),
                          (10.9,15.3,22.0), (10.9,15.3,22.0)][index]
    for block in blocks:
        if block.startswith("### "):
            label(c, X, y-14, block[4:], 13.2, TEAL, "SB")
            y -= 22.5
        elif block.startswith("|"):
            y = table(c, block, y - 2, row)
        else:
            style = ParagraphStyle("text", fontName="S", textColor=HexColor(TEXT), fontSize=size,
                                   leading=leading, splitLongWords=False)
            rich = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", escape(block))
            entry = Paragraph(rich, style)
            _, height = entry.wrap(SPAN, HEIGHT)
            y -= height
            entry.drawOn(c, X, y)
            y -= 9.0
    print({"page": index + 1, "end": round(y + 9, 1)})
    c.showPage()


def main() -> None:
    for name, file in [("S", "segoeui.ttf"), ("SB", "segoeuib.ttf")]:
        pdfmetrics.registerFont(TTFont(name, str(Path("C:/Windows/Fonts") / file)))
    pdfmetrics.registerFontFamily("S", normal="S", bold="SB")
    body = (ROOT / "report.md").read_text(encoding="utf-8").split("\n## Evidence index")[0]
    title, *sections = body.split("\n## ")
    if len(sections) != len(HEADINGS):
        raise ValueError("Missing study section")
    raw = BytesIO()
    c = Canvas(raw, pagesize=A4, pageCompression=1)
    for i, page in enumerate(sections):
        draw_page(c, page, i)
    c.save()
    raw.seek(0)
    writer = PdfWriter()
    writer.append(PdfReader(raw))
    writer.append(str(ROOT / "sweep.pdf"))
    writer.add_metadata({"/Title": title.strip("# \n"), "/Subject": "Three-dataset evaluation of SPLIT-V and RLT"})
    for i, section in enumerate(sections):
        writer.add_outline_item(section.splitlines()[0], i)
    writer.add_outline_item("Budget sweep", 5)
    writer.write(str(TARGET))
    pdf = PdfReader(TARGET)
    expected = ["94.602%", "0.293", "2,048", "6,048", "185,477,544", "Something"]
    if len(pdf.pages) != len(expected):
        raise ValueError("Wrong PDF length")
    for page, phrase in zip(pdf.pages, expected, strict=True):
        if phrase not in page.extract_text():
            raise ValueError(f"Missing PDF evidence {phrase}")


if __name__ == "__main__":
    main()
