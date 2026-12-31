"""ReportLab typesetting and vector figure placement for the separate RTX 5070 study."""

from __future__ import annotations

import csv
import io
import json
from pathlib import Path
from typing import NamedTuple

from pypdf import PdfReader, PdfWriter, Transformation
from reportlab.lib.colors import HexColor
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas
from reportlab.platypus import Paragraph

WORK = Path(__file__).resolve().parent
OUT = WORK.parent / "outputs"
RUN = OUT / "results/runs/rtx5070"
FIG = OUT / "figures"
W, H, X = 612.0, 792.0, 57.0
B = W - X * 2
INK = "#132B43"
DARK = "#213349"
MUTED = "#455F74"
ACCENT = "#155AA9"
TEAL = "#006C60"
LINE = "#C7D3DF"


class Prose(NamedTuple):
    text: str
    style: str


class Chart(NamedTuple):
    stem: str
    caption: str


class Table(NamedTuple):
    caption: str
    headings: list[str]
    data: list[list[str]]
    size: float


class Sheet(NamedTuple):
    section: str
    name: str
    title: str
    elements: list[Prose | Table | Chart]


class Place(NamedTuple):
    file: Path
    y: float
    scale: float


def load(path: str) -> dict:
    return json.loads((RUN / path).read_text(encoding="utf-8-sig"))


def rows(path: str) -> list[dict[str, str]]:
    with (RUN / path).open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def signed(value: float) -> str:
    return "0.000" if round(value, 3) == 0 else f"{value:+.3f}".replace("-", "−")


def estimate(x: dict[str, float]) -> str:
    return f"{signed(x['mean'])} [{signed(x['lo'])}, {signed(x['hi'])}]"


def register() -> None:
    fonts = Path("C:/Windows/Fonts")
    for name, face in (("Book", "cambria.ttc"), ("Strong", "cambriab.ttf"), ("Italic", "cambriai.ttf"),
                       ("Sans", "segoeui.ttf"), ("SansB", "seguisb.ttf"), ("Bold", "segoeuib.ttf")):
        pdfmetrics.registerFont(TTFont(name, str(fonts / face)))
    pdfmetrics.registerFontFamily("Book", normal="Book", bold="Strong", italic="Italic", boldItalic="Strong")
    pdfmetrics.registerFontFamily("Sans", normal="Sans", bold="SansB", italic="Sans", boldItalic="SansB")


def p(contents: str) -> Prose:
    return Prose(contents, "p")


def lead(contents: str) -> Prose:
    return Prose(contents, "lead")


def h(contents: str) -> Prose:
    return Prose(contents, "h")


def note(contents: str) -> Prose:
    return Prose(contents, "note")


def tab(caption: str, header: str, body: list[list[str]]) -> Table:
    return Table(caption, header.split("|"), body, 9.6)


def small(caption: str, header: str, body: list[list[str]]) -> Table:
    return Table(caption, header.split("|"), body, 8.9)


def line(cv: Canvas, x: float, y: float, right: float, color: str, thickness: float) -> None:
    cv.setStrokeColor(HexColor(color))
    cv.setLineWidth(thickness)
    cv.line(x, y, right, y)


def text(cv: Canvas, x: float, y: float, words: str, face: str, pts: float, color: str) -> None:
    cv.setFillColor(HexColor(color))
    cv.setFont(face, pts)
    cv.drawString(x, y, words)


def right(cv: Canvas, x: float, y: float, words: str, face: str, pts: float, color: str) -> None:
    text(cv, x - pdfmetrics.stringWidth(words, face, pts), y, words, face, pts, color)


def paragraph(cv: Canvas, body: Prose, top: float) -> float:
    specs = {"title": ("Strong", 24, 28.5, 0, 10, INK), "lead": ("Book", 13, 17.2, 0, 11, INK),
             "p": ("Book", 11.4, 15.0, 0, 9, DARK), "h": ("SansB", 12.2, 15.5, 4, 5, TEAL),
             "note": ("Sans", 9.4, 12.8, 0, 10, MUTED), "table": ("Sans", 9.8, 13, 4, 5, INK),
             "caption": ("Sans", 9.6, 12.9, 4, 12, MUTED), "reference": ("Sans", 9.9, 13.5, 0, 9, DARK)}
    face, pt, lh, before, after, col = specs[body.style]
    style = ParagraphStyle(body.style, fontName=face, fontSize=pt, leading=lh, textColor=HexColor(col),
                           alignment=TA_LEFT, splitLongWords=False)
    block = Paragraph(body.text, style)
    _, height = block.wrap(B, 800)
    block.drawOn(cv, X, top - before - height)
    return top - before - height - after


def table(cv: Canvas, spec: Table, top: float, no: int) -> float:
    caption = f'<font color="{ACCENT}"><b>Table {no}.</b></font> {spec.caption}'
    y = paragraph(cv, Prose(caption, "table"), top)
    pts = spec.size
    items = [spec.headings] + spec.data
    if not spec.data or not all(len(row) == len(spec.headings) for row in items):
        raise ValueError(f"Malformed Table {no} in {spec.caption}")
    widths = [max(pdfmetrics.stringWidth(word, "SansB" if i == 0 else "Sans", pts)
                  for i, word in enumerate(col)) + 11 for col in zip(*items, strict=True)]
    slack = B - sum(widths)
    if slack < 0:
        raise ValueError(f"Table {no} ({spec.caption}) exceeds available width by {-slack:.1f} points")
    widths = [v + slack * (0.32 if idx == 0 else 0.68/(len(widths)-1)) for idx, v in enumerate(widths)]
    height = pts + 9.6
    for ri, row in enumerate(items):
        if ri % 2 == 0:
            cv.setFillColor(HexColor("#E4EDF6" if ri == 0 else "#F3F7FA"))
            cv.rect(X, y - height, B, height, fill=1, stroke=0)
        x = X
        for j, word in enumerate(row):
            face = "SansB" if ri == 0 else "Sans"
            color = INK if ri == 0 else DARK
            if j == 0:
                text(cv, x + 5, y - height * .5 - .33 * pts, word, face, pts, color)
            else:
                right(cv, x + widths[j] - 5, y - height * .5 - .33 * pts, word, face, pts, color)
            x += widths[j]
        y -= height
    line(cv, X, y, W-X, LINE, .7)
    return y - 10


def figure(cv: Canvas, item: Chart, top: float, no: int) -> tuple[float, Place]:
    file = FIG / f"{item.stem}.pdf"
    page = PdfReader(file).pages[0]
    scale = 472 / float(page.mediabox.width)
    y = top - float(page.mediabox.height) * scale - 3
    caption = f'<font color="{ACCENT}"><b>Figure {no}.</b></font> {item.caption}'
    return paragraph(cv, Prose(caption, "caption"), y), Place(file, y, scale)


def furniture(cv: Canvas, spec: Sheet, page: int, total: int) -> None:
    text(cv, X, 756, "SPLIT-V    /    RTX 5070", "Bold", 9.2, ACCENT)
    right(cv, W-X, 756, "VIDEO TRANSFORMERS     •     EXPERIMENTAL RESULTS", "SansB", 8.6, MUTED)
    line(cv, X, 746, W-X, LINE, .8)
    text(cv, X, 718, f"{spec.section}     {spec.name.upper()}", "Bold", 10, TEAL)
    line(cv, X, 46, W-X, LINE, .8)
    text(cv, X, 28, "SPLIT-V     /     Single-GPU study", "Sans", 8.8, MUTED)
    right(cv, W-X, 28, f"{page:02d}    /    {total:02d}", "SansB", 9.2, INK)


def build(sheets: list[Sheet], dest: Path) -> None:
    register()
    stream = io.BytesIO()
    cv = Canvas(stream, pagesize=(W, H), pageCompression=1)
    placements: list[list[Place]] = []
    tn, fn = 0, 0
    for i, page in enumerate(sheets, start=1):
        furniture(cv, page, i, len(sheets))
        y = paragraph(cv, Prose(page.title, "title"), 705)
        charts: list[Place] = []
        for elem in page.elements:
            if isinstance(elem, Table):
                tn += 1
                y = table(cv, elem, y, tn)
            elif isinstance(elem, Chart):
                fn += 1
                y, pos = figure(cv, elem, y, fn)
                charts.append(pos)
            else:
                y = paragraph(cv, elem, y)
        print(f"Page {i:02d}    y={y:5.1f}    {page.title}")
        if y < 51:
            raise ValueError(f"Content extends too low on page {i}: {y:.1f}")
        placements.append(charts)
        cv.showPage()
    cv.save()
    source = PdfReader(stream)
    out = PdfWriter()
    for i, (sheet, places) in enumerate(zip(sheets, placements, strict=True)):
        target = out.add_page(source.pages[i])
        for place in places:
            fig = PdfReader(place.file).pages[0]
            target.merge_transformed_page(fig, Transformation().scale(place.scale).translate((W-472)*.5, place.y))
        out.add_outline_item(f"{sheet.section}   {sheet.title}", i)
    out.add_metadata({"/Title": "SPLIT-V on the RTX 5070", "/Subject": "Reproduction, transfer and measured video inference costs"})
    with dest.open("wb") as output:
        out.write(output)
    print(f"{len(sheets)} pages, {tn} tables, {fn} figures")
