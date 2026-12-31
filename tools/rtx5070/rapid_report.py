"""Typeset the result narrative and append the vector budget figure without rasterizing it."""

from __future__ import annotations

import csv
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

ROOT = Path("../rapid_study")
TARGET = ROOT / "SPLIT_V_Policy_Optimization_5070.pdf"
WIDTH, HEIGHT = A4
X = 44.0
SPAN = WIDTH - 2 * X
DARK, TEXT, TEAL, GREY = "#142F49", "#19394D", "#006C61", "#48647C"
HEADINGS = ("RESULTS", "TRADE-OFFS", "IMPLEMENTATION", "PROTOCOL", "AUDIT")
COLS = {"Implementation":[31,15,15,15,24],"Policy":[32,19,18,15,16],
        "Batch":[11,14,19,18,18,20], "Method":[27,13,13,14,18,15],
        "Dataset":[27,18,17,18,20], "Comparison":[36,17,18,15,14]}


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
    label(c, WIDTH-X-33, 26, f"{i+1:02d} / 07", 8.5, TEAL, "SB")


def table(c: Canvas, block: str, top: float, h: float) -> float:
    data = [[k.strip() for k in row.strip("|").split("|")] for row in block.splitlines()]
    head, _, *body = data
    percents = COLS[head[0]]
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
    if y + 9 < 50:
        raise ValueError(f"Page {index+1} extends into footer")
    c.showPage()


CASES = (("ucf101","UCF101",7),("hmdb51","HMDB51",7),("ssv2","SSv2",4))
BATCHES = ("1","8","32")
METHODS = (("rapid_full","Full, variable"),("sparse","Compact, variable"),
           ("quota","Compact, fixed"),("quota_full","Full, fixed"))
RED = "#963E2C"
Row = dict[str,str]
Cells = dict[tuple[str,int,str,str],Row]


def center(c: Canvas,x: float,y: float,value: str,size: float,shade: str,face: str) -> None:
    label(c,x-pdfmetrics.stringWidth(value,face,size)/2,y,value,size,shade,face)


def chart_header(c: Canvas,title: str,note: str) -> None:
    label(c,36,616,"SPLIT-V     /     RTX 5070     /     18 TOKEN TARGETS     /     3 SEEDS",10,TEAL,"SB")
    label(c,36,578,title,23,DARK,"SB")
    label(c,36,555,note,11,GREY,"S")


def row_info(c: Canvas,cells: Cells) -> list[tuple[str,int,float]]:
    center(c,77,503,"Dataset",10,DARK,"SB")
    center(c,155,503,"Target",10,DARK,"SB")
    out: list[tuple[str,int,float]] = []
    y = 477.
    for case,name,n in CASES:
        c.setFillColor(HexColor("#CCDEE6"))
        c.rect(35,y+15,892,0.75,fill=1,stroke=0)
        label(c,39,y,name,11,DARK,"SB")
        label(c,39,y-19,{"ucf101":"Split 1","hmdb51":"3 splits","ssv2":"Validation"}[case],8.5,GREY,"S")
        for i in range(n):
            r = cells[case,i,"quota","1"]
            center(c,155,y,f"{100*float(r['fraction']):.1f}%",10,DARK,"SB")
            out.append((case,i,y))
            y -= 20.
        y -= 7.
    return out


def heat(c: Canvas,r: Row,x: float,y: float,width: float) -> None:
    saved = float(r["rapid_rlt_saved_pct"])
    bg = ("#BDE4DB" if saved>10 else "#DFF2ED") if saved>0 else "#F9E7E2"
    c.setFillColor(HexColor(bg))
    c.setStrokeColor(HexColor(TEAL))
    c.setLineWidth(1.7)
    c.rect(x-width/2+1,y-5,width-2,18.3,fill=1,stroke=int(r["passes"]=="True"))
    center(c,x,y,f"{saved:+.2f}%",9.6 if width>75 else 9.15,TEAL if saved>0 else RED,"SB")


def interval(c: Canvas,r: Row,base: str,x: float,y: float) -> None:
    delta,lo,hi = [float(r[base+"_"+key]) for key in ("gap_pp","lo_pp","hi_pp")]
    center(c,x-51,y,f"{delta:+.2f}",10.1,TEAL if delta>=0 else RED,"SB")
    center(c,x+20,y,f"[{lo:+.2f}, {hi:+.2f}]",9.2,TEXT,"S")


def student(c: Canvas,cells: Cells) -> None:
    chart_header(c,"Fixed-count compact SPLIT-V against accelerated RLT",
                 "Accuracy uses the full evaluation sets. Time savings use 448 matched clips per split. Positive differences favor SPLIT-V.")
    for x,head,sub in ((242,"Mean tokens","SPLIT-V / RLT"),(385,"Top-1 vs RLT","Points and 95% interval"),
                       (564,"Top-1 vs prior SPLIT-V","Points and 95% interval"),(796,"Model time saved vs RLT","")):
        center(c,x,522,head,10.7,DARK,"SB")
        center(c,x,503,sub,9.1,GREY,"S")
    for j,bs in enumerate(BATCHES):
        center(c,705+88*j,503,"Batch "+bs,9.6,GREY,"SB")
    for case,t,y in row_info(c,cells):
        r = cells[case,t,"quota","1"]
        base = cells[case,t,"rapid_rlt","1"]
        center(c,242,y,f"{float(r['tokens']):,.1f} / {float(base['tokens']):,.1f}",9.1,TEXT,"S")
        interval(c,r,"rapid_rlt",385,y)
        interval(c,r,"lean",564,y)
        for j,bs in enumerate(BATCHES):
            heat(c,cells[case,t,"quota",bs],705+88*j,y,88)
    label(c,36,74,"Outlines require every paired timing repeat to be faster and both lower accuracy bounds to be at least zero.",10.6,DARK,"SB")
    label(c,36,52,"Nominal targets were fixed on training data. HMDB51 shows means across three splits. Each fixed policy uses an integer count per clip.",9.5,GREY,"S")
    label(c,36,33,"Intervals are pointwise paired bootstrap estimates. Full-set accuracy is shared across batch columns. Small gaps are sensitive to desktop activity.",9.5,GREY,"S")
    c.showPage()


def all_times(c: Canvas,cells: Cells) -> None:
    chart_header(c,"Speed across all four SPLIT-V candidates",
                 "Percent of accelerated RLT model time saved. Red values mean slower inference. Darker green marks savings above 10%.")
    for i,(_,name) in enumerate(METHODS):
        center(c,287+182*i,522,name,11,DARK,"SB")
        for j,bs in enumerate(BATCHES):
            center(c,227+182*i+60*j,503,"Batch "+bs,9.2,GREY,"SB")
    for case,t,y in row_info(c,cells):
        for i,(m,_) in enumerate(METHODS):
            for j,bs in enumerate(BATCHES):
                heat(c,cells[case,t,m,bs],227+182*i+60*j,y,60)
    label(c,36,74,"Three method and batch combinations passed both checks. The outlined cells all use the 25% SSv2 target.",10.5,DARK,"SB")
    label(c,36,52,"The four column groups are separate implementations. Each cell averages three-repeat medians across seeds and, for HMDB51, splits.",9.5,GREY,"S")
    label(c,36,33,"Times cover embeddings through top-1 on a shared Windows desktop. Decode, transfers, normalization and graph setup are excluded.",9.5,GREY,"S")
    c.showPage()


def main() -> None:
    for name, file in [("S", "segoeui.ttf"), ("SB", "segoeuib.ttf")]:
        pdfmetrics.registerFont(TTFont(name,str(Path("C:/Windows/Fonts") / file)))
    pdfmetrics.registerFontFamily("S",normal="S",bold="SB")
    with (ROOT/"comparison.csv").open(encoding="utf-8") as f:
        cells = {(r["case"],int(r["target"]),r["family"],r["bs"]):r for r in csv.DictReader(f)}
    if len(cells)!=378:
        raise ValueError("Incomplete comparisons")
    figures = BytesIO()
    c = Canvas(figures,pagesize=(960,650),pageCompression=1)
    student(c,cells)
    all_times(c,cells)
    c.save()
    figures.seek(0)
    body = (ROOT/"report.md").read_text(encoding="utf-8").split("\n## Evidence index")[0]
    title,*sections = body.split("\n## ")
    if len(sections)!=len(HEADINGS):
        raise ValueError("Missing report sections")
    raw = BytesIO()
    c = Canvas(raw,pagesize=A4,pageCompression=1)
    for i,page in enumerate(sections):
        draw_page(c,page,i)
    c.save()
    raw.seek(0)
    writer = PdfWriter()
    writer.append(PdfReader(raw))
    writer.append(PdfReader(figures))
    writer.add_metadata({"/Title":title.strip("# \n"),"/Subject":"Matched policy comparison on three video datasets"})
    for i,section in enumerate(sections):
        writer.add_outline_item(section.splitlines()[0],i)
    writer.add_outline_item("Fixed compact accuracy and model time",5)
    writer.add_outline_item("All matched timings",6)
    writer.write(str(TARGET))
    out = PdfReader(TARGET)
    if len(out.pages)!=7:
        raise ValueError("Report should have seven pages")
    for page,key in zip(out.pages,["47","392","0.069","6,048","16","Fixed-count","four"],strict=True):
        if key not in page.extract_text():
            raise ValueError(f"Missing PDF value {key}")


if __name__=="__main__":
    main()
