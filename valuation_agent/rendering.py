"""Write titled sections of text, tables and charts as a Word document or a PDF."""

from __future__ import annotations

import io
import threading
from calendar import monthrange
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from xml.sax.saxutils import escape

from . import charts

DISCLAIMER = ("For education and research only. Not investment advice. Consult a SEBI-registered "
              "adviser before investing.")


@dataclass
class Table:
    header: list[str]
    rows: list[list[str]]
    words: tuple[int, ...] = ()  # columns of prose, which are wider and left-aligned


@dataclass
class Section:
    title: str
    blocks: list = field(default_factory=list)  # str, list[str] (bullets), Table or bytes (PNG)


@dataclass
class Report:
    title: str
    headline: str
    sections: list[Section]
    footer: str


def for_page(sections: list[Section]) -> list[dict]:
    """The same content as JSON-ready blocks for the web page. Charts are PNG bytes in hexadecimal."""
    blocks = []
    for s in sections:
        for b in s.blocks:
            kind = "text" if isinstance(b, str) else "chart" if isinstance(b, bytes) else "table" if isinstance(b, Table) else "list"
            blocks.append({"section": s.title, "kind": kind, "body": b.hex() if kind == "chart" else
                           {"header": b.header, "rows": b.rows, "words": list(b.words)} if kind == "table" else b})
    return blocks


def pct(x: float | None, digits: int = 1) -> str:
    return "n/a" if x is None else f"{x:.{digits}%}"


def signed(x: float | None) -> str:
    return "n/a" if x is None else f"{x:+.0%}"


def amount(x: float | None) -> str:
    return "" if x is None else f"{x:,.2f}" if abs(x) < 1000 else f"{x:,.0f}"


def rupees(x: float) -> str:
    return f"{x:,.0f}" if x >= 1000 else f"{x:,.1f}" if x >= 100 else f"{x:,.2f}"


def months_on(day: date, months: int) -> date:
    year, month = divmod(day.month - 1 + months, 12)
    year, month = day.year + year, month + 1
    return date(year, month, min(day.day, monthrange(year, month)[1]))


# ---- Word

def docx(r: Report) -> bytes:
    from docx import Document
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    from docx.shared import Mm, Pt, RGBColor

    doc = Document()
    page = doc.sections[0]
    page.page_width, page.page_height = Mm(210), Mm(297)
    page.left_margin = page.right_margin = Mm(20)
    page.top_margin = page.bottom_margin = Mm(18)
    doc.styles["Normal"].font.name = "Calibri"
    doc.styles["Normal"].font.size = Pt(10.5)
    for name, size in (("Title", 22), ("Heading 1", 14)):
        style = doc.styles[name]
        style.font.name, style.font.size, style.font.color.rgb = "Calibri", Pt(size), RGBColor(0x19, 0x19, 0x19)
        fonts = style.element.rPr.rFonts  # the template's theme fonts would win over the name
        for key in [k for k in fonts.attrib if k.endswith("Theme")]:
            del fonts.attrib[key]
    doc.core_properties.title = r.title
    doc.core_properties.author = "Valuation agent"
    doc.add_paragraph(r.title, style="Title")
    doc.add_paragraph().add_run(r.headline).bold = True

    def shade(cell):
        fill = OxmlElement("w:shd")
        fill.set(qn("w:val"), "clear")
        fill.set(qn("w:fill"), "EEF3F9")
        cell._tc.get_or_add_tcPr().append(fill)

    for s in r.sections:
        doc.add_heading(s.title, 1)
        for b in s.blocks:
            if isinstance(b, str):
                doc.add_paragraph(b)
            elif isinstance(b, bytes):
                doc.add_picture(io.BytesIO(b), width=Mm(168))
            elif isinstance(b, Table):
                table = doc.add_table(rows=1, cols=len(b.header), style="Table Grid")
                for n, row in enumerate([b.header, *b.rows]):
                    cells = table.rows[0].cells if n == 0 else table.add_row().cells
                    for c, text in enumerate(row):
                        para = cells[c].paragraphs[0]
                        run = para.add_run(text)
                        run.font.size = Pt(8.5 if len(b.header) > 5 else 9.5)
                        run.bold = n == 0
                        para.paragraph_format.space_after = Pt(0)
                        if c and c not in b.words:
                            para.alignment = WD_ALIGN_PARAGRAPH.RIGHT
                        if n == 0:
                            shade(cells[c])
                repeat = OxmlElement("w:tblHeader")
                table.rows[0]._tr.get_or_add_trPr().append(repeat)
                doc.add_paragraph().paragraph_format.space_after = Pt(2)
            else:
                for item in b:
                    doc.add_paragraph(item, style="List Bullet")
    doc.add_paragraph().add_run(DISCLAIMER).italic = True
    out = io.BytesIO()
    doc.save(out)
    return out.getvalue()


# ---- PDF

_fonts = threading.Lock()


def pdf(r: Report) -> bytes:
    import matplotlib
    from reportlab.lib import colors
    from reportlab.lib.enums import TA_RIGHT
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.lib.units import mm
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    from reportlab.platypus import Image, KeepTogether, ListFlowable, Paragraph, SimpleDocTemplate, Spacer
    from reportlab.platypus import Table as Grid

    with _fonts:  # the built-in PDF fonts have no rupee sign
        if "Body" not in pdfmetrics.getRegisteredFontNames():
            folder = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
            pdfmetrics.registerFont(TTFont("Body", str(folder / "DejaVuSans.ttf")))
            pdfmetrics.registerFont(TTFont("Body-Bold", str(folder / "DejaVuSans-Bold.ttf")))
    ink = colors.HexColor(charts.INK)
    body = ParagraphStyle("body", fontName="Body", fontSize=9, leading=13, textColor=ink, spaceAfter=5, splitLongWords=1)
    bold = ParagraphStyle("bold", body, fontName="Body-Bold")
    title = ParagraphStyle("title", bold, fontSize=18, leading=23, spaceAfter=8)
    heading = ParagraphStyle("heading", bold, fontSize=12, leading=16, spaceBefore=10, spaceAfter=5)
    width = A4[0] - 36 * mm

    def grid(t: Table) -> Grid:
        n = len(t.header)
        size = 6.8 if n > 5 else 8
        first = .30 if n > 2 else .5
        left = ParagraphStyle("cell", body, fontSize=size, leading=size + 3, spaceAfter=0)
        right = ParagraphStyle("right", left, alignment=TA_RIGHT)
        cells = [[Paragraph(f"<b>{escape(x)}</b>" if k == 0 else escape(x), right if c and c not in t.words else left)
                  for c, x in enumerate(row)] for k, row in enumerate([t.header, *t.rows])]
        # Columns of prose take twice the room of a column of numbers.
        share = [0 if c == 0 else 2.2 if c in t.words else 1 for c in range(n)]
        g = Grid(cells, [width * first] + [width * (1 - first) * x / sum(share) for x in share[1:]], repeatRows=1)
        g.setStyle([("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#eef3f9")), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                    ("LINEBELOW", (0, 0), (-1, -1), .4, colors.HexColor("#d5d5d5")),
                    ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3)])
        return g

    pdfmetrics.registerFontFamily("Body", normal="Body", bold="Body-Bold", italic="Body", boldItalic="Body-Bold")
    story = [Paragraph(escape(r.title), title), Paragraph(escape(r.headline), bold)]
    for s in r.sections:
        flow = []
        for b in s.blocks:
            if isinstance(b, str):
                flow.append(Paragraph(escape(b), body))
            elif isinstance(b, bytes):
                image = Image(io.BytesIO(b))
                image.drawHeight, image.drawWidth = width * image.imageHeight / image.imageWidth, width
                flow += [image, Spacer(1, 4)]
            elif isinstance(b, Table):
                flow += [grid(b), Spacer(1, 6)]
            else:
                flow.append(ListFlowable([Paragraph(escape(x), body) for x in b], bulletType="bullet", start="•",
                                         bulletFontName="Body", bulletFontSize=9, leftIndent=12))
        # A heading and any introduction stay with the first table, chart or list.
        first = next((k for k, b in enumerate(s.blocks) if not isinstance(b, str)), 0) + 1
        story.append(KeepTogether([Paragraph(escape(s.title), heading), *flow[:first]]))
        story += flow[first:]
    story += [Spacer(1, 8), Paragraph(escape(DISCLAIMER), body)]

    def footer(canvas, doc):
        canvas.setFont("Body", 7)
        canvas.setFillColor(colors.HexColor(charts.MUTED))
        canvas.drawString(18 * mm, 10 * mm, r.footer)
        canvas.drawRightString(A4[0] - 18 * mm, 10 * mm, f"Page {doc.page}")

    out = io.BytesIO()
    SimpleDocTemplate(out, pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm, topMargin=16 * mm, bottomMargin=18 * mm,
                      title=r.title, author="Valuation agent").build(story, onFirstPage=footer, onLaterPages=footer)
    return out.getvalue()
