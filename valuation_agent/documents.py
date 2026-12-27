"""Turn a Valuation into a Word document, a PDF or an Excel workbook."""

from __future__ import annotations

import io
import threading
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from xml.sax.saxutils import escape

from . import charts, models
from .models import DCFInputs, ExcessReturnInputs
from .monthly import months_on, rupees
from .output import DISCLAIMER
from .quick import Valuation

CASES = ("bear", "base", "bull")


@dataclass
class Table:
    header: list[str]
    rows: list[list[str]]


@dataclass
class Section:
    title: str
    blocks: list = field(default_factory=list)  # str, list[str] (bullets), Table or bytes (PNG)


def pct(x: float | None, digits: int = 1) -> str:
    return "n/a" if x is None else f"{x:.{digits}%}"


def amount(x: float | None) -> str:
    return "" if x is None else f"{x:,.2f}" if abs(x) < 1000 else f"{x:,.0f}"


def headline(v: Valuation) -> str:
    if v.value is None:
        return f"No automatic valuation. Close of ₹{v.price:,.2f} on {date.fromisoformat(v.price_date):%d %B %Y}."
    return (f"Estimated value ₹{rupees(v.value)} a share, against a close of ₹{v.price:,.2f} on "
            f"{date.fromisoformat(v.price_date):%d %B %Y} ({v.value / v.price - 1:+.0%}).")


def forecast_dates(v: Valuation) -> list[tuple[date, dict]]:
    day = date.fromisoformat(v.price_date)
    return [(months_on(day, f["months"]), f) for f in v.forecast]


def sections(v: Valuation) -> list[Section]:
    out = [Section("Summary", list(v.summary))]
    if v.model_text:
        out[0].blocks.append("The summary and the reasons for each case are a language model's own words and are not checked. "
                             "The tables are calculated by code.")
    if v.cautions:
        out.append(Section("Check before relying on this", [list(v.cautions)]))
    if v.cases:
        cases = [v.cases[n] for n in CASES]
        bars = [(f"{n.capitalize()} case", v.cases[n].value) for n in CASES]
        bars += [(f"At sector {m['ratio']}", m["value_at_index"]) for m in v.multiples if m.get("value_at_index")]
        rows = [["Value per share"] + [f"₹{rupees(c.value)}" for c in cases],
                ["Against the price"] + [f"{c.value / v.price - 1:+.0%}" for c in cases],
                ["Weight"] + [f"{v.weights[n]:.0%}" for n in CASES]] + assumption_rows([c.inputs for c in cases])
        out.append(Section("Valuation", [
            f"Method: {v.method.lower() if v.method != 'Free cash flow (DCF)' else 'discounted free cash flow'}.",
            charts.value_against_price(bars, v.price), Table(["", "Bear", "Base", "Bull"], rows),
            [f"{c.name.capitalize()}: {c.rationale}" for c in cases]]))
        base = v.cases["base"].inputs
        if isinstance(base, (DCFInputs, ExcessReturnInputs)):
            grid = models.sensitivity(base)
            label = "Discount rate" if isinstance(base, DCFInputs) else "Cost of equity"
            out.append(Section("Sensitivity of the base case", [
                f"Value per share as the {label.lower()} (down) and growth after year ten (across) change.",
                Table([label] + [pct(g) for g in grid["terminal_growth"]],
                      [[pct(r)] + ["n/a" if x is None else f"₹{rupees(max(x, 0))}" for x in row]
                       for r, row in zip(grid["rates"], grid["value_per_share"])])]))
    if v.multiples:
        out.append(Section("Against its sector", [
            Table(["Ratio", "Company", v.multiples[0]["index"] + " now", "Index, past-year median", "Value at index ratio"],
                  [[m["ratio"], amount(m["company"]) or "n/a", amount(m["index_now"]), amount(m["index_median"]),
                    f"₹{rupees(m['value_at_index'])}" if m.get("value_at_index") else "n/a"] for m in v.multiples]),
            "A comparison only. It is not part of the estimated value."]))
    if v.prices:
        fc = Section("Price history and forecast", [charts.price_and_forecast(v.prices, forecast_dates(v))])
        if v.forecast:
            fc.blocks.append(Table(["Date", "Central forecast", "80% range", "Chance of a rise"], [
                [f"{d:%d %b %Y}", f"₹{rupees(f['price'])}", f"₹{rupees(f['low'])} to ₹{rupees(f['high'])}",
                 f"{f['chance_of_rise']:.0%}"] for d, f in forecast_dates(v)]))
        if v.forecast_note:
            fc.blocks.append(v.forecast_note)
        out.append(fc)
    if v.figures:
        header, rows = v.figures
        out.append(Section("Figures used", [Table(header, [[r[0]] + [amount(x) for x in r[1:]] for r in rows])]))
    if v.discount:
        d = v.discount
        text = (f"Cost of equity {pct(d['cost_of_equity'])} = {pct(d['risk_free_rate'])} + {d['beta']:.2f} × "
                f"{pct(d['equity_risk_premium'])}. " + (f"Overall discount rate {pct(d['wacc'])}. " if "wacc" in d else ""))
        out.append(Section("Discount rate", [text + d["rationale"]]))
    out.append(Section("Sources", [[f"{label}: {url}" for label, url in v.sources]]))
    return out


def assumption_rows(inputs: list) -> list[list[str]]:
    if isinstance(inputs[0], DCFInputs):
        return [["Revenue growth, first five years"] + [pct(i.growth) for i in inputs],
                ["Operating margin, year five"] + [pct(i.target_ebit_margin) for i in inputs],
                ["Growth after year ten"] + [pct(i.terminal_growth) for i in inputs],
                ["Discount rate"] + [pct(i.wacc) for i in inputs]]
    if isinstance(inputs[0], ExcessReturnInputs):
        return [["Return on equity, first five years"] + [pct(i.roe) for i in inputs],
                ["Return on equity, after year ten"] + [pct(i.terminal_roe) for i in inputs],
                ["Growth in net worth"] + [pct(i.growth) for i in inputs],
                ["Cost of equity"] + [pct(i.cost_of_equity) for i in inputs]]
    return [["Net assets per share"] + [f"₹{rupees(i['net_assets_per_share'])}" for i in inputs],
            ["Discount"] + [pct(i["discount"], 0) for i in inputs]]


# ---- Word

def docx(v: Valuation) -> bytes:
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
    doc.core_properties.title = f"{v.name} valuation"
    doc.core_properties.author = "Valuation agent"
    doc.add_paragraph(f"{v.name} ({v.symbol})", style="Title")
    doc.add_paragraph().add_run(headline(v)).bold = True

    def shade(cell):
        fill = OxmlElement("w:shd")
        fill.set(qn("w:val"), "clear")
        fill.set(qn("w:fill"), "EEF3F9")
        cell._tc.get_or_add_tcPr().append(fill)

    for s in sections(v):
        doc.add_heading(s.title, 1)
        for b in s.blocks:
            if isinstance(b, str):
                doc.add_paragraph(b)
            elif isinstance(b, bytes):
                doc.add_picture(io.BytesIO(b), width=Mm(168))
            elif isinstance(b, Table):
                table = doc.add_table(rows=1, cols=len(b.header), style="Table Grid")
                for r, row in enumerate([b.header, *b.rows]):
                    cells = table.rows[0].cells if r == 0 else table.add_row().cells
                    for c, text in enumerate(row):
                        para = cells[c].paragraphs[0]
                        run = para.add_run(text)
                        run.font.size = Pt(8.5 if len(b.header) > 5 else 9.5)
                        run.bold = r == 0
                        para.paragraph_format.space_after = Pt(0)
                        if c:
                            para.alignment = WD_ALIGN_PARAGRAPH.RIGHT
                        if r == 0:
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


def pdf(v: Valuation) -> bytes:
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
        cells = [[Paragraph(f"<b>{escape(x)}</b>" if r == 0 else escape(x), right if c else left) for c, x in enumerate(row)]
                 for r, row in enumerate([t.header, *t.rows])]
        g = Grid(cells, [width * first] + [width * (1 - first) / (n - 1)] * (n - 1), repeatRows=1)
        g.setStyle([("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#eef3f9")), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                    ("LINEBELOW", (0, 0), (-1, -1), .4, colors.HexColor("#d5d5d5")),
                    ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3)])
        return g

    pdfmetrics.registerFontFamily("Body", normal="Body", bold="Body-Bold", italic="Body", boldItalic="Body-Bold")
    story = [Paragraph(escape(f"{v.name} ({v.symbol})"), title), Paragraph(escape(headline(v)), bold)]
    for s in sections(v):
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
        canvas.drawString(18 * mm, 10 * mm, f"{v.symbol}, prices to {v.price_date}")
        canvas.drawRightString(A4[0] - 18 * mm, 10 * mm, f"Page {doc.page}")

    out = io.BytesIO()
    SimpleDocTemplate(out, pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm, topMargin=16 * mm, bottomMargin=18 * mm,
                      title=f"{v.name} valuation", author="Valuation agent").build(story, onFirstPage=footer, onLaterPages=footer)
    return out.getvalue()
