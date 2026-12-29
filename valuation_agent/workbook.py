"""The Excel report. The valuation sheets are live formulas over the Assumptions sheet."""

from __future__ import annotations

import io
from datetime import date

import xlsxwriter
from xlsxwriter.utility import xl_rowcol_to_cell as cell

from . import charts, factors, lab, performance
from .documents import CASES, forecast_dates, headline
from .models import DCFInputs, ExcessReturnInputs
from .rendering import DISCLAIMER, Section, Table
from .quick import Valuation

DCF_ROWS = [  # field, label, format
    ("revenue", "Revenue, base year (₹ crore)", "crore"), ("ebit_margin", "Operating margin, base year", "pct"),
    ("growth", "Revenue growth, high-growth years", "pct"), ("high_growth_years", "High-growth years", "int"),
    ("target_ebit_margin", "Target operating margin", "pct"), ("margin_years", "Years to reach the target margin", "int"),
    ("tax_rate", "Tax rate", "pct"), ("sales_to_capital", "Extra revenue per rupee reinvested", "two"),
    ("wacc", "Discount rate", "pct"), ("cost_of_equity", "Cost of equity", "pct"),
    ("terminal_growth", "Growth after year ten", "pct"), ("terminal_roic", "Return on new capital after year ten", "pct"),
    ("debt", "Debt and leases (₹ crore)", "crore"),
    ("cash_and_investments", "Cash, investments and projects under construction (₹ crore)", "crore"),
    ("minority_interest", "Minority interest (₹ crore)", "crore"), ("shares", "Shares (crore)", "two"),
    ("years_elapsed", "Years from balance sheet to price date", "two"),
    ("distributions_per_share", "Dividends paid since the balance sheet (₹ a share)", "two"),
]
EXCESS_ROWS = [
    ("book_value", "Net worth (₹ crore)", "crore"), ("roe", "Return on equity, high-growth years", "pct"),
    ("terminal_roe", "Return on equity, year ten onwards", "pct"), ("growth", "Growth in net worth", "pct"),
    ("high_growth_years", "High-growth years", "int"), ("terminal_growth", "Growth after year ten", "pct"),
    ("cost_of_equity", "Cost of equity", "pct"), ("shares", "Shares (crore)", "two"),
    ("years_elapsed", "Years from balance sheet to price date", "two"),
    ("distributions_per_share", "Dividends paid since the balance sheet (₹ a share)", "two"),
]
ASSET_ROWS = [("net_assets_per_share", "Net assets (₹ a share)", "two"), ("discount", "Holding-company discount", "pct")]


def xlsx(v: Valuation) -> bytes:
    out = io.BytesIO()
    # Text from filings must stay text, never a formula or a link.
    book = xlsxwriter.Workbook(out, {"in_memory": True, "strings_to_formulas": False, "strings_to_urls": False})
    book.set_properties({"title": f"{v.name} valuation", "author": "Valuation agent"})
    base = {"font_name": "Calibri", "font_size": 11, "valign": "top"}
    f = {name: book.add_format({**base, **x}) for name, x in {
        "text": {}, "wrap": {"text_wrap": True}, "bold": {"bold": True}, "title": {"bold": True, "font_size": 16},
        "head": {"bold": True, "bg_color": "#EEF3F9", "bottom": 1, "text_wrap": True, "align": "right"},
        "headleft": {"bold": True, "bg_color": "#EEF3F9", "bottom": 1, "text_wrap": True},
        "pct": {"num_format": "0.0%"}, "crore": {"num_format": "#,##0"}, "two": {"num_format": "#,##0.00"},
        "int": {"num_format": "0"}, "rupee": {"num_format": "₹#,##0.00"}, "change": {"num_format": "+0%;-0%;0%"},
        "date": {"num_format": "dd mmm yyyy", "align": "left"},
        "strong": {"num_format": "₹#,##0.00", "bold": True, "top": 1},
    }.items()}
    for name in ("pct", "crore", "two", "int"):  # inputs are blue, as is usual in valuation models
        f["in_" + name] = book.add_format({**base, "num_format": {"pct": "0.0%", "crore": "#,##0", "two": "#,##0.00", "int": "0"}[name],
                                           "font_color": "#0000FF", "bg_color": "#FFFBE6"})

    summary = book.add_worksheet("Summary")
    result_cells = {}
    if v.cases:
        kind = v.cases["base"].inputs
        rows = DCF_ROWS if isinstance(kind, DCFInputs) else EXCESS_ROWS if isinstance(kind, ExcessReturnInputs) else ASSET_ROWS
        refs = _assumptions(book.add_worksheet("Assumptions"), f, v, rows)
        model = book.add_worksheet("Model")
        build = _dcf if isinstance(kind, DCFInputs) else _excess if isinstance(kind, ExcessReturnInputs) else _assets
        result_cells = build(model, f, v, refs)
    _summary(book, summary, f, v, result_cells)
    if v.forecast:
        s = book.add_worksheet("Forecast")
        s.set_column(0, 4, 18)
        for c, h in enumerate(("Date", "Central forecast", "Low, 80% range", "High, 80% range", "Chance of a rise")):
            s.write(0, c, h, f["head"] if c else f["headleft"])
        for r, (d, x) in enumerate(forecast_dates(v), 1):
            s.write_datetime(r, 0, _when(d), f["date"])
            for c, k in enumerate(("price", "low", "high"), 1):
                s.write_number(r, c, x[k], f["rupee"])
            s.write_number(r, 4, x["chance_of_rise"], f["pct"])
        s.merge_range(len(v.forecast) + 2, 0, len(v.forecast) + 7, 7, v.forecast_note, f["wrap"])
        s.freeze_panes(1, 0)
    if v.performance:
        _performance(book.add_worksheet("Performance"), f, v)
    if v.factor_record or v.factors or v.quality:
        write_section(book.add_worksheet("Factors"), f, factors.section(v.symbol, v.factors, v.quality, v.factor_record))
    if v.performance:
        write_section(book.add_worksheet("Trend and borrowing"), f, lab.share_section(v.symbol, v.price, v.performance, lab.Tested.load()))
    if v.prices:
        s = book.add_worksheet("Prices")
        s.set_column(0, 1, 16)
        s.write(0, 0, "Date", f["headleft"])
        s.write(0, 1, "Close, adjusted", f["head"])
        for r, (d, x) in enumerate(v.prices, 1):
            s.write_datetime(r, 0, _when(d), f["date"])
            s.write_number(r, 1, x, f["rupee"])
        s.freeze_panes(1, 0)
    if v.figures:
        s = book.add_worksheet("Figures")
        s.set_column(0, 0, 36)
        s.set_column(1, 8, 16)
        header, rows = v.figures
        for c, h in enumerate(header):
            s.write(0, c, h, f["head"] if c else f["headleft"])
        for r, row in enumerate(rows, 1):
            s.write_string(r, 0, str(row[0]), f["text"])
            for c, x in enumerate(row[1:], 1):
                if x is not None:
                    s.write_number(r, c, x, f["two"])
        s.freeze_panes(1, 1)
    s = book.add_worksheet("Sources")
    s.set_column(0, 0, 44)
    s.set_column(1, 1, 110)
    for r, (label, url) in enumerate(v.sources):
        s.write_string(r, 0, label, f["text"])
        s.write_string(r, 1, url, f["text"])
    if v.discount:
        s.write_string(len(v.sources) + 1, 0, "Discount rate", f["bold"])
        s.write_string(len(v.sources) + 1, 1, v.discount["rationale"], f["wrap"])
    book.close()
    return out.getvalue()


def write_section(s, f, section: Section) -> None:
    """A section's text and tables, one under the other."""
    s.set_column(0, 0, 30)
    s.set_column(1, 1, 46)
    s.set_column(2, 6, 22)
    row = 0
    for b in section.blocks:
        if isinstance(b, Table):
            for c, h in enumerate(b.header):
                s.write_string(row, c, h, f["headleft"])
            for cells in b.rows:
                row += 1
                for c, x in enumerate(cells):
                    s.write_string(row, c, x, f["wrap"])
            row += 2
            continue
        if isinstance(b, bytes):
            s.insert_image(row, 0, "chart.png", {"image_data": io.BytesIO(b), "x_scale": .45, "y_scale": .45})
            row += 15
            continue
        for line in [b] if isinstance(b, str) else b:
            s.merge_range(row, 0, row, 4, "", f["wrap"])
            s.write_string(row, 0, line, f["wrap"])
            s.set_row(row, 15 * (len(line) // 125 + 1))
            row += 1
        row += 1


def _performance(s, f, v: Valuation) -> None:
    p, sector = v.performance, v.performance["sector_index"]
    s.set_column(0, 0, 36)
    s.set_column(1, 4, 18)
    s.write_string(0, 0, performance.verdict(p), f["bold"])
    for c, h in enumerate(("Period", v.symbol, "Nifty 50", "Ahead of the Nifty 50", sector or "")):
        s.write(2, c, h, f["head"] if c else f["headleft"])
    for r, x in enumerate(p["returns"], 3):
        s.write_string(r, 0, x["period"], f["text"])
        for c, k in ((1, "stock"), (2, "nifty"), (4, "sector")):
            if x[k] is not None:
                s.write_number(r, c, x[k], f["pct"])
        if x["stock"] is not None and x["nifty"] is not None:
            s.write_formula(r, 3, f"=B{r + 1}-C{r + 1}", f["pct"], x["stock"] - x["nifty"])
    for c, h in enumerate(("Indicator", "Value", "What it means")):
        s.write(8, c, h, f["head"] if c == 1 else f["headleft"])
    lines = performance.indicators(p, v.price)
    for r, row in enumerate(lines, 9):
        for c, x in enumerate(row):
            s.write_string(r, c, x, f["text"])
    if note := performance.footnote(p):
        s.merge_range(10 + len(lines), 0, 13 + len(lines), 6, "", f["wrap"])
        s.write_string(10 + len(lines), 0, note, f["wrap"])


def _when(d: date):
    from datetime import datetime
    return datetime(d.year, d.month, d.day)


def _summary(book, s, f, v: Valuation, results: dict) -> None:
    s.hide_gridlines(2)
    s.set_column(0, 0, 34)
    s.set_column(1, 6, 15)
    s.write_string(0, 0, f"{v.name} ({v.symbol})", f["title"])
    s.write_string(1, 0, headline(v) if not results else f"Method: {v.method}", f["text"])
    s.write_string(3, 0, "Price", f["text"])
    s.write_number(3, 1, v.price, f["rupee"])
    s.write_string(4, 0, "Price date", f["text"])
    s.write_datetime(4, 1, _when(date.fromisoformat(v.price_date)), f["date"])
    row = 6
    if results:
        for c, h in enumerate(("", "Bear", "Base", "Bull")):
            s.write(row, c, h, f["head"] if c else f["headleft"])
        s.write_string(row + 1, 0, "Value per share", f["text"])
        s.write_string(row + 2, 0, "Against the price", f["text"])
        s.write_string(row + 3, 0, "Weight (editable)", f["text"])
        for c, n in enumerate(CASES, 1):
            x = v.cases[n].value
            s.write_formula(row + 1, c, f"=Model!{results[n]}", f["rupee"], x)
            s.write_formula(row + 2, c, f"={cell(row + 1, c)}/$B$4-1", f["change"], x / v.price - 1)
            s.write_number(row + 3, c, v.weights[n], f["in_pct"])
        total = f"SUMPRODUCT(B{row + 2}:D{row + 2},B{row + 4}:D{row + 4})/SUM(B{row + 4}:D{row + 4})"
        s.write_string(row + 4, 0, "Estimated value per share", f["bold"])
        s.write_formula(row + 4, 1, "=" + total, f["strong"], v.value)
        s.write_string(row + 5, 0, "Against the price", f["bold"])
        s.write_formula(row + 5, 1, f"=B{row + 5}/$B$4-1", f["change"], v.value / v.price - 1)
        s.write_string(row + 6, 0, "Change the blue figures on Assumptions and everything above updates. "
                                   "The notes below describe the original run.", f["text"])
        row += 8
    for title, lines in (("Summary", v.summary), ("Check before relying on this", v.cautions)):
        if lines:
            s.write_string(row, 0, title, f["bold"])
            for line in lines:
                row += 1
                s.merge_range(row, 0, row, 6, "", f["wrap"])
                s.write_string(row, 0, line, f["wrap"])
                s.set_row(row, 15 * (len(line) // 115 + 1))
            row += 2
    if v.multiples:
        for c, h in enumerate(("Against " + v.multiples[0]["index"], "Company", "Index now", "Index median", "Value at index")):
            s.write(row, c, h, f["head"] if c else f["headleft"])
        for m in v.multiples:
            row += 1
            s.write_string(row, 0, m["ratio"], f["text"])
            for c, k in enumerate(("company", "index_now", "index_median", "value_at_index"), 1):
                if m.get(k) is not None:
                    s.write_number(row, c, m[k], f["rupee"] if c == 4 else f["two"])
        row += 2
    if v.prices:
        s.insert_image(row, 0, "chart.png", {"image_data": io.BytesIO(charts.price_and_forecast(v.prices, forecast_dates(v))),
                                             "x_scale": .95, "y_scale": .95,
                                             "description": "Past price and the forecast's 80% range"})
        row += 17
    s.write_string(row, 0, DISCLAIMER, f["text"])
    s.fit_to_pages(1, 0)
    s.set_paper(9)


def _assumptions(s, f, v: Valuation, rows) -> dict[str, dict[str, str]]:
    """Write the inputs; return {case: {field: cell reference}}."""
    s.set_column(0, 0, 60)
    s.set_column(1, 3, 14)
    s.set_column(4, 4, 80)
    for c, h in enumerate(("Assumption", "Bear", "Base", "Bull")):
        s.write(0, c, h, f["head"] if c else f["headleft"])
    refs: dict[str, dict[str, str]] = {n: {} for n in CASES}
    for r, (name, label, kind) in enumerate(rows, 1):
        s.write_string(r, 0, label, f["text"])
        for c, n in enumerate(CASES, 1):
            i = v.cases[n].inputs
            s.write_number(r, c, i[name] if isinstance(i, dict) else getattr(i, name), f["in_" + kind])
            refs[n][name] = "Assumptions!" + cell(r, c, True, True)
    for r, n in enumerate(CASES, len(rows) + 3):
        s.write_string(r, 0, f"{n.capitalize()}: {v.cases[n].rationale}", f["text"])
    s.freeze_panes(1, 1)
    return refs


def _years(s, f, row: int, title: str) -> None:
    s.write_string(row, 0, title, f["headleft"])
    s.write_string(row, 1, "Base", f["head"])
    for t in range(1, 11):
        s.write_number(row, t + 1, t, f["head"])


def _fade(a: dict, start: str, end: str, year: str) -> str:
    h = a["high_growth_years"]
    return f"IF({year}<={h},{a[start]},{a[start]}+({a[end]}-{a[start]})*({year}-{h})/(10-{h}))"


def _lines(s, f, row: int, lines: list[tuple]) -> None:
    for k, (label, formula, value, kind) in enumerate(lines):
        s.write_string(row + k, 0, label, f["bold"] if kind == "strong" else f["text"])
        s.write_formula(row + k, 1, "=" + formula, f[kind], value)


def _dcf(s, f, v: Valuation, refs) -> dict[str, str]:
    s.set_column(0, 0, 40)
    s.set_column(1, 11, 12)
    s.freeze_panes(0, 1)
    results, row = {}, 0
    for n in CASES:
        a, i, r = refs[n], v.cases[n].inputs, v.cases[n].result
        _years(s, f, row, f"{n.capitalize()} case (₹ crore)")
        labels = ("Revenue growth", "Revenue", "Operating margin", "Profit after tax", "Reinvestment", "Free cash flow",
                  "Present value")
        for k, label in enumerate(labels, 1):
            s.write_string(row + k, 0, label, f["text"])
        s.write_formula(row + 2, 1, "=" + a["revenue"], f["crore"], i.revenue)
        s.write_formula(row + 3, 1, "=" + a["ebit_margin"], f["pct"], i.ebit_margin)
        for t, y in enumerate(r["forecast"], 1):
            c = t + 1
            year = cell(row, c)
            g, rev, m, p, inv, fcf = (cell(row + k, c) for k in range(1, 7))
            before = cell(row + 2, c - 1)
            for k, (formula, value, kind) in enumerate((
                (_fade(a, "growth", "terminal_growth", year), y["growth"], "pct"),
                (f"{before}*(1+{g})", y["revenue"], "crore"),
                (f"{a['ebit_margin']}+({a['target_ebit_margin']}-{a['ebit_margin']})*MIN({year}/{a['margin_years']},1)",
                 y["ebit_margin"], "pct"),
                (f"{rev}*{m}-MAX({rev}*{m},0)*{a['tax_rate']}", y["nopat"], "crore"),
                (f"MAX({rev}-{before},0)/{a['sales_to_capital']}", y["reinvestment"], "crore"),
                (f"{p}-{inv}", y["fcff"], "crore"),
                (f"{fcf}/(1+{a['wacc']})^({year}-0.5)", y["pv"], "crore")), 1):
                s.write_formula(row + k, c, "=" + formula, f[kind], value)
        last_rev, last_margin = cell(row + 2, 11), cell(row + 3, 11)
        first = row + 9
        ref = [cell(first + k, 1) for k in range(8)]
        ev = r["enterprise_value"]
        terminal = r["pv_terminal"] * (1 + i.wacc) ** i.years
        _lines(s, f, first, [
            ("Present value of ten years", f"SUM({cell(row + 7, 2)}:{cell(row + 7, 11)})", r["pv_forecast"], "crore"),
            ("Value at year ten of all later years",
             f"{last_rev}*(1+{a['terminal_growth']})*{last_margin}*(1-{a['tax_rate']})*(1-{a['terminal_growth']}/{a['terminal_roic']})"
             f"/({a['wacc']}-{a['terminal_growth']})*(1+{a['wacc']})^0.5", terminal, "crore"),
            ("Present value of later years", f"{ref[1]}/(1+{a['wacc']})^10", r["pv_terminal"], "crore"),
            ("Value of the business", f"{ref[0]}+{ref[2]}", ev, "crore"),
            ("Value of equity", f"{ref[3]}-{a['debt']}+{a['cash_and_investments']}-{a['minority_interest']}", r["equity_value"], "crore"),
            ("Value per share", f"MAX({ref[4]}/{a['shares']}*(1+{a['cost_of_equity']})^{a['years_elapsed']}"
             f"-{a['distributions_per_share']},0)", v.cases[n].value, "strong"),
        ])
        results[n] = cell(first + 5, 1, True, True)
        row = first + 8
    return results


def _excess(s, f, v: Valuation, refs) -> dict[str, str]:
    s.set_column(0, 0, 40)
    s.set_column(1, 11, 12)
    s.freeze_panes(0, 1)
    results, row = {}, 0
    for n in CASES:
        a, i, r = refs[n], v.cases[n].inputs, v.cases[n].result
        _years(s, f, row, f"{n.capitalize()} case (₹ crore)")
        for k, label in enumerate(("Growth in net worth", "Return on equity", "Opening net worth",
                                   "Profit above the cost of equity", "Present value"), 1):
            s.write_string(row + k, 0, label, f["text"])
        for t, y in enumerate(r["forecast"], 1):
            c = t + 1
            year = cell(row, c)
            roe, book = cell(row + 2, c), cell(row + 3, c)
            opening = a["book_value"] if t == 1 else f"{cell(row + 3, c - 1)}*(1+{cell(row + 1, c - 1)})"
            for k, (formula, value, kind) in enumerate((
                (_fade(a, "growth", "terminal_growth", year), y["growth"], "pct"),
                (_fade(a, "roe", "terminal_roe", year), y["roe"], "pct"),
                (opening, y["opening_book"], "crore"),
                (f"({roe}-{a['cost_of_equity']})*{book}", y["excess_return"], "crore"),
                (f"{cell(row + 4, c)}/(1+{a['cost_of_equity']})^{year}", y["pv"], "crore")), 1):
                s.write_formula(row + k, c, "=" + formula, f[kind], value)
        first = row + 7
        ref = [cell(first + k, 1) for k in range(4)]
        closing = f"{cell(row + 3, 11)}*(1+{cell(row + 1, 11)})"
        _lines(s, f, first, [
            ("Net worth", a["book_value"], i.book_value, "crore"),
            ("Present value of ten years above cost", f"SUM({cell(row + 5, 2)}:{cell(row + 5, 11)})", r["pv_excess_returns"], "crore"),
            ("Present value of later years",
             f"({a['terminal_roe']}-{a['cost_of_equity']})*{closing}/({a['cost_of_equity']}-{a['terminal_growth']})"
             f"/(1+{a['cost_of_equity']})^10", r["pv_terminal"], "crore"),
            ("Value of equity", f"{ref[0]}+{ref[1]}+{ref[2]}", r["equity_value"], "crore"),
            ("Value per share", f"MAX({ref[3]}/{a['shares']}*(1+{a['cost_of_equity']})^{a['years_elapsed']}"
             f"-{a['distributions_per_share']},0)", v.cases[n].value, "strong"),
        ])
        results[n] = cell(first + 4, 1, True, True)
        row = first + 7
    return results


def _assets(s, f, v: Valuation, refs) -> dict[str, str]:
    s.set_column(0, 0, 40)
    s.set_column(1, 3, 14)
    results = {}
    for c, n in enumerate(CASES, 1):
        s.write_string(0, c, n.capitalize(), f["head"])
        s.write_formula(1, c, f"={refs[n]['net_assets_per_share']}*(1-{refs[n]['discount']})", f["rupee"], v.cases[n].value)
        results[n] = cell(1, c, True, True)
    s.write_string(0, 0, "", f["headleft"])
    s.write_string(1, 0, "Net assets less the discount (₹ a share)", f["text"])
    return results
