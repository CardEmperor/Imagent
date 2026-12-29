"""Turn a Valuation into a Word document, a PDF or an Excel workbook."""

from __future__ import annotations

from datetime import date

from . import charts, factors, lab, models, performance, rendering
from .models import DCFInputs, ExcessReturnInputs
from .quick import Valuation
from .rendering import Report, Section, Table, amount, months_on, pct, rupees, signed

CASES = ("bear", "base", "bull")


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
    if v.performance:
        out.append(performance_section(v))
    if v.factor_record or v.factors or v.quality:
        out.append(factors.section(v.symbol, v.factors, v.quality, v.factor_record))
    if v.performance:
        out.append(lab.share_section(v.symbol, v.price, v.performance, lab.Tested.load()))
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


def performance_section(v: Valuation) -> Section:
    p = v.performance
    sector = p["sector_index"]
    lines = [(v.symbol, v.prices), ("Nifty 50", p["nifty_prices"])] + ([(sector, p["sector_prices"])] if sector else [])
    header = ["Period", v.symbol, "Nifty 50"] + ([sector] if sector else []) + ["Ahead of the Nifty 50"]
    rows = [[r["period"], signed(r["stock"]), signed(r["nifty"])] + ([signed(r["sector"])] if sector else [])
            + ["n/a" if None in (r["stock"], r["nifty"]) else f"{(r['stock'] - r['nifty']) * 100:+.0f} points"] for r in p["returns"]]
    return Section("Performance against the Nifty 50", [
        performance.verdict(p), charts.rebased(lines), Table(header, rows),
        Table(["Indicator", "Value", "What it means"], [list(x) for x in performance.indicators(p, v.price)], words=(2,)),
        "Volatility, falls and trend use weekly closes over the past year. They describe the past and do not predict returns."]
        + ([note] if (note := performance.footnote(p)) else []))


def report(v: Valuation) -> Report:
    return Report(f"{v.name} ({v.symbol})", headline(v), sections(v), f"{v.symbol}, prices to {v.price_date}")


def docx(v: Valuation) -> bytes:
    return rendering.docx(report(v))


def pdf(v: Valuation) -> bytes:
    return rendering.pdf(report(v))
