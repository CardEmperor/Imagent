"""Turn a finished workbench into a Markdown report and a JSON record."""

from __future__ import annotations

from dataclasses import asdict

from . import models
from .models import DCFInputs
from .tools import Workbench

DISCLAIMER = ("For education and research only. Not investment advice. Consult a SEBI-registered "
              "adviser before investing.")


def pct(x: float | None) -> str:
    return "n/a" if x is None else f"{x:.1%}"


def table(header: list[str], rows: list[list[str]]) -> str:
    lines = [header, ["---"] + ["---:"] * (len(header) - 1), *rows]
    return "\n".join("| " + " | ".join(str(c).replace("|", "/").replace("\n", " ") for c in r) + " |" for r in lines)


def markdown(b: Workbench) -> str:
    s, q, d = b.submission, b.quote, b.discount
    price, value = q["close"], s["value_per_share"]
    base = b.scenarios["base"]
    cases = [b.scenarios[n] for n in ("bear", "base", "bull")]
    is_dcf = isinstance(base.inputs, DCFInputs)
    year = b.financials.latest()
    out = [
        f"# {b.symbol} valuation",
        f"**Weighted value ₹{value:,.0f} per share, against a close of ₹{price:,.2f} on {q['date']} "
        f"({value / price - 1:+.0%}).** Range ₹{cases[0].result.value_per_share:,.0f} to "
        f"₹{cases[2].result.value_per_share:,.0f}.",
    ]
    if cautions := b.cautions():
        out.append("**Check before relying on this:**\n\n" + bullets(cautions))
    out += [s["business"], s["thesis"],
            "_The text above and the reasons below are the language model's own words and are not checked, numbers "
            "included. The tables are calculated by code._", "## Scenarios"]
    rows = [["Value per share"] + [f"₹{c.result.value_per_share:,.0f}" for c in cases],
            ["Against the price"] + [f"{c.result.value_per_share / price - 1:+.0%}" for c in cases],
            ["Weight"] + [f"{s['weights'][c.name]:.0%}" for c in cases]]
    names = ([("growth", "Revenue growth"), ("target_ebit_margin", "Target EBIT margin"),
              ("terminal_roic", "Terminal ROIC")] if is_dcf else
             [("growth", "Book growth"), ("roe", "ROE"), ("terminal_roe", "Terminal ROE")])
    if all(type(c.inputs) is type(base.inputs) for c in cases):
        rows += [[label] + [pct(getattr(c.inputs, k)) for c in cases] for k, label in names]
        rows.append(["High-growth years"] + [c.inputs.high_growth_years for c in cases])
        if is_dcf:
            rows.append(["Sales to capital"] + [f"{c.inputs.sales_to_capital:.1f}" for c in cases])
    rows.append(["Terminal growth"] + [pct(c.inputs.terminal_growth) for c in cases])
    out.append(table(["", "Bear", "Base", "Bull"], rows))
    out += [f"- **{c.name.capitalize()}** ({c.method}): {c.rationale}" for c in cases]
    _, implied = models.market_implied(base.inputs, price)
    if implied is None:
        out.append("No plausible rate reconciles the base case with the price.")
    elif is_dcf:
        out.append(f"With the base case's other assumptions, the price implies revenue growth of {pct(implied)} a year "
                   f"for {base.inputs.high_growth_years} years, against {pct(base.inputs.growth)} assumed.")
    else:
        out.append(f"With the base case's other assumptions, the price implies an ROE of {pct(implied)} in every year, "
                   f"against {pct(base.inputs.roe)} assumed, moving to {pct(base.inputs.terminal_roe)}.")
    if is_dcf:
        out.append(f"The terminal value is {base.result.terminal_share_of_ev:.0%} of base-case enterprise value.")

    grid = models.sensitivity(base.inputs)
    rate = "WACC" if is_dcf else "Cost of equity"
    out += ["## Sensitivity of the base case", table(
        [f"{rate} \\ terminal growth"] + [pct(g) for g in grid["terminal_growth"]],
        [[pct(r)] + ["n/a" if x is None else f"₹{x:,.0f}" for x in row]
         for r, row in zip(grid["rates"], grid["value_per_share"])])]

    out += ["## Discount rate", (
        f"Cost of equity {pct(d['cost_of_equity'])} = {d['risk_free_rate']:.2%} + {d['beta']:.2f} × "
        f"{d['equity_risk_premium']:.2%}. " + (f"WACC {pct(d['wacc'])}. " if is_dcf else "") + d["rationale"])]

    if b.multiples:
        rows = []
        for m in b.multiples:
            for ratio in ("P/E", "P/B"):
                x = m[ratio]
                at = x.get("value_at_index_multiple", {})
                rows.append([f"{m['index']} {ratio}", x["company_multiple"] or "n/a", x["index"]["current"] or "n/a",
                             x["index"].get("median", "n/a"),
                             f"₹{at['median']:,.0f}" if "median" in at else "n/a"])
        out += ["## Against the sector (not in the weighted value)", table(
            ["Multiple", "Company", "Index now", "Index 3-year median", "Value at median"], rows)]

    ends = sorted(b.financials.years, reverse=True)
    fields = list(dict.fromkeys(f for e in ends for f in b.financials.years[e].values))
    rows = []
    for f in fields:
        cells = ["EPS" if f == "eps" else f.replace("_", " ").capitalize()]
        for e in ends:
            y = b.financials.years[e]
            cells.append("" if f not in y.values else f"{y.values[f]:,.2f} ({', '.join(dict.fromkeys(cite(c) for c in y.sources[f]))})")
        rows.append(cells)
    out += [f"## Figures used ({year.basis}, ₹ crore; shares in crore; EPS in ₹)",
            table([""] + [f"Year to {e}" for e in ends], rows),
            "Each figure was matched to the text of the PDF page cited. Reports:"]
    used = sorted({c["report"] for y in b.financials.years.values() for cs in y.sources.values() for c in cs})
    out.append("\n".join(f"- {r}: {b.store.get(r).url}" for r in used))
    warnings = [f"{e}: {w}" for e in ends for w in b.financials.checks(b.financials.years[e])]

    out += ["## Risks", bullets(s["risks"]), "## Data gaps and warnings",
            bullets(s["data_gaps"] + warnings + [f"Not adjusted for: {e}" for e in
                                                  b._per_share_basis()["unadjusted_events"]]
                    + ([f"Not recorded for {year.end}, so taken as zero: {', '.join(zero).replace('_', ' ')}"]
                       if is_dcf and (zero := b.taken_as_zero()) else [])),
            f"_{DISCLAIMER}_"]
    return "\n\n".join(out) + "\n"


def cite(c: dict) -> str:
    return f"{c['report']} p.{c['page']}"


def bullets(items: list[str]) -> str:
    return "\n".join(f"- {i}" for i in items) or "None noted."


def record(b: Workbench) -> dict:
    return {
        "symbol": b.symbol, "quote": b.quote, "submission": b.submission, "discount_rate": b.discount,
        "scenarios": {n: {"method": c.method, "inputs": asdict(c.inputs), "result": asdict(c.result),
                          "rationale": c.rationale} for n, c in b.scenarios.items()},
        "multiples": b.multiples,
        "financials": {e.isoformat(): {"basis": y.basis, "values": y.values, "sources": y.sources}
                       for e, y in b.financials.years.items()},
    }
