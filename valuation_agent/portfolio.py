"""Analyse a list of holdings and write it up.

The market data comes as one plain dictionary, `snapshot` below, so nothing here touches the network.
"""

from __future__ import annotations

import io
from dataclasses import dataclass, field
from datetime import date

import numpy as np

from . import charts, factors, lab, performance, rendering
from .rendering import DISCLAIMER, Report, Section, Table, pct, rupees, signed

MAX_HOLDINGS = 100
EQUAL = 100_000.0  # rupees put in each holding when quantities are missing


class PortfolioError(ValueError):
    pass


@dataclass
class Holding:
    symbol: str
    name: str
    sector: str
    price: float
    quantity: float
    cost: float | None  # average price paid
    closes: np.ndarray  # on the snapshot's dates, NaN before listing
    traded: float  # median daily traded value, rupees
    estimate: float | None = None
    forecast: list[float] | None = None  # six months on: low, centre, high
    weight: float = 0.0
    risk: float | None = None  # share of the portfolio's volatility
    performance: dict = field(default_factory=dict)
    factors: dict | None = None
    quality: list = field(default_factory=list)

    @property
    def value(self) -> float:
        return self.price * self.quantity

    @property
    def gain(self) -> float | None:
        return self.price / self.cost - 1 if self.cost else None

    @property
    def year(self) -> float | None:
        return self.performance["returns"][-1]["stock"]


@dataclass
class Portfolio:
    dates: list[date]
    holdings: list[Holding]  # largest first
    unknown: list[str]
    equal: bool  # quantities were missing, so every holding counts the same
    nifty: np.ndarray
    history: np.ndarray  # value of today's holdings on each date
    left_out: list[str]  # too new to be in the history
    performance: dict
    sectors: list[tuple[str, float]]
    factor_record: list[dict] = field(default_factory=list)

    @property
    def value(self) -> float:
        return sum(h.value for h in self.holdings)

    @property
    def invested(self) -> float | None:
        if self.equal or any(h.cost is None for h in self.holdings):
            return None
        return sum(h.cost * h.quantity for h in self.holdings)


def clean(rows) -> list[tuple[str, float | None, float | None]]:
    """Check rows of {symbol, quantity, cost}, and add up repeats of a symbol."""
    if not isinstance(rows, list) or not rows:
        raise PortfolioError("Add at least one holding.")
    if len(rows) > MAX_HOLDINGS:
        raise PortfolioError(f"A portfolio can have up to {MAX_HOLDINGS} holdings.")
    merged: dict[str, list] = {}
    for r in rows:
        symbol = r.get("symbol") if isinstance(r, dict) else None
        if not isinstance(symbol, str) or not symbol.strip() or len(symbol) > 20:
            raise PortfolioError("Every holding needs an NSE symbol.")
        symbol, numbers = symbol.strip().upper(), []
        for k, label in (("quantity", "quantity"), ("cost", "average price")):
            x = r.get(k)
            if x in (None, ""):
                numbers.append(None)
            elif isinstance(x, bool) or not isinstance(x, (int, float)) or not 0 < x < 1e12:
                raise PortfolioError(f"The {label} of {symbol} must be a number above zero.")
            else:
                numbers.append(float(x))
        merged.setdefault(symbol, []).append(numbers)
    out = []
    for symbol, lots in merged.items():
        if any(q is None for q, _ in lots):
            out.append((symbol, None, lots[0][1]))
            continue
        quantity = sum(q for q, _ in lots)
        cost = None if any(c is None for _, c in lots) else sum(q * c for q, c in lots) / quantity
        out.append((symbol, quantity, cost))
    return out


def analyse(rows, snapshot: dict) -> Portfolio:
    """`snapshot`: {"dates", "nifty", "companies": {symbol: {"name", "sector", "closes", "traded", "beta", "factors", "quality", "estimate",
    "forecast"}}, "factor_record"}."""
    entered, companies = clean(rows), snapshot["companies"]
    dates = [date.fromisoformat(d) for d in snapshot["dates"]]
    nifty = np.array(snapshot["nifty"], float)
    known = [x for x in entered if x[0] in companies]
    unknown = [s for s, _, _ in entered if s not in companies]
    if not known:
        raise PortfolioError("None of these symbols traded on NSE on the last trading day. Check the symbols.")
    equal = any(q is None for _, q, _ in known)
    holdings = []
    for symbol, quantity, cost in known:
        c = companies[symbol]
        closes = np.array([np.nan if x is None else x for x in c["closes"]], float)
        price = float(closes[-1])
        holdings.append(Holding(symbol, c["name"], c.get("sector") or "Not classified", price,
                                EQUAL / price if equal else quantity, cost, closes, c["traded"], c.get("estimate"), c.get("forecast"),
                                performance=performance.measure(dates, closes, nifty, daily=c.get("beta")),
                                factors=c.get("factors"), quality=c.get("quality") or []))
    total = sum(h.value for h in holdings)
    for h in holdings:
        h.weight = h.value / total
    holdings.sort(key=lambda h: -h.weight)

    # Follow today's holdings back through the past year, leaving out any listed since.
    start = next(i for i, d in enumerate(dates) if (dates[-1] - d).days <= 371)
    filled = {h.symbol: _filled(h.closes) for h in holdings}
    old = [h for h in holdings if not np.isnan(filled[h.symbol][start])]
    left_out = [h.symbol for h in holdings if h not in old]
    if sum(h.weight for h in old) < .5:  # mostly new listings: too little to call a history of the portfolio
        history = np.full(len(dates), np.nan)
        history[-1] = total
    else:
        history = np.sum([filled[h.symbol] * h.quantity for h in old], axis=0)
        history[:start] = np.nan
        _risk(old, [filled[h.symbol] for h in old], performance.weekly(dates), start)
    # Beta is linear, so a portfolio's is the average of its holdings', by weight.
    measured = [h for h in holdings if h.performance["beta"] is not None]
    covered = sum(h.weight for h in measured)
    daily = {"beta": sum(h.weight * h.performance["beta"] for h in measured) / covered, "label": measured[0].performance["label"]
             } if covered > .5 else None
    sectors: dict[str, float] = {}
    for h in holdings:
        sectors[h.sector] = sectors.get(h.sector, 0) + h.weight
    return Portfolio(dates, holdings, unknown, equal, nifty, history, left_out, performance.measure(dates, history, nifty, daily=daily),
                     sorted(sectors.items(), key=lambda x: -x[1]), snapshot.get("factor_record") or [])


def _filled(closes: np.ndarray) -> np.ndarray:
    out = closes.copy()
    for i in range(1, len(out)):
        if np.isnan(out[i]):
            out[i] = out[i - 1]
    return out


def _risk(holdings: list[Holding], closes: list[np.ndarray], weeks: list[int], start: int) -> None:
    rows = [i for i in weeks if i >= start]
    if len(rows) < 26:
        return
    moves = np.diff(np.log(np.array(closes)[:, rows]), axis=1)
    w = np.array([h.weight for h in holdings])
    part = w * (np.atleast_2d(np.cov(moves)) @ w)
    if part.sum() > 0:
        for h, x in zip(holdings, part / part.sum()):
            h.risk = float(x)


def points(p: Portfolio) -> list[str]:
    """What stands out, most important first. Observations, not advice."""
    out, hs = [], p.holdings
    if p.unknown:
        out.append(f"Not included, because the symbol did not trade on NSE on the last day: {', '.join(p.unknown)}.")
    if p.equal:
        out.append("Some quantities are missing, so every holding is treated as the same size. Add quantities for a true picture.")
    if hs[0].weight > .25 and len(hs) > 1 and not p.equal:
        out.append(f"{hs[0].symbol} is {hs[0].weight:.0%} of the portfolio. A 30% fall in it alone would take {hs[0].weight * .3:.0%} off the total.")
    sector, share = p.sectors[0]
    if share > .4 and len(hs) > 2:
        out.append(f"{share:.0%} is in one sector, {sector}." if sector != "Not classified" else
                   f"{share:.0%} is in companies outside the Nifty 500, for which there is no sector here. Smaller companies are usually riskier.")
    risky = max((h for h in hs if h.risk is not None), key=lambda h: h.risk - h.weight, default=None)
    if risky and risky.risk > 1.5 * risky.weight and risky.risk > .15:
        out.append(f"{risky.symbol} is {risky.weight:.0%} of the money but {risky.risk:.0%} of the ups and downs.")
    for h in hs:
        days = h.value / (.2 * h.traded) if h.traded > 0 else float("inf")
        if not p.equal and days > 3:
            out.append(f"{h.symbol} trades thinly, about ₹{h.traded / 1e5:,.1f} lakh a day. Selling the whole holding could take "
                       + (f"about {days:,.0f} trading days" if days < 250 else "many months") + " without moving the price.")
    deep = [h for h in hs if h.gain is not None and h.gain < -.2]
    if deep:
        out.append("Down more than 20% from cost: " + ", ".join(f"{h.symbol} ({h.gain:.0%}, needs {h.cost / h.price - 1:+.0%} to recover)" for h in deep)
                   + ". What you paid does not affect what a share does next; judge each on its prospects.")
    weak = [h for h in hs if h.performance["average_40"] and h.price < h.performance["average_40"]
            and h.year is not None and h.year < p.performance["returns"][-1]["nifty"] - .2]
    if weak:
        out.append("More than 20 points behind the Nifty 50 over a year and still below the 40-week average: "
                   + ", ".join(h.symbol for h in weak) + ".")
    high = [h for h in hs if h.estimate and h.price > 1.25 * h.estimate]
    if high:
        out.append("Priced more than 25% above what fixed rules make of recent results: "
                   + ", ".join(f"{h.symbol} (₹{rupees(h.price)} against ₹{rupees(h.estimate)})" for h in high) + ".")
    if len(hs) < 5:
        out.append(f"With {len(hs)} holding{'s' if len(hs) > 1 else ''}, one company's bad news matters a lot.")
    b = p.performance["beta"]
    if b is not None:
        out.append(f"If the Nifty 50 fell 10%, past behaviour suggests a move of about {-10 * b:+.0f}% here, though it could be much more.")
    if p.left_out:
        out.append(f"Listed less than a year ago, so left out of the past performance: {', '.join(p.left_out)}.")
    return out


def headline(p: Portfolio) -> str:
    n = f"{len(p.holdings)} holding{'s' if len(p.holdings) > 1 else ''}"
    day = f"{p.dates[-1]:%d %B %Y}"
    if p.equal:
        return f"{n}, treated as equal in size, at prices of {day}."
    text = f"{n} worth ₹{p.value:,.0f} at prices of {day}"
    return text + (f", {p.value / p.invested - 1:+.1%} on the ₹{p.invested:,.0f} invested." if p.invested else ".")


def summary(p: Portfolio) -> list[str]:
    known = p.performance["returns"][-1]["stock"] is not None
    return [performance.verdict(p.performance, "Today's holdings") + " This follows the shares you hold now, not your past trades."
            if known else "Most of the portfolio listed within the past year, so there is no history to compare with the Nifty 50."]


def holdings_table(p: Portfolio) -> Table:
    rows = []
    for h in p.holdings:
        rows.append([h.symbol, f"₹{h.price:,.2f}", pct(h.weight)] + ([] if p.equal else [
            f"{h.quantity:,.0f}" if h.quantity == int(h.quantity) else f"{h.quantity:,.2f}", f"₹{h.value:,.0f}",
            "" if h.cost is None else f"₹{h.cost:,.2f}", "" if h.gain is None else f"{h.gain:+.1%}"]))
    return Table(["Company", "Price", "Share of total"] + ([] if p.equal else ["Quantity", "Value", "Average cost", "Gain"]), rows)


def outlook_table(p: Portfolio) -> Table:
    return Table(["Company", "1 year", "Ahead of Nifty 50", "Beta", "Trend", "Rule-based value", "80% range in 6 months"], [
        [h.symbol, signed(h.year), "n/a" if h.year is None else f"{(h.year - p.performance['returns'][-1]['nifty']) * 100:+.0f} points",
         "n/a" if h.performance["beta"] is None else f"{h.performance['beta']:.2f}",
         performance.trend(h.performance, h.price).split(":")[0].capitalize().replace("Not enough history", "n/a"),
         f"₹{rupees(h.estimate)}" if h.estimate else "none",
         f"₹{rupees(h.forecast[0])} to ₹{rupees(h.forecast[2])}" if h.forecast else "none"] for h in p.holdings])


def sections(p: Portfolio) -> list[Section]:
    out = [Section("Summary", summary(p)), Section("Points to look at", [points(p)]), Section("Holdings", [holdings_table(p)])]
    perf = p.performance
    if perf["returns"][-1]["stock"] is not None:
        rows = [i for i in range(len(p.dates)) if not np.isnan(p.history[i])]
        lines = [("Portfolio", [(p.dates[i], p.history[i]) for i in rows]), ("Nifty 50", [(p.dates[i], p.nifty[i]) for i in rows])]
        shown = [x for x in performance.indicators(perf, p.history[-1], "portfolio") if not x[0].startswith(("Average", "Place"))]
        out.append(Section("Performance against the Nifty 50", [
            charts.rebased(lines),
            Table(["Period", "Portfolio", "Nifty 50", "Ahead of the Nifty 50"], [
                [r["period"], signed(r["stock"]), signed(r["nifty"]),
                 "n/a" if None in (r["stock"], r["nifty"]) else f"{(r['stock'] - r['nifty']) * 100:+.0f} points"] for r in perf["returns"]]),
            Table(["Indicator", "Value", "What it means"], [list(x) for x in shown], words=(2,)),
            "The portfolio's beta is the average of its holdings' daily betas, weighted by value."]
            + ([note] if (note := performance.footnote(perf, "portfolio")) else [])))
    out.append(Section("Where the money and the risk are", [
        charts.shares([(h.symbol, h.weight, h.risk) for h in p.holdings[:15]]),
        "Risk is each holding's part of the portfolio's weekly ups and downs over the past year."
        + (" The 15 largest holdings are shown." if len(p.holdings) > 15 else ""),
        Table(["Sector", "Share of total"], [[s, pct(w)] for s, w in p.sectors])]))
    out.append(Section("Each holding", [
        outlook_table(p),
        "The rule-based value applies fixed rules to recent results. It is shown only where those rules fit the company. The range comes "
        "from a neural network that sees past prices only; about four in five prices have ended inside such ranges."]))
    out.append(factor_section(p))
    out.append(rules_section(p))
    return out


def rules_section(p: Portfolio) -> Section:
    return lab.portfolio_section([(h.symbol, h.weight, h.price, h.performance) for h in p.holdings], p.performance,
                                 None if p.equal else p.value, float(p.nifty[-1]), lab.Tested.load())


def factor_section(p: Portfolio) -> Section:
    return factors.portfolio_section([(h.symbol, h.weight, h.factors, h.quality) for h in p.holdings], p.factor_record)


def report(p: Portfolio) -> Report:
    return Report("Portfolio report", headline(p), sections(p), f"Prices to {p.dates[-1].isoformat()}")


def docx(p: Portfolio) -> bytes:
    return rendering.docx(report(p))


def pdf(p: Portfolio) -> bytes:
    return rendering.pdf(report(p))


def xlsx(p: Portfolio) -> bytes:
    """Holdings with live formulas, so that changing a price or quantity updates the totals."""
    import xlsxwriter

    out = io.BytesIO()
    book = xlsxwriter.Workbook(out, {"in_memory": True, "strings_to_formulas": False, "strings_to_urls": False})
    base = {"font_name": "Calibri", "font_size": 11, "valign": "top"}
    f = {k: book.add_format({**base, **x}) for k, x in {
        "text": {}, "wrap": {"text_wrap": True}, "bold": {"bold": True}, "title": {"bold": True, "font_size": 16},
        "head": {"bold": True, "bg_color": "#EEF3F9", "bottom": 1, "text_wrap": True, "align": "right"},
        "headleft": {"bold": True, "bg_color": "#EEF3F9", "bottom": 1}, "pct": {"num_format": "0.0%"},
        "rupee": {"num_format": "₹#,##0.00"}, "whole": {"num_format": "₹#,##0"}, "two": {"num_format": "0.00"},
        "in": {"num_format": "#,##0.00", "font_color": "#0000FF", "bg_color": "#FFFBE6"},
        "total": {"num_format": "₹#,##0", "bold": True, "top": 1}, "totalpct": {"num_format": "0.0%", "bold": True, "top": 1},
        "date": {"num_format": "dd mmm yyyy", "align": "left"}}.items()}

    s = book.add_worksheet("Summary")
    s.set_column(0, 0, 120)
    s.write_string(0, 0, "Portfolio report", f["title"])
    s.write_string(1, 0, headline(p), f["bold"])
    row = 3
    for title, lines in (("Summary", summary(p)), ("Points to look at", points(p))):
        s.write_string(row, 0, title, f["bold"])
        for line in lines:
            row += 1
            s.write_string(row, 0, line, f["wrap"])
        row += 2
    s.write_string(row, 0, DISCLAIMER, f["text"])
    s.fit_to_pages(1, 0)

    s = book.add_worksheet("Holdings")
    s.set_column(0, 0, 16)
    s.set_column(1, 2, 28)
    s.set_column(3, 17, 14)
    heads = ["Symbol", "Company", "Sector", "Quantity", "Average cost", "Price", "Invested", "Value", "Gain", "Share of total",
             "Share of risk", "1 year", "Nifty 50, 1 year", "Beta, daily", "Weekly beta¹", "Rule-based value", "Low, 6 months", "High, 6 months"]
    for c, h in enumerate(heads):
        s.write_string(0, c, h, f["head"] if c > 2 else f["headleft"])
    n = len(p.holdings)
    nifty = p.performance["returns"][-1]["nifty"]
    for r, h in enumerate(p.holdings, 1):
        a = r + 1
        for c, x in enumerate((h.symbol, h.name, h.sector)):
            s.write_string(r, c, x, f["text"])
        s.write_number(r, 3, h.quantity, f["in"])
        if h.cost:
            s.write_number(r, 4, h.cost, f["in"])
            s.write_formula(r, 6, f"=D{a}*E{a}", f["whole"], h.cost * h.quantity)
            s.write_formula(r, 8, f"=F{a}/E{a}-1", f["pct"], h.gain)
        s.write_number(r, 5, h.price, f["in"])
        s.write_formula(r, 7, f"=D{a}*F{a}", f["whole"], h.value)
        s.write_formula(r, 9, f"=H{a}/H${n + 2}", f["pct"], h.weight)
        extra = (h.risk, h.year, nifty, h.performance["beta"], h.performance["weekly_beta"], h.estimate, *((h.forecast[0], h.forecast[2]) if h.forecast else (None, None)))
        for c, (x, kind) in enumerate(zip(extra, ("pct", "pct", "pct", "two", "two", "rupee", "rupee", "rupee")), 10):
            if x is not None:
                s.write_number(r, c, x, f[kind])
    s.write_string(n + 1, 0, "Total", f["bold"])
    if p.invested:
        s.write_formula(n + 1, 6, f"=SUM(G2:G{n + 1})", f["total"], p.invested)
        s.write_formula(n + 1, 8, f"=H{n + 2}/G{n + 2}-1", f["totalpct"], p.value / p.invested - 1)
    s.write_formula(n + 1, 7, f"=SUM(H2:H{n + 1})", f["total"], p.value)
    if p.equal:
        s.write_string(n + 3, 0, "Quantities were missing, so each holding is set to ₹1,00,000. Type your own in the blue cells.", f["text"])
    s.write_string(n + 5, 0, performance.FOOTNOTE.format(what="share"), f["text"])
    s.freeze_panes(1, 1)

    from .workbook import write_section
    write_section(book.add_worksheet("Factors"), f, factor_section(p))
    write_section(book.add_worksheet("Trend and borrowing"), f, rules_section(p))

    s = book.add_worksheet("Sectors")
    s.set_column(0, 0, 36)
    s.write_string(0, 0, "Sector", f["headleft"])
    s.write_string(0, 1, "Share of total", f["head"])
    for r, (name, w) in enumerate(p.sectors, 1):
        s.write_string(r, 0, name, f["text"])
        s.write_formula(r, 1, f"=SUMIF(Holdings!C2:C{n + 1},A{r + 1},Holdings!H2:H{n + 1})/Holdings!H{n + 2}", f["pct"], w)
    rows = [i for i in range(len(p.dates)) if not np.isnan(p.history[i])]
    if len(rows) > 1:
        from datetime import datetime
        s = book.add_worksheet("History")
        s.set_column(0, 2, 18)
        for c, h in enumerate(("Date", "Today's holdings", "Nifty 50")):
            s.write_string(0, c, h, f["head"] if c else f["headleft"])
        for r, i in enumerate(rows, 1):
            d = p.dates[i]
            s.write_datetime(r, 0, datetime(d.year, d.month, d.day), f["date"])
            s.write_number(r, 1, float(p.history[i]), f["whole"])
            s.write_number(r, 2, float(p.nifty[i]), f["two"])
        s.freeze_panes(1, 0)
    book.close()
    return out.getvalue()


FORMATS = {"xlsx": xlsx, "pdf": pdf, "docx": docx}


def for_page(p: Portfolio) -> dict:
    return {"headline": headline(p), "blocks": rendering.for_page(sections(p)), "price_date": p.dates[-1].isoformat()}
