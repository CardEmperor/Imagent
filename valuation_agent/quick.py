"""A valuation in about a minute, from the results companies file with NSE. No language model.

The filings are structured, so the figures need no reading. The assumptions follow fixed rules,
stated in the report, and the user can replace the two that matter most.
"""

from __future__ import annotations

import csv
import io
import re
import statistics
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import date

import numpy as np

from . import models
from .beta import Beta
from .financials import CRORE_PER_UNIT, parse_number
from .factors import quality_tests
from .history import Panel
from .models import DCFInputs, ExcessReturnInputs, ValuationError
from .nse import ARCHIVES, NSE, NSEError, _date, dividends_since, share_factor
from .performance import measure
from .reports import ReportError, ReportStore
from .screen import current_face_values, filing_unit, last_half_year

TAX = 0.2517
EQUITY_PREMIUM = 0.055
COST_OF_DEBT = 0.085
FITS = (0.5, 2.0)  # value / price outside this is withheld unless the user chose the assumptions
WEIGHTS = {"bear": 0.25, "base": 0.5, "bull": 0.25}

SECTOR_INDEX = {
    "Information Technology": "Nifty IT", "Financial Services": "Nifty Financial Services",
    "Fast Moving Consumer Goods": "Nifty FMCG", "Healthcare": "NIFTY Healthcare Index",
    "Metals & Mining": "Nifty Metal", "Automobile and Auto Components": "Nifty Auto", "Realty": "Nifty Realty",
    "Oil Gas & Consumable Fuels": "NIFTY Oil & Gas", "Power": "Nifty Energy",
    "Consumer Durables": "NIFTY Consumer Durables", "Media Entertainment & Publication": "Nifty Media",
}


class CannotValue(ValueError):
    """The company's filings do not support an automatic valuation; the message says why."""


@dataclass
class Filing:
    """One results filing: income for the year to date, balance sheet at its end. INR crore."""

    end: date
    basis: str
    url: str
    kind: str  # company, lender or bank
    values: dict[str, float]


@dataclass
class QuickCase:
    name: str
    method: str
    inputs: object
    value: float
    rationale: str
    result: dict = field(default_factory=dict)


@dataclass
class Valuation:
    """Everything a report needs, whichever way it was produced."""

    symbol: str
    name: str
    price_date: str
    price: float
    method: str = ""
    cases: dict[str, QuickCase] = field(default_factory=dict)
    weights: dict[str, float] = field(default_factory=lambda: dict(WEIGHTS))
    summary: list[str] = field(default_factory=list)
    cautions: list[str] = field(default_factory=list)
    discount: dict | None = None
    figures: tuple[list[str], list[list]] | None = None  # header, rows of label + numbers
    multiples: list[dict] = field(default_factory=list)
    sources: list[tuple[str, str]] = field(default_factory=list)
    prices: list[tuple[date, float]] = field(default_factory=list)
    performance: dict | None = None
    factors: dict | None = None  # scores against the market, see factors.py
    quality: list[tuple[str, str, bool]] = field(default_factory=list)
    factor_record: list[dict] = field(default_factory=list)
    forecast: list[dict] = field(default_factory=list)
    forecast_note: str = ""
    forecast_report: dict | None = None
    not_valued: str = ""
    model_text: bool = False  # the summary was written by a language model

    @property
    def value(self) -> float | None:
        return sum(self.weights[n] * c.value for n, c in self.cases.items()) if self.cases else None


def read_filing(text: str) -> tuple[str, dict[str, float]]:
    """(kind, values). Income is the year-to-date column."""
    unit = filing_unit(text)
    if not unit:
        raise CannotValue("the filing does not state its unit")
    if "Gross premium income" in text or "Policyholders" in text[:6000]:
        raise CannotValue("insurers file in a form this tool does not value")
    scale = CRORE_PER_UNIT[unit]

    def number(cell: str) -> float | None:
        try:
            return parse_number(cell)
        except ValueError:
            return None

    def find(label: str, column: int = -1, factor: float = scale) -> float | None:
        """First line whose label matches, read from a column of its numbers."""
        for line in re.findall(rf"^(?:[^|\n]{{1,8}}\| |\d+ )?{label}(?: [\d,.() -]+)?((?: \| [^|\n]*)+)$", text, re.M | re.I):
            cells = [x for x in map(number, line.split("|")[1:]) if x is not None]
            if cells:
                return cells[column] * factor
        return None

    if re.search(r"^Reserves and surplus \|", text, re.M):
        kind = "bank"
        found = {
            "revenue": find("Total income"), "profit": find(r"Net Profit \(loss\) after taxes minority interest[^|\n]*"),
            "eps": find(r"Diluted earnings per share after extraordinary items", factor=1),
            "capital_only": find("Capital"), "reserves": find("Reserves and surplus"),
        }
        if found["capital_only"] is not None and found["reserves"] is not None:
            found["equity"] = found["capital_only"] + found["reserves"]
    else:
        kind = "company" if re.search(r"^Borrowings, current", text, re.M) else "lender"
        found = {
            "revenue": find("Revenue from operations") if kind == "company" else find("Total income"),
            "other_income": find("Other income"), "finance_costs": find("Finance costs"),
            "profit_before_tax": find("Total profit before tax"), "exceptional_items": find("Exceptional items"),
            "tax": find("Total tax expenses"),
            "profit": find(r"Profit or loss, attributable to owners of parent") or find(r"Total profit \(loss\) for period"),
            "eps": find(r"Diluted earnings (?:\(loss\) )?per share from continuing(?: and discontinued)? operations", factor=1),
            "equity": find("Total equity attributable to owners of parent") or find("Total equity"),
            "minority_interest": find("Non controlling interest"), "total_assets": find("Total assets"),
            "projects": find("Capital work-in-progress"), "cash": find("Cash and cash equivalents"), "bank_balances": find("Bank balance other than[^|\n]*"),
        }
        if kind == "company":
            found |= {"borrowings": (find("Borrowings, non-current") or 0) + (find("Borrowings, current") or 0),
                      "investments": (find("Current investments") or 0) + (find("Non-current investments") or 0),
                      "lease_liabilities": sum(parse_number(x) * scale for x in re.findall(
                          r"^\d+ \| Lease liabilit\w+ \| ([\d,.]+)$", text, re.M | re.I))}
        else:
            found |= {"investments": find("Investments"), "loans": find("Loans")}
    found |= {"paid_up": find("Paid-up equity share capital"),
              "face": find("Face value of equity share capital", factor=1)}
    return kind, {k: v for k, v in found.items() if v is not None}


def load_filings(nse: NSE, store: ReportStore, symbol: str, end: date) -> dict[date, Filing]:
    """The filings needed for the last twelve months and the growth before them."""
    wanted = {end, date(end.year if end.month == 9 else end.year - 1, 3, 31), date(end.year - 1, end.month, end.day),
              date(end.year - 1, 3, 31)}
    listed = [f for f in nse.result_filings(symbol) if f["url"] and _date(f["quarter_end"] or "") in wanted]
    needed = {d for d in wanted if d >= date(end.year - 1, end.month, end.day)}  # the oldest year only adds a growth rate
    options: dict[str, dict[date, list[str]]] = {"Consolidated": {}, "Standalone": {}}
    for f in listed:
        options.setdefault(f["basis"], {}).setdefault(_date(f["quarter_end"]), []).append(f["url"])
    # Consolidated results where they go back far enough, else whichever basis covers more of what is needed.
    basis = max(options, key=lambda b: (len(needed & options[b].keys()), b == "Consolidated"))

    def load(item) -> Filing | None:
        day, urls = item
        for url in urls:  # newest first; a replaced filing can be missing from the archive
            try:
                kind, values = read_filing("\n".join(store.open(url, nse.session).pages))
                return Filing(day, basis, url, kind, values)
            except ReportError:
                continue
        if day in needed:
            raise CannotValue(f"its results to {day:%B %Y} could not be opened from NSE's archive")
        return None

    with ThreadPoolExecutor(4) as pool:
        return {f.end: f for f in pool.map(load, options[basis].items()) if f}


LABELS = {"projects": "Projects under construction"}
INCOME = ("revenue", "other_income", "finance_costs", "profit_before_tax", "exceptional_items", "tax", "profit", "eps")


def last_twelve_months(filings: dict[date, Filing], end: date) -> tuple[dict[str, float], str]:
    """Income for the year to `end`, and how it was put together."""
    if end not in filings:
        raise CannotValue(f"no results filed for {end:%d %B %Y}")
    now = filings[end].values
    if end.month == 3:
        return {k: now[k] for k in INCOME if k in now}, f"year to {end:%B %Y}"
    year, before = date(end.year, 3, 31), date(end.year - 1, end.month, end.day)
    if year not in filings:
        raise CannotValue(f"no results filed for the year to {year:%B %Y}; the company may be newly listed or demerged")
    if before not in filings:
        full = filings[year].values
        return {k: full[k] for k in INCOME if k in full}, (
            f"year to {year:%B %Y}; the half year to {before:%B %Y} is not on NSE, so it cannot be brought up to date")
    a, b = filings[year].values, filings[before].values
    return ({k: a[k] + now[k] - b[k] for k in INCOME if k in a and k in now and k in b},
            f"year to March {end.year} plus the half year to {end:%B %Y} less the half year to {before:%B %Y}")


def past_growth(filings: dict[date, Filing], end: date) -> list[float]:
    """Year-on-year revenue growth in the last full year and the last half year, where filed."""
    out = []
    for later in sorted({end, date(end.year, 3, 31)}):
        earlier = date(later.year - 1, later.month, later.day)
        if later in filings and earlier in filings:
            a, b = filings[earlier].values.get("revenue", 0), filings[later].values.get("revenue", 0)
            if a > 0:
                out.append(b / a - 1)
    return out


def discount_beta(found: Beta | None) -> dict:
    """The daily beta, pulled towards 1 when prices say little about it."""
    if found is None:
        return {"beta": 1.0, "note": "too little price history to measure, so 1.0"}
    trust = min(max(found.correlation, 0) / 0.5, 1)
    used = min(max(1 + (found.beta * 2 / 3 + 1 / 3 - 1) * trust, 0.8), 1.3)
    return {"beta": round(used, 2), "note": f"{found.beta:.2f} from {found.days} daily returns over {found.label}, with a correlation of "
            f"{found.correlation:.2f}, pulled towards 1"}


def clamp(x: float, low: float, high: float) -> float:
    return min(max(x, low), high)


def value_company(nse: NSE, store: ReportStore, p: Panel, symbol: str, growth: float | None = None,
                  margin: float | None = None, risk_free: float | None = None,
                  betas: dict[str, Beta] | None = None) -> Valuation:
    """`growth` and `margin` replace the base case's; for lenders `margin` is the return on equity."""
    quote = nse.quote(symbol)
    v = Valuation(quote["symbol"], quote["name"].title(), quote["date"], quote["close"])
    j = p.symbols.index(symbol) if symbol in p.symbols else None
    if j is not None:
        v.prices = [(d, float(x)) for d, x in zip(p.dates, p.close[:, j]) if not np.isnan(x)]
    found = (betas or {}).get(v.symbol)
    v.performance = against_market(nse, p, v, found)
    v.sources.append(("Prices, index ratios and corporate actions", "https://www.nseindia.in"))
    try:
        _fill(v, nse, store, p, growth, margin, risk_free, found)
    except (CannotValue, ValuationError, ReportError) as e:
        v.cases, v.method, v.not_valued = {}, "", str(e)
        v.cautions = [c for c in v.cautions if "not adjusted for" in c or "share count" in c]
        v.summary.insert(0, f"No automatic valuation: {e}.")
    return v


def _fill(v: Valuation, nse: NSE, store: ReportStore, p: Panel, growth, margin, risk_free, found) -> None:
    priced = date.fromisoformat(v.price_date)
    end = last_half_year(priced)
    filings = load_filings(nse, store, v.symbol, end)
    for day in sorted(filings, reverse=True):
        v.sources.append((f"{filings[day].basis} results to {day:%d %B %Y}", filings[day].url))
    year, how = last_twelve_months(filings, end)
    sheet, kind = filings[end].values, filings[end].kind
    earlier = filings.get(date(end.year - 1, end.month, end.day))
    v.quality = quality_tests(year, sheet, filings[end].values, earlier and earlier.values, kind)
    header, rows = ["₹ crore", "Income used"], []
    ordered = sorted(filings, reverse=True)
    header += [f"{'Year' if d.month == 3 else 'Half year'} to {d:%b %Y}" for d in ordered]
    for k in INCOME:
        if k in year:
            rows.append([k.replace("_", " ").capitalize() if k != "eps" else "EPS (₹)", year[k]]
                        + [filings[d].values.get(k) for d in ordered])
    for k in ("equity", "borrowings", "lease_liabilities", "cash", "bank_balances", "investments", "projects", "loans", "total_assets"):
        if k in sheet:
            rows.append([f"{LABELS.get(k, k.replace('_', ' ').capitalize())} (period end)", None] + [filings[d].values.get(k) for d in ordered])
    v.figures = (header, rows)

    if not sheet.get("paid_up") or not sheet.get("face"):
        faces = current_face_values(nse)
        if not sheet.get("paid_up") or not faces.get(v.symbol):
            raise CannotValue("the filing does not give the number of shares")
        shares = sheet["paid_up"] / faces[v.symbol]
        factor = 1.0
    else:
        shares = sheet["paid_up"] / sheet["face"]
        factor = share_factor(nse.corporate_actions(v.symbol), end, priced)
    shares *= factor
    actions = nse.corporate_actions(v.symbol)
    timing = {"years_elapsed": (priced - end).days / 365.25, "distributions_per_share": dividends_since(actions, end, priced)}
    for a in actions:
        if end < a.ex_date <= priced and a.share_factor == 1 and not a.dividend and "meeting" not in a.purpose.lower():
            v.cautions.append(f"{a.purpose.strip()} on {a.ex_date:%d %B %Y}, after the balance sheet, is not adjusted for.")
    if "profit" in year and year["profit"] > 0 and "eps" in filings[end].values and filings[end].values["eps"]:
        implied = filings[end].values["profit"] / (shares / factor) / filings[end].values["eps"]
        if not 0.8 < implied < 1.25:
            v.cautions.append("Profit divided by the share count does not match the reported EPS. Shares may have been "
                              "issued or cancelled recently, so check the count.")

    rf = risk_free or nse.government_yield()["yield"]
    b = discount_beta(found)
    ke = rf + b["beta"] * EQUITY_PREMIUM
    v.discount = {"risk_free_rate": rf, "beta": b["beta"], "equity_risk_premium": EQUITY_PREMIUM, "cost_of_equity": ke,
                  "rationale": f"Government bond yield {'given by you' if risk_free else 'estimated from NSE bond trades'}. "
                  f"Beta: {b['note']}. The {EQUITY_PREMIUM:.1%} equity premium is a judgement."}
    market_cap = shares * v.price
    v.multiples = multiples(nse, p, v, year.get("profit"), sheet.get("equity"), shares)
    v.summary.append(f"Income covers the {how}. Market value is ₹{market_cap:,.0f} crore.")
    equity = sheet.get("equity")
    if not equity or equity <= 0:
        raise CannotValue("the company has no positive net worth")
    if kind == "company":
        _dcf(v, year, sheet, filings, end, shares, timing, ke, rf, market_cap, growth, margin)
    else:
        prior = filings.get(date(end.year - 1, end.month, end.day))
        roe = year["profit"] / ((equity + prior.values["equity"]) / 2 if prior and "equity" in prior.values else equity)
        assets = sheet.get("total_assets") or 0
        if kind == "lender" and margin is None and roe < 0.06 and assets and (sheet.get("investments") or 0) / assets > 0.5:
            _net_assets(v, sheet, shares, end)
        else:
            _excess(v, equity, prior, shares, timing, ke, rf, roe, growth, margin)
    value = v.value
    if growth is None and margin is None and not FITS[0] <= value / v.price <= FITS[1]:
        raise CannotValue(f"fixed rules give a value {'under half' if value < v.price else 'over twice'} the market price. "
                          "At that distance the rules do not fit the company: the market is pricing in something recent "
                          "results do not show, such as faster growth, a recovery or a one-off. It needs assumptions of its own")
    v.summary.insert(0, f"The three cases average ₹{value:,.0f} a share against a price of ₹{v.price:,.2f}, "
                     f"a difference of {value / v.price - 1:+.0%}.")


def _dcf(v, year, sheet, filings, end, shares, timing, ke, rf, market_cap, growth, margin) -> None:
    for k in ("revenue", "profit_before_tax", "finance_costs"):
        if k not in year:
            raise CannotValue(f"the filings do not give {k.replace('_', ' ')}")
    # An exceptional charge is filed as a negative number.
    ebit = (year["profit_before_tax"] + year["finance_costs"] - year.get("other_income", 0)
            - year.get("exceptional_items", 0))
    if year["revenue"] <= 0:
        raise CannotValue("the company has no revenue")
    now = ebit / year["revenue"]
    if now <= 0.005 and margin is None:
        raise CannotValue(f"operating profit over the last twelve months is ₹{ebit:,.0f} crore. A cash-flow value would "
                          "rest on a guessed recovery; enter a target margin to assume one")
    debt = sheet.get("borrowings", 0) + sheet.get("lease_liabilities", 0)
    cash = sheet.get("cash", 0) + sheet.get("bank_balances", 0) + sheet.get("investments", 0)
    minority = sheet.get("minority_interest", 0)
    net = max(debt - cash, 0)  # debt matched by deposits does not make capital cheaper
    wacc = models.wacc(ke, COST_OF_DEBT, TAX, market_cap, net)
    v.discount["wacc"] = wacc
    v.discount["rationale"] += f" Debt is weighted net of cash, at {COST_OF_DEBT:.1%} before tax."
    # Projects under construction earn nothing yet: value them at cost, and leave them out of capital turnover.
    projects = sheet.get("projects", 0)
    capital = sheet["equity"] + minority + debt - cash - projects
    turnover = clamp(year["revenue"] / capital if capital > 0 else 4, 0.4, 4)
    past = past_growth(filings, end)
    typical = statistics.mean(past) if past else 0.10
    base = growth if growth is not None else clamp((typical + 0.10) / 2, 0.02, 0.20)
    target = margin if margin is not None else now
    terminal = min(0.05, rf - 0.015)
    seen = " and ".join(f"{g:.0%}" for g in past) or "not available"
    if growth is None:
        v.cautions.append(f"Growth is a rule, not a view: halfway between recent growth ({seen}) and 10%. Change it if you know better.")
    if past and max(past) - min(past) > 0.15:
        v.cautions.append("Recent growth is uneven, so the growth assumption is weak.")
    if margin is not None and margin > now + 0.02:
        v.cautions.append(f"Your target margin of {margin:.1%} is above the {now:.1%} earned in the last twelve months.")
    if abs(year.get("exceptional_items", 0)) > 0.1 * abs(ebit):
        v.cautions.append("There were large exceptional items in the last twelve months. They are left out of the margin.")
    v.method = "Free cash flow (DCF)"
    settings = {"bear": (-0.04, 0.85, 0.01, -0.005), "base": (0, 1.0, 0.03, 0), "bull": (0.04, 1.12, 0.06, 0.005)}
    for name, (dg, m, spread, dt) in settings.items():
        # Assume new investment at least earns the discount rate: past goodwill and idle capacity are not repeated.
        worthwhile = wacc / max(target * m * (1 - TAX), 0.001)
        i = DCFInputs(
            revenue=year["revenue"], ebit_margin=now, debt=debt, cash_and_investments=cash + projects, minority_interest=minority,
            shares=shares, growth=base + dg, target_ebit_margin=target * m, tax_rate=TAX, sales_to_capital=max(turnover, worthwhile),
            wacc=wacc, cost_of_equity=ke, terminal_growth=terminal + dt, terminal_roic=wacc + spread, **timing)
        r = models.dcf(i)
        v.cases[name] = QuickCase(name, v.method, i, max(r.value_per_share, 0), (
            f"Revenue grows {i.growth:.1%} a year for five years, then slows to {i.terminal_growth:.1%} by year ten. "
            f"The operating margin moves from {now:.1%} to {i.target_ebit_margin:.1%}."), models.as_dict(r))
        if r.value_per_share < 0:
            v.cautions.append(f"In the {name} case the debt exceeds the value of the business, so it is shown as zero.")
    name, implied = models.market_implied(v.cases["base"].inputs, v.price)
    if projects > 0.1 * market_cap:
        v.cautions.append(f"Projects under construction are added at their cost of ₹{projects:,.0f} crore.")
    if implied is None and v.price > v.cases["base"].value or (implied or 0) > 0.25:
        v.cautions.insert(0, "These rules cannot explain the price. The market expects faster or longer growth, or higher "
                          "margins, than recent results show. Read the value as what recent results alone support, not as a target.")
    v.summary.append(f"The price implies revenue growth of {implied:.1%} a year for five years; the rules would assume {base:.1%}."
                     if implied is not None else "No plausible growth rate explains the price under these rules.")


def _excess(v, equity, prior, shares, timing, ke, rf, roe, growth, margin) -> None:
    base = margin if margin is not None else clamp(roe, 0.02, 0.25)
    past = equity / prior.values["equity"] - 1 if prior and prior.values.get("equity", 0) > 0 else 0.10
    terminal = min(0.05, rf - 0.015)
    g = growth if growth is not None else clamp((past + 0.10) / 2, 0.04, 0.18)
    v.method = "Excess return on equity"
    for name, m in {"bear": 0.85, "base": 1.0, "bull": 1.12}.items():
        r = base * m
        end_roe = max(ke + (r - ke) * 0.5, terminal + 0.01)
        i = ExcessReturnInputs(book_value=equity, shares=shares, roe=r, terminal_roe=end_roe, growth=min(g, 0.9 * r),
                               terminal_growth=terminal, cost_of_equity=ke, **timing)
        out = models.excess_return(i)
        v.cases[name] = QuickCase(name, v.method, i, max(out.value_per_share, 0), (
            f"Return on equity of {r:.1%} for five years, moving halfway to the {ke:.1%} cost of equity by year ten. "
            f"Net worth grows {i.growth:.1%} a year."), models.as_dict(out))
    v.cautions.append(f"Return on equity over the last twelve months was {roe:.1%}. The rules do not look at loan quality or capital ratios.")
    _, implied = models.market_implied(v.cases["base"].inputs, v.price)
    if implied is None and v.price > v.cases["base"].value or (implied or 0) > 1.4 * base:
        v.cautions.insert(0, "These rules cannot explain the price. The market expects faster or longer growth, or higher "
                          "returns, than recent results show. Read the value as what recent results alone support, not as a target.")
    if implied is not None:
        v.summary.append(f"The price implies a lasting return on equity of {implied:.1%}; the rules would start at {base:.1%}.")


DISCOUNTS = {"bear": 0.45, "base": 0.20, "bull": 0.0}


def _net_assets(v, sheet, shares, end) -> None:
    per_share = sheet["equity"] / shares
    v.method = "Net assets"
    for name, d in DISCOUNTS.items():
        v.cases[name] = QuickCase(name, v.method, {"net_assets_per_share": per_share, "discount": d}, per_share * (1 - d),
                                  f"Net assets of ₹{per_share:,.0f} a share less a holding-company discount of {d:.0%}.")
    v.summary.append("Most assets are investments and little is earned on them, so it is valued as a holding company on net assets.")
    v.cautions += [f"Net assets are as filed for {end:%d %B %Y}. The portfolio has moved since, and unlisted holdings may be carried at cost.",
                   "The discounts are judgements. Indian holding companies have traded from above net assets to 60% below."]


def industries(nse: NSE) -> dict[str, str]:
    """Industry of each Nifty 500 company, by symbol."""
    path = nse.dir / f"nifty500_{nse.today}.csv"
    if not path.exists():
        r = nse._get(f"{ARCHIVES}/content/indices/ind_nifty500list.csv")
        if r.status_code != 200:
            return {}
        path.write_text(r.text, encoding="utf-8")
    return {r["Symbol"]: r["Industry"] for r in csv.DictReader(io.StringIO(path.read_text(encoding="utf-8"))) if r.get("Symbol")}


def industry(nse: NSE, symbol: str) -> str:
    return industries(nse).get(symbol, "")


def as_dict(found: Beta | None) -> dict | None:
    return found and {"beta": found.beta, "correlation": found.correlation, "days": found.days, "label": found.label}


def index_history(nse: NSE, p: Panel, name: str) -> np.ndarray:
    """An index's closes on the panel's dates."""
    memory = nse.__dict__.setdefault("_index_closes", {})
    for d in p.dates:
        if d not in memory:
            closes = {}
            for r in nse.indices(d) or []:
                try:
                    closes[r["Index Name"].lower()] = float(r["Closing Index Value"])
                except (KeyError, ValueError):
                    pass
            memory[d] = closes
    return np.array([memory[d].get(name.lower(), np.nan) for d in p.dates])


def against_market(nse: NSE, p: Panel, v: Valuation, found: Beta | None) -> dict | None:
    if v.symbol not in p.symbols:
        return None
    sector = SECTOR_INDEX.get(industry(nse, v.symbol))
    closes = index_history(nse, p, sector) if sector else None
    if closes is not None and np.isnan(closes).all():
        sector = closes = None
    out = measure(p.dates, p.close[:, p.column(v.symbol)], p.index, closes, as_dict(found))
    first = v.prices[0][0] if v.prices else p.dates[0]
    return out | {
        "nifty_prices": [(d, float(x)) for d, x in zip(p.dates, p.index) if d >= first], "sector_index": sector,
        "sector_prices": [(d, float(x)) for d, x in zip(p.dates, closes) if d >= first and not np.isnan(x)] if sector else []}


def multiples(nse: NSE, p: Panel, v: Valuation, profit, equity, shares) -> list[dict]:
    """The company's P/E and P/B beside its sector index, now and at the median of the past year's month-ends."""
    index = SECTOR_INDEX.get(industry(nse, v.symbol), "Nifty 500")
    history: dict[str, list[float]] = {"P/E": [], "P/B": []}
    for i in p.month_ends():
        try:
            rows = nse.indices(p.dates[i]) or []
        except NSEError:
            continue
        row = next((r for r in rows if r["Index Name"].lower() == index.lower()), None)
        for k in history:
            try:
                history[k].append(float(row[k]))
            except (TypeError, KeyError, ValueError):
                pass
    out = []
    for k, amount in (("P/E", profit), ("P/B", equity)):
        if amount and history[k]:
            per_share = amount / shares
            median = statistics.median(history[k])
            out.append({"ratio": k, "index": index, "company": v.price / per_share if per_share > 0 else None,
                        "index_now": history[k][-1], "index_median": median,
                        "value_at_index": per_share * history[k][-1] if per_share > 0 else None})
    return out
