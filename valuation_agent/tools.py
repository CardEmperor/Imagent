"""The agent's tools.

The model picks sources and assumptions. Base-year figures, prices, share counts
and all arithmetic come from this module, so a valuation can always be traced
to a page of a report or an NSE file.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Literal

from pydantic import BaseModel

from . import models
from .beta import MIN_DAYS, Beta, compute, daily_panel
from .financials import FIELDS, Financials, FinancialsError
from .llm import Tool
from .models import DCFInputs, ExcessReturnInputs
from .nse import NSE, NSEError, dividends_since, share_factor
from .reports import Report, ReportError, ReportStore, fetch, page_links

Unit = Literal["crore", "lakh", "million", "billion", "thousand", "unit"]
Field = Literal[tuple(FIELDS)]
ScenarioName = Literal["bear", "base", "bull"]


class Figure(BaseModel):
    field: Field
    printed: str
    page: int
    unit: Unit | None = None
    subtract: bool = False


REQUIRED = {
    "run_dcf": ("revenue", "other_income", "profit_before_tax", "finance_costs", "tax", "net_profit", "eps", "shares",
                "equity", "cash", "borrowings", "lease_liabilities", "investments"),
    "run_excess_return": ("net_profit", "eps", "shares", "equity"),
}

# Where to look first in a report.
STATEMENTS = {
    "profit_and_loss": ("consolidated statement of profit and loss", "consolidated profit and loss account",
                        "statement of profit and loss", "profit and loss account"),
    "balance_sheet": ("consolidated balance sheet", "balance sheet"),
    "cash_flow": ("consolidated statement of cash flows", "consolidated cash flow statement",
                  "statement of cash flows", "cash flow statement"),
}


@dataclass
class Scenario:
    name: str
    method: str
    inputs: DCFInputs | ExcessReturnInputs
    result: object
    rationale: str


@dataclass
class Workbench:
    """State of one valuation."""

    symbol: str
    nse: NSE
    store: ReportStore
    financials: Financials = field(default_factory=Financials)
    quote: dict | None = None
    discount: dict | None = None
    scenarios: dict[str, Scenario] = field(default_factory=dict)
    multiples: list[dict] = field(default_factory=list)
    betas: dict[str, Beta] | None = None  # from daily returns; computed on first use
    beta_years: int = 1
    risk_free_rate: float | None = None  # set by the user, overrides the estimate
    submission: dict | None = None

    # ---- market data

    def get_market_data(self) -> dict:
        """Latest NSE close, and dividends, splits and bonuses since the last balance sheet or in the past 5 years."""
        q = self._quote()
        actions = self.nse.corporate_actions(self.symbol)
        return {**q, "corporate_actions": [
            {"ex_date": a.ex_date.isoformat(), "purpose": a.purpose, "share_factor": round(a.share_factor, 4),
             "dividend": a.dividend} for a in actions]}

    def get_price_risk(self) -> dict:
        """Beta against the Nifty 50 from daily returns, adjusted for splits and bonuses, and the earlier weekly beta."""
        if self.betas is None:
            self.betas = compute(daily_panel(self.nse, self.beta_years), self.beta_years)
        found = self.betas.get(self.symbol)
        if found is None:
            raise NSEError(f"{self.symbol} has under {MIN_DAYS} daily returns; use a comparable company's beta or 1.0, and say so")
        return {"beta": round(found.beta, 3), "adjusted_beta": round(found.beta * 2 / 3 + 1 / 3, 3), "correlation": round(found.correlation, 3),
                "daily_returns": found.days, "window": found.label, "weekly_two_year": self.nse.price_risk(self.symbol)}

    def get_index_multiples(self, index: str) -> dict:
        """An NSE index's P/E, P/B and dividend yield now and over the last three years.

        Args:
            index: NSE index name, e.g. "Nifty IT", "Nifty Bank", "Nifty FMCG", "Nifty 50".
        """
        return self.nse.index_ratios(index)

    def get_government_yield(self) -> dict:
        """Yield on Government of India bonds of about 10 years, for the risk-free rate."""
        if self.risk_free_rate is not None:
            return {"yield": self.risk_free_rate, "source": "given by the user"}
        return self.nse.government_yield()

    # ---- documents

    def list_filings(self) -> dict:
        """Annual reports and recent quarterly results this company has filed with NSE, with URLs."""
        out = {"annual_reports": self.nse.annual_reports(self.symbol)}
        try:
            out["quarterly_results"] = self.nse.result_filings(self.symbol)
        except NSEError as e:
            out["quarterly_results_error"] = str(e)
        return out

    def list_page_links(self, url: str, contains: str = "") -> dict:
        """Links on a web page, documents first. Use it on a company's investor-relations pages.

        Args:
            url: Address of the page.
            contains: Only return links whose text or URL contains this, ignoring case.
        """
        body, content_type, final = fetch(url)
        if "html" not in content_type.lower():
            raise ReportError(f"{final} is {content_type or 'not HTML'}; use open_report for documents")
        links = [link for link in page_links(body, final)
                 if contains.lower() in (link["text"] + link["url"]).lower()]
        return {"url": final, "links": links[:120], "omitted": max(len(links) - 120, 0)}

    def open_report(self, url: str) -> dict:
        """Download a report (PDF, ZIP holding one, or web document) and extract its text. Returns the report id.

        Args:
            url: Its address from list_filings or list_page_links.
        """
        session = self.nse.session if "nseindia." in url else None
        report = self.store.open(url, session)
        return {"report": report.id, "pages": len(report.pages), "first_page": report.page(1)[:600],
                "likely_pages": likely_pages(report)}

    def search_report(self, report: str, query: str) -> list[dict]:
        """Find pages of an open report. Matches words, so use the terms a report would print.

        Args:
            report: Report id.
            query: For example "consolidated statement of profit and loss".
        """
        return self.store.get(report).search(query)

    def read_report_pages(self, report: str, first: int, last: int) -> str:
        """Text of up to 6 consecutive pages. Page numbers are PDF pages, not the printed ones.

        Args:
            report: Report id.
            first: First page.
            last: Last page, inclusive.
        """
        if not 0 <= last - first < 6:
            raise ReportError("ask for 1 to 6 pages, in order")
        r = self.store.get(report)
        return "\n\n".join(f"=== {report} page {n} ===\n{r.page(n)}" for n in range(first, last + 1))

    # ---- figures

    def record_financials(self, report: str, year_end: str, basis: Literal["consolidated", "standalone"],
                          unit: Unit, figures: list[Figure]) -> dict:
        """placeholder"""
        source = self.store.get(report)
        if not source.is_pdf:
            raise FinancialsError("record full-year figures from an annual report PDF; "
                                  "use quarterly filings and web pages only to inform assumptions")
        problems = self.financials.record(
            source, date.fromisoformat(year_end), basis, unit,
            [f if isinstance(f, dict) else f.model_dump() for f in figures])
        # A changed base makes earlier runs stale.
        self.scenarios.clear()
        self.multiples.clear()
        missing = {}
        if self.financials.years:
            have = self.financials.latest().values
            missing = {kind: [f for f in fields if f not in have] for kind, fields in REQUIRED.items()}
        return {"not_recorded": problems, "still_needed_for_the_latest_year": missing, **self.summary()}

    record_financials.__doc__ = """Store one year's figures from an open report. Each is checked against the cited page.

        Figures that are not on their page are refused and listed; the rest are stored. To add lines up, repeat the field in one
        call: borrowings = current + non-current. A later call replaces a field. The prior-year column
        of a report can be recorded as its own year. Returns derived ratios and warnings.

        Fields: """ + "; ".join(f"{k}: {v}" for k, v in FIELDS.items()) + """.

        Args:
            report: Report id.
            year_end: Balance-sheet date, YYYY-MM-DD.
            basis: Use consolidated statements when the company publishes them.
            unit: Unit the statement is printed in.
            figures: Each has field, printed (the number exactly as printed, e.g. "1,62,990" or "(45)"),
                page, unit only when it differs from the statement's (share counts often do), and
                subtract to take a line away instead of adding it.
        """

    def summary(self) -> dict:
        years, previous = [], None
        for end in sorted(self.financials.years):
            y = self.financials.years[end]
            v = y.values
            row = {"year_end": end.isoformat(), "basis": y.basis,
                   "values_inr_crore": {k: round(x, 2) for k, x in v.items()},
                   "warnings": self.financials.checks(y)}
            derived = {}
            if {"revenue", "profit_before_tax", "finance_costs"} <= v.keys():
                derived["ebit_margin"] = y.ebit / v["revenue"]
                if {"equity", "tax"} <= v.keys():
                    capital = invested_capital(v)
                    if capital > 0:
                        derived["revenue_to_invested_capital"] = v["revenue"] / capital
                        derived["roic"] = y.ebit * (1 - v["tax"] / v["profit_before_tax"]) / capital
            if {"tax", "profit_before_tax"} <= v.keys() and v["profit_before_tax"] > 0:
                derived["effective_tax_rate"] = v["tax"] / v["profit_before_tax"]
            if {"net_profit", "equity"} <= v.keys():
                derived["roe_on_closing_equity"] = v["net_profit"] / v["equity"]
            if {"operating_cash_flow", "capex", "net_profit"} <= v.keys() and v["net_profit"] > 0:
                derived["fcf_to_net_profit"] = (v["operating_cash_flow"] - v["capex"]) / v["net_profit"]
            if previous and "revenue" in v and "revenue" in previous:
                derived["revenue_growth"] = v["revenue"] / previous["revenue"] - 1
            row["derived"] = {k: round(x, 4) for k, x in derived.items()}
            years.append(row)
            previous = v
        return {"years": years}

    # ---- valuation

    def _quote(self) -> dict:
        if self.quote is None:
            self.quote = self.nse.quote(self.symbol)
        return self.quote

    def _per_share_basis(self) -> dict:
        """Share count, dividends and time between the balance sheet and the price."""
        year, q = self.financials.latest(), self._quote()
        v = year.need("shares", "net_profit", "eps")
        if v["eps"] and not 1 / 1.5 < v["net_profit"] / v["shares"] / v["eps"] < 1.5:
            raise FinancialsError(
                f"net_profit / shares is {v['net_profit'] / v['shares']:,.4g} but the reported EPS is {v['eps']:,.2f}, "
                "so the share count is wrong. Record the number of shares, not the share capital in rupees, "
                f"with its unit; about {v['net_profit'] / v['eps']:,.2f} crore shares are expected")
        priced = date.fromisoformat(q["date"])
        actions = self.nse.corporate_actions(self.symbol)
        factor = share_factor(actions, year.end, priced)
        other = [f"{a.ex_date}: {a.purpose}" for a in actions if year.end < a.ex_date <= priced
                 and a.share_factor == 1 and not a.dividend]
        elapsed = (priced - year.end).days / 365.25
        if elapsed < 0:
            raise FinancialsError(f"the latest balance sheet ({year.end}) is after the price date ({priced})")
        return {"shares": v["shares"] * factor, "share_factor": factor,
                "dividends": dividends_since(actions, year.end, priced),
                "years_elapsed": elapsed, "unadjusted_events": other}

    def set_discount_rate(self, risk_free_rate: float, equity_risk_premium: float, beta: float,
                          pre_tax_cost_of_debt: float, tax_rate: float, rationale: str) -> dict:
        """Set the cost of equity (CAPM) and WACC. Weights use NSE market cap and recorded debt net of cash.

        Args:
            risk_free_rate: From get_government_yield, as a decimal.
            equity_risk_premium: Premium for Indian equities over that yield, as a decimal.
            beta: Usually the adjusted beta from get_price_risk.
            pre_tax_cost_of_debt: As a decimal.
            tax_rate: Marginal rate, e.g. 0.2517 under section 115BAA.
            rationale: Where each input came from, with dates or URLs.
        """
        if self.risk_free_rate is not None and abs(risk_free_rate - self.risk_free_rate) > 1e-6:
            raise FinancialsError(f"the user set the risk-free rate to {self.risk_free_rate}")
        for name, x, low, high in (("risk_free_rate", risk_free_rate, .03, .12),
                                   ("equity_risk_premium", equity_risk_premium, .02, .12),
                                   ("beta", beta, .2, 3), ("pre_tax_cost_of_debt", pre_tax_cost_of_debt, .03, .25),
                                   ("tax_rate", tax_rate, 0, .45)):
            if not low <= x <= high:
                raise FinancialsError(f"{name}={x} is outside {low}-{high}; rates are decimals")
        year, shares = self.financials.latest(), self._per_share_basis()["shares"]
        market_cap = shares * self._quote()["close"]
        v = year.values
        # Debt matched by cash and deposits does not make capital cheaper.
        debt = max(v.get("borrowings", 0) + v.get("lease_liabilities", 0) - v.get("cash", 0) - v.get("investments", 0), 0)
        ke = models.cost_of_equity(risk_free_rate, beta, equity_risk_premium)
        self.discount = {
            "risk_free_rate": risk_free_rate, "equity_risk_premium": equity_risk_premium, "beta": beta,
            "pre_tax_cost_of_debt": pre_tax_cost_of_debt, "tax_rate": tax_rate, "cost_of_equity": ke,
            "wacc": models.wacc(ke, pre_tax_cost_of_debt, tax_rate, market_cap, debt),
            "market_cap_cr": market_cap, "net_debt_cr": debt, "rationale": rationale}
        self.scenarios.clear()
        return self.discount

    def _rates(self, terminal_growth: float) -> dict:
        if self.discount is None:
            raise FinancialsError("call set_discount_rate first")
        if terminal_growth > self.discount["risk_free_rate"]:
            raise FinancialsError("terminal growth above the risk-free rate implies outgrowing the economy forever")
        return self.discount

    def run_dcf(self, scenario: ScenarioName, growth: float, high_growth_years: int, target_ebit_margin: float,
                sales_to_capital: float, terminal_growth: float, terminal_roic: float, rationale: str) -> dict:
        """Ten-year FCFF valuation from the latest recorded year. Not for banks, NBFCs or insurers.

        Growth holds for high_growth_years, then falls evenly to terminal_growth in year 10. The EBIT margin
        moves evenly to its target over five years. Reinvestment is the rise in revenue / sales_to_capital.
        Also returns the growth rate the market price implies.

        Args:
            scenario: Which case this is. Running a case again replaces it.
            growth: Annual revenue growth in the high-growth years, as a decimal.
            high_growth_years: 1 to 10.
            target_ebit_margin: As a decimal, before other income.
            sales_to_capital: Extra revenue per rupee reinvested. Compare revenue_to_invested_capital.
            terminal_growth: Nominal INR growth forever; at most the risk-free rate.
            terminal_roic: Return on new capital after year 10; close to WACC unless the moat is durable.
            rationale: Evidence for these assumptions, citing report pages.
        """
        rates, year, per_share = self._rates(terminal_growth), self.financials.latest(), self._per_share_basis()
        v = year.values
        year.need("revenue", "cash")
        inputs = DCFInputs(
            revenue=v["revenue"], ebit_margin=year.ebit / v["revenue"],
            debt=v.get("borrowings", 0) + v.get("lease_liabilities", 0),
            cash_and_investments=v["cash"] + v.get("investments", 0),
            minority_interest=v.get("minority_interest", 0), shares=per_share["shares"], growth=growth,
            target_ebit_margin=target_ebit_margin, tax_rate=rates["tax_rate"], sales_to_capital=sales_to_capital,
            wacc=rates["wacc"], cost_of_equity=rates["cost_of_equity"], terminal_growth=terminal_growth,
            terminal_roic=terminal_roic, high_growth_years=high_growth_years,
            years_elapsed=per_share["years_elapsed"], distributions_per_share=per_share["dividends"])
        return self._keep(scenario, "FCFF DCF", inputs, models.dcf(inputs), rationale, per_share)

    def run_excess_return(self, scenario: ScenarioName, roe: float, terminal_roe: float, growth: float,
                          high_growth_years: int, terminal_growth: float, rationale: str) -> dict:
        """Ten-year excess-return valuation on recorded book equity, for banks, NBFCs and insurers.

        ROE and book growth hold for high_growth_years, then move evenly to their terminal values in year 10.

        Args:
            scenario: Which case this is. Running a case again replaces it.
            roe: Return on opening equity in the high-growth years, as a decimal.
            terminal_roe: ROE after year 10; close to the cost of equity unless the franchise is durable.
            growth: Growth in book equity, at most roe. 1 - growth / roe is the payout this implies.
            high_growth_years: 1 to 10.
            terminal_growth: Nominal INR growth forever; at most the risk-free rate.
            rationale: Evidence for these assumptions, citing report pages.
        """
        rates, year, per_share = self._rates(terminal_growth), self.financials.latest(), self._per_share_basis()
        inputs = ExcessReturnInputs(
            book_value=year.need("equity")["equity"], shares=per_share["shares"], roe=roe, terminal_roe=terminal_roe,
            growth=growth, terminal_growth=terminal_growth, cost_of_equity=rates["cost_of_equity"],
            high_growth_years=high_growth_years, years_elapsed=per_share["years_elapsed"],
            distributions_per_share=per_share["dividends"])
        return self._keep(scenario, "Excess return", inputs, models.excess_return(inputs), rationale, per_share)

    def _keep(self, name, method, inputs, result, rationale, per_share) -> dict:
        self.scenarios[name] = Scenario(name, method, inputs, result, rationale)
        price = self._quote()["close"]
        out = models.as_dict(result)
        out["forecast"] = [{k: round(x, 4) if isinstance(x, float) else x for k, x in r.items()}
                           for r in out["forecast"]]
        what, implied = models.market_implied(inputs, price)
        return {"scenario": name, "price": price, "upside": round(result.value_per_share / price - 1, 4),
                f"{what}_implied_by_price": implied and round(implied, 4),
                "share_and_dividend_adjustments": per_share, "taken_as_zero": self.taken_as_zero(),
                "cautions": self.cautions(), **out}

    def cautions(self) -> list[str]:
        """Doubtful choices the code can see. Shown to the model as it works, and to the reader."""
        year, out = self.financials.latest(), []
        if len(self.financials.years) < 2:
            out.append("Only one year of figures is recorded, so growth and margins have no history to compare with.")
        page = next((c for c in year.sources.get("profit_before_tax", [])), None)
        if page and "exceptional_items" not in year.values and re.search(
                r"exceptional items?\b", self.store.get(page["report"]).page(page["page"]), re.I):
            out.append(f"Page {page['page']} mentions exceptional items but none are recorded. If there was a charge or "
                       "gain, the base-year margin is distorted.")
        for s in self.scenarios.values():
            if isinstance(s.inputs, DCFInputs) and s.name != "bull":
                now, target = s.inputs.ebit_margin, s.inputs.target_ebit_margin
                if target > now + .02:
                    out.append(f"The {s.name} case raises the EBIT margin to {target:.1%} from {now:.1%} in the base year. "
                               "That needs strong evidence.")
        return out

    def taken_as_zero(self) -> list[str]:
        """Balance-sheet lines the equity bridge uses that were never recorded."""
        used = ("borrowings", "lease_liabilities", "minority_interest", "investments")
        return [f for f in used if f not in self.financials.latest().values]

    def run_multiples(self, index: str) -> dict:
        """Cross-check: the latest recorded EPS and book value at an NSE index's own P/E and P/B.

        Args:
            index: The sector index closest to the company, e.g. "Nifty IT".
        """
        year, per_share, price = self.financials.latest(), self._per_share_basis(), self._quote()["close"]
        v = year.need("net_profit", "equity")
        ratios = self.nse.index_ratios(index)
        out = {"index": ratios["index"], "date": ratios["date"], "price": price}
        for ratio, base in (("P/E", v["net_profit"]), ("P/B", v["equity"])):
            unit, r = base / per_share["shares"], ratios[ratio]
            out[ratio] = {"company_per_share": round(unit, 2),
                          "company_multiple": round(price / unit, 2) if unit > 0 else None, "index": r}
            if unit > 0:
                out[ratio]["value_at_index_multiple"] = {
                    k: round(unit * r[k], 1) for k in ("current", "median") if r.get(k)}
        self.multiples = [m for m in self.multiples if m["index"] != out["index"]] + [out]
        return out

    def review_progress(self) -> dict:
        """What has been recorded so far: figures, discount rate and scenario values. Use it if you lose track."""
        out = {"open_reports": {r.id: r.url for r in self.store.opened()}, "discount_rate": self.discount,
               "scenarios": {n: round(s.result.value_per_share, 1) for n, s in self.scenarios.items()},
               "multiples_done": [m["index"] for m in self.multiples]}
        return {**self.summary(), **out}

    def submit_valuation(self, bear_weight: float, base_weight: float, bull_weight: float, business: str,
                         thesis: str, risks: list[str], data_gaps: list[str]) -> str:
        """Finish. The written report's tables are filled in from the recorded figures and model runs.

        Args:
            bear_weight: Probability of the bear case. The three weights sum to 1.
            base_weight: Probability of the base case.
            bull_weight: Probability of the bull case.
            business: Two or three sentences on what the company earns money from.
            thesis: What drives the value, how it compares with the price and what the price implies.
            risks: What would change the value most, one per entry.
            data_gaps: Anything missing, stale, estimated or unverified. Empty only if there is nothing.
        """
        weights = {"bear": bear_weight, "base": base_weight, "bull": bull_weight}
        missing = [s for s in weights if s not in self.scenarios]
        if missing:
            raise FinancialsError(f"run these scenarios first: {', '.join(missing)}")
        if min(weights.values()) < 0 or abs(sum(weights.values()) - 1) > .001:
            raise FinancialsError("weights must be non-negative and sum to 1")
        values = [self.scenarios[s].result.value_per_share for s in weights]
        if not values[0] <= values[1] <= values[2]:
            raise FinancialsError(f"bear <= base <= bull does not hold: {[round(x, 1) for x in values]}")
        self.submission = {"weights": weights, "business": business, "thesis": thesis, "risks": risks,
                           "data_gaps": data_gaps,
                           "value_per_share": sum(w * x for w, x in zip(weights.values(), values))}
        return "Submitted."


def likely_pages(report: Report) -> dict[str, list[int]]:
    out = {}
    for name, titles in STATEMENTS.items():
        for title in titles:
            if pages := [h["page"] for h in report.search(title) if h["heading"]][:3]:
                out[name] = pages
                break
    out["share_count"] = [n for n, text in enumerate(report.pages, 1)
                          if re.search(r"at the end of the (?:year|period)|outstanding at the end", text, re.I)
                          and re.search(r"number of (?:equity )?shares", text, re.I)
                          and re.search(r"\d,\d{2,3},\d{2,3}", text)][:4]
    return out


def invested_capital(v: dict[str, float]) -> float:
    return (v["equity"] + v.get("minority_interest", 0) + v.get("borrowings", 0)
            + v.get("lease_liabilities", 0) - v.get("cash", 0) - v.get("investments", 0))


TOOLS = ("get_market_data", "get_price_risk", "get_government_yield", "get_index_multiples", "list_filings", "list_page_links",
         "open_report", "search_report", "read_report_pages", "record_financials", "set_discount_rate",
         "run_dcf", "run_excess_return", "run_multiples", "review_progress", "submit_valuation")

EXPECTED_ERRORS = (NSEError, ReportError, ValueError)


def build_tools(bench: Workbench) -> dict[str, Tool]:
    return {name: Tool(getattr(bench, name)) for name in TOOLS}


def workbench(symbol: str, cache_dir: Path) -> Workbench:
    return Workbench(symbol.upper(), NSE(cache_dir), ReportStore(cache_dir))
