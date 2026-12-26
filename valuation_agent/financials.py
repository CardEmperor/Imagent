"""Figures taken from reports, each one checked against the page it is cited to."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import date

from .reports import Report

CRORE_PER_UNIT = {
    "crore": 1.0, "lakh": 0.01, "million": 0.1, "billion": 100.0, "thousand": 1e-4, "unit": 1e-7,
}

# Money fields are stored in INR crore, `shares` in crore, `eps` in INR.
FIELDS = {
    "revenue": "Revenue from operations (excluding other income). Banks: total income",
    "other_income": "Other income",
    "profit_before_tax": "Profit before tax",
    "finance_costs": "Finance costs, including interest on leases",
    "depreciation": "Depreciation and amortisation",
    "exceptional_items": "Exceptional items: a gain adds to profit; for a charge printed as a positive number set subtract",
    "associates_profit": "Share of profit of associates and joint ventures",
    "tax": "Total tax expense",
    "net_profit": "Profit attributable to owners of the company",
    "eps": "Diluted EPS, INR per share",
    "shares": "Equity shares outstanding at year end",
    "equity": "Equity attributable to owners",
    "minority_interest": "Non-controlling interests",
    "borrowings": "Borrowings, current and non-current",
    "lease_liabilities": "Lease liabilities, current and non-current",
    "cash": "Cash and cash equivalents plus other bank balances",
    "investments": "Non-operating investments, current and non-current",
    "operating_cash_flow": "Net cash from operating activities",
    "capex": "Payments for property, plant, equipment and intangibles",
    "total_assets": "Total assets",
}


# Outflows that some statements print in brackets.
MAGNITUDES = {"capex", "finance_costs", "depreciation"}


class FinancialsError(ValueError):
    pass


def parse_number(text: str) -> float:
    """'1,23,456.7', '(1,234)', '-12' and '₹ 45' as printed in Indian accounts."""
    s = text.strip().replace("₹", "").replace("−", "-").replace("–", "-").replace(" ", "")
    negative = s.startswith("(") and s.endswith(")")
    s = s.strip("()").replace(",", "")
    if not re.fullmatch(r"-?(\d+\.?\d*|\.\d+)", s):
        raise FinancialsError(f"{text!r} is not a single printed number")
    value = float(s)
    return -value if negative else value


def appears_on_page(printed: str, page: str) -> bool:
    """Whether the digits are on the page as a whole number, not inside a longer one."""
    digits = re.sub(r"[^\d.]", "", printed)
    # PDF text extraction can put spaces around the separators.
    flat = re.sub(r"(?<=\d)\s*,\s*(?=\d)", "", page)
    return re.search(rf"(?<![\d.]){re.escape(digits)}(?!\d|\.\d)", flat) is not None


@dataclass
class Year:
    end: date
    basis: str
    values: dict[str, float] = field(default_factory=dict)
    sources: dict[str, list[dict]] = field(default_factory=dict)

    @property
    def ebit(self) -> float:
        """Operating profit before other income and one-offs."""
        v = self.need("profit_before_tax", "finance_costs", "revenue")
        return (v["profit_before_tax"] + v["finance_costs"] - self.values.get("other_income", 0)
                - self.values.get("exceptional_items", 0) - self.values.get("associates_profit", 0))

    def need(self, *names: str) -> dict[str, float]:
        missing = [n for n in names if n not in self.values]
        if missing:
            raise FinancialsError(f"record these for the year to {self.end} first: {', '.join(missing)}")
        return {n: self.values[n] for n in names}


class Financials:
    def __init__(self) -> None:
        self.years: dict[date, Year] = {}

    def latest(self) -> Year:
        if not self.years:
            raise FinancialsError("no figures recorded yet; use record_financials")
        return self.years[max(self.years)]

    def record(self, report: Report, end: date, basis: str, unit: str, items: list[dict]) -> list[str]:
        """Store the figures that are on their cited pages; return what is wrong with the others.

        A field is stored only if all its lines check out, so a sum is never partial.

        Each item is {field, printed, page} with optional `unit` and `subtract`. Repeating a
        field in one call adds the lines up (current + non-current borrowings);
        a later call replaces the field.
        """
        year = self.years.get(end)
        if year and year.basis != basis:
            raise FinancialsError(f"{end} is recorded on a {year.basis} basis; do not mix in {basis}")
        problems, failed, values, sources = [], set(), {}, {}
        for item in items:
            name, printed, page = item["field"], item["printed"], item["page"]
            try:
                if name not in FIELDS:
                    raise FinancialsError(f"unknown field {name!r}")
                number = parse_number(printed)
                if not appears_on_page(printed, report.page(page)):
                    elsewhere = [n for n, text in enumerate(report.pages, 1) if appears_on_page(printed, text)]
                    raise FinancialsError(
                        f"{printed} is not on page {page}; " + (
                            f"it is on {', '.join(map(str, elsewhere[:8]))}: cite the page of the statement"
                            if elsewhere else "it is nowhere in this report, so do not use it"))
            except (ValueError, RuntimeError) as e:
                problems.append(f"{name}: {e}")
                failed.add(name)
                continue
            item_unit = item.get("unit") or unit
            if name == "shares" and abs(number) * CRORE_PER_UNIT[item_unit] > 1e5:
                item_unit = "unit"  # no company has a lakh crore shares: this is a plain count
            if name != "eps":
                number *= CRORE_PER_UNIT[item_unit]
            if name in MAGNITUDES:
                number = abs(number)
            if item.get("subtract"):
                number = -number
            values[name] = values.get(name, 0.0) + number
            sources.setdefault(name, []).append(
                {"report": report.id, "page": page, "printed": printed,
                 "unit": "INR/share" if name == "eps" else item_unit,
                 "subtracted": bool(item.get("subtract"))})
        good = {n: v for n, v in values.items() if n not in failed}
        if good:
            year = year or self.years.setdefault(end, Year(end, basis))
            year.values.update(good)
            year.sources.update({n: sources[n] for n in good})
        return problems

    @staticmethod
    def checks(year: Year) -> list[str]:
        """Cross-checks that catch a wrong unit, column or line."""
        v, warnings = year.values, []
        if {"net_profit", "shares", "eps"} <= v.keys() and v["eps"]:
            implied = v["net_profit"] / v["shares"]
            if abs(implied / v["eps"] - 1) > 0.05:
                warnings.append(
                    f"net_profit / shares = {implied:.2f} but the reported EPS is {v['eps']:.2f}: check the "
                    "units and columns (a share issue, buyback or split during the year can also explain it)")
        if {"profit_before_tax", "tax", "net_profit"} <= v.keys():
            after_tax = v["profit_before_tax"] - v["tax"]
            if abs(after_tax - v["net_profit"]) > 0.1 * abs(after_tax):
                warnings.append(f"profit_before_tax - tax = {after_tax:,.0f} but net_profit = "
                                f"{v['net_profit']:,.0f}: expected only with large minorities, associates "
                                "or discontinued operations")
        if {"equity", "total_assets"} <= v.keys() and v["equity"] > v["total_assets"]:
            warnings.append("equity exceeds total assets")
        if {"revenue", "net_profit"} <= v.keys() and v["net_profit"] > v["revenue"]:
            warnings.append("net profit exceeds revenue")
        return warnings
