"""Beta of every NSE stock from daily bhavcopy files.

1. Take each day's closing prices and Nifty 50 close for the window, 1 to 5 years.
2. Compute daily percentage returns, R = close / previous close - 1, on closes adjusted for splits and bonuses.
3. Beta = Cov(R stock, R Nifty 50) / Var(R Nifty 50), over the days on which both have a return.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import numpy as np

from .history import Panel, build_panel
from .nse import NSE

YEARS = (1, 2, 3, 4, 5)
MIN_DAYS = 100  # returns needed; a year has about 245


@dataclass(frozen=True)
class Beta:
    beta: float
    correlation: float
    days: int  # daily returns used
    years: int  # the window asked for

    @property
    def label(self) -> str:
        return f"{self.years} year{'s' if self.years > 1 else ''}"


def compute(panel: Panel, years: int) -> dict[str, Beta]:
    """Beta by symbol, from a panel of consecutive trading days."""
    stock = panel.close[1:] / panel.close[:-1] - 1
    market = (panel.index[1:] / panel.index[:-1] - 1)[:, None]
    both = ~np.isnan(stock)
    n = both.sum(0)
    with np.errstate(all="ignore"):
        r, m = np.where(both, stock, 0), np.where(both, market, 0)
        r = np.where(both, r - r.sum(0) / n, 0)
        m = np.where(both, m - m.sum(0) / n, 0)
        covariance, variance = (r * m).sum(0) / (n - 1), (m * m).sum(0) / (n - 1)
        beta = covariance / variance
        correlation = covariance / np.sqrt(variance * (r * r).sum(0) / (n - 1))
    return {s: Beta(float(beta[j]), float(correlation[j]), int(n[j]), years) for j, s in enumerate(panel.symbols)
            if n[j] >= MIN_DAYS and np.isfinite(beta[j]) and np.isfinite(correlation[j])}


def daily_panel(nse: NSE, years: int, log=lambda line: None) -> Panel:
    if years not in YEARS:
        raise ValueError(f"the beta window must be {YEARS[0]} to {YEARS[-1]} years")
    last, *_ = nse.trading_day(nse.today)
    first = date(last.year - years, last.month, min(last.day, 28) if last.month == 2 else last.day)
    return build_panel(nse, first, log, daily=True)
