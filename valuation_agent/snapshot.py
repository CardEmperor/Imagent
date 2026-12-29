"""The market data a portfolio report needs, as one plain dictionary."""

from __future__ import annotations

import warnings

import numpy as np

from .beta import Beta
from .forecast import SavedForecaster
from .history import Panel
from .nse import NSE
from .quick import as_dict, industries


def take(nse: NSE, panel: Panel, forecaster: SavedForecaster | None, names: dict[str, str],
         estimates: dict[str, float], betas: dict[str, Beta], scores: dict[str, dict],
         quality: dict[str, list], record: list[dict], only: list[str] | None = None) -> dict:
    """Every company that traded on the last day, or those in `only`. `estimates`: rule-based values by symbol."""
    sectors = industries(nse)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        traded = np.nan_to_num(np.nanmedian(panel.value[-15:], axis=0)) * 1e7
    companies = {}
    for j, symbol in enumerate(panel.symbols):
        if symbol not in names or np.isnan(panel.close[-1, j]) or (only is not None and symbol not in only):
            continue
        forecast = None
        if forecaster is not None:
            try:
                last = forecaster.forecast(symbol)[-1]
                forecast = [round(last[k], 2) for k in ("low", "price", "high")]
            except ValueError:
                pass
        value = estimates.get(symbol)
        companies[symbol] = {
            "name": names[symbol], "sector": sectors.get(symbol, ""), "traded": round(float(traded[j])),
            "closes": [None if np.isnan(x) else round(float(x), 2) for x in panel.close[:, j]],
            "beta": as_dict(betas.get(symbol)), "factors": scores.get(symbol), "quality": quality.get(symbol, []),
            "estimate": None if value is None else round(value, 2), "forecast": forecast}
    return {"dates": [d.isoformat() for d in panel.dates], "nifty": [round(float(x), 2) for x in panel.index], "companies": companies,
            "factor_record": record}
