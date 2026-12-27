"""Build a public website of reports that needs no server: plain files, made once a day."""

from __future__ import annotations

import json
import shutil
from datetime import date, datetime, timezone
from pathlib import Path

import numpy as np

from . import charts, documents, quick
from .history import Panel
from .nse import NSEError
from .reports import ReportStore
from .service import FORMATS, Market, add_forecast
from .web import create_app, summary_of


class PublishError(RuntimeError):
    pass


def file_name(symbol: str) -> str:
    return symbol.replace("&", "_and_")


def most_traded(p: Panel, names: dict[str, str], count: int) -> list[str]:
    """Companies by median traded value over the last three months."""
    with np.errstate(all="ignore"):
        value = np.nan_to_num(np.nanmedian(p.value[-15:], axis=0))
    order = [p.symbols[j] for j in np.argsort(-value) if value[j] > 0]
    return [s for s in order if s in names][:count]


def build(cache: Path, out: Path, count: int = 1000, symbols: list[str] | None = None, market: Market | None = None,
          log=lambda line: None) -> int:
    """Write the site to `out`; return how many reports it holds."""
    market = market or Market(cache)
    nse, panel, forecaster = market.get(log)
    names = dict(market.symbols())
    wanted = symbols or most_traded(panel, names, count)
    store = ReportStore(cache)
    if out.exists():
        if any(out.iterdir()) and not (out / "symbols.json").exists():
            raise PublishError(f"{out} holds something other than a site; choose an empty folder")
        shutil.rmtree(out)
    (out / "reports").mkdir(parents=True)
    listed, priced = [], ""
    for n, symbol in enumerate(wanted, 1):
        try:
            v = quick.value_company(nse, store, panel, symbol)
            add_forecast(v, forecaster)
            stem = out / "reports" / file_name(symbol)
            for kind, (_, make) in FORMATS.items():
                Path(f"{stem}.{kind}").write_bytes(make(v))
            body = summary_of(v)
            if v.prices:
                Path(f"{stem}.png").write_bytes(charts.price_and_forecast(v.prices, documents.forecast_dates(v)))
            Path(f"{stem}.json").write_text(json.dumps(body, ensure_ascii=False))
        except (NSEError, ValueError, KeyError, ArithmeticError) as e:  # one odd company must not stop the rest
            log(f"skipped {symbol}: {type(e).__name__}: {e}")
            continue
        listed.append({"symbol": symbol, "name": v.name, "file": file_name(symbol)})
        priced = v.price_date
        if n % 50 == 0:
            log(f"{n} of {len(wanted)} done")
    if len(listed) < 0.8 * len(wanted):
        raise PublishError(f"only {len(listed)} of {len(wanted)} reports could be made, so the site was not finished")
    listed.sort(key=lambda x: x["symbol"])
    (out / "symbols.json").write_text(json.dumps(listed, ensure_ascii=False))
    app = create_app(None)
    with app.test_request_context():
        from flask import render_template
        (out / "index.html").write_text(render_template(
            "index.html", static=True, detailed=False, count=len(listed), priced=f"{date.fromisoformat(priced):%d %B %Y}",
            built=f"{datetime.now(timezone.utc):%d %B %Y, %H:%M} UTC"))
    for name in ("app.js", "style.css"):
        shutil.copy(Path(app.static_folder) / name, out / name)
    (out / ".nojekyll").touch()
    return len(listed)
