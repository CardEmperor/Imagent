"""Build a public website of reports that needs no server: plain files, made once a day."""

from __future__ import annotations

import io
import json
import shutil
import zipfile
from datetime import date, datetime, timezone
from pathlib import Path

import numpy as np

from . import charts, documents, quick, snapshot
from .history import Panel
from .nse import NSEError
from .reports import ReportStore
from .service import FORMATS, Market, add_forecast
from .web import create_app, performance_chart, summary_of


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


# What a visitor's browser needs to analyse a portfolio: Pyodide, packages from its own distribution, and pure
# Python wheels placed beside them.
PYODIDE_FILES = ("pyodide.mjs", "pyodide.asm.mjs", "pyodide.asm.wasm", "python_stdlib.zip", "pyodide-lock.json")
PYODIDE_PACKAGES = ("numpy", "matplotlib", "lxml", "pillow", "charset-normalizer", "typing-extensions")
PURE_WHEELS = ("reportlab", "python_docx", "xlsxwriter")
OUR_MODULES = ("__init__", "charts", "performance", "portfolio", "rendering")


def add_browser_python(source: Path, out: Path) -> None:
    """Copy the parts of an unpacked Pyodide release that the portfolio page uses."""
    out.mkdir()
    for name in PYODIDE_FILES:
        shutil.copy(source / name, out / name)
    packages = json.loads((source / "pyodide-lock.json").read_text())["packages"]
    todo, done = list(PYODIDE_PACKAGES), set()
    while todo:
        name = todo.pop()
        if name not in done:
            done.add(name)
            todo += packages[name]["depends"]
            shutil.copy(source / packages[name]["file_name"], out)
    wheels = []
    for name in PURE_WHEELS:
        found = sorted(source.glob(f"{name}-*-none-any.whl"))
        if not found:
            raise PublishError(f"no {name} wheel in {source}; run: pip download --no-deps -d {source} {name}")
        shutil.copy(found[-1], out)
        wheels.append(found[-1].name)
    ours = io.BytesIO()
    with zipfile.ZipFile(ours, "w", zipfile.ZIP_DEFLATED) as z:
        for name in OUR_MODULES:
            z.write(Path(__file__).parent / f"{name}.py", f"valuation_agent/{name}.py")
    (out / "analysis.zip").write_bytes(ours.getvalue())
    (out / "contents.json").write_text(json.dumps({"packages": list(PYODIDE_PACKAGES), "wheels": wheels}))


def build(cache: Path, out: Path, count: int = 1000, symbols: list[str] | None = None, market: Market | None = None,
          browser_python: Path | None = None, log=lambda line: None) -> int:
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
    listed, priced, estimates = [], "", {}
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
            if picture := performance_chart(v):
                Path(f"{stem}_nifty.png").write_bytes(picture)
            if v.value is not None:
                estimates[symbol] = v.value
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
    if browser_python:
        add_browser_python(browser_python, out / "python")
        (out / "market.json").write_text(json.dumps(snapshot.take(nse, panel, forecaster, names, estimates),
                                                    ensure_ascii=False, separators=(",", ":")))
    app = create_app(None)
    with app.test_request_context():
        from flask import render_template
        (out / "index.html").write_text(render_template(
            "index.html", static=True, detailed=False, portfolio=browser_python is not None, count=len(listed), priced=f"{date.fromisoformat(priced):%d %B %Y}",
            built=f"{datetime.now(timezone.utc):%d %B %Y, %H:%M} UTC"))
    static = Path(app.static_folder)
    for name in ("app.js", "style.css"):
        shutil.copy(static / name, out / name)
    if browser_python:
        for name in ("holdings.js", "portfolio.js", "portfolio-worker.js"):
            shutil.copy(static / name, out / name)
        shutil.copytree(static / "ocr", out / "ocr")
    (out / ".nojekyll").touch()
    return len(listed)
