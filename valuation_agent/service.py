"""Reports on request: shared market data, one job queue, files in three formats."""

from __future__ import annotations

import re
import threading
import time
import uuid
from collections import OrderedDict
from dataclasses import dataclass, field
from datetime import date, timedelta
from pathlib import Path
from queue import Empty, Full, Queue
from typing import Callable

from . import documents, factors, lab, portfolio, quick, snapshot, workbook
from .agent import AgentError, run
from .beta import Beta, compute, daily_panel
from .forecast import SavedForecaster, latest
from .history import Panel, build_panel
from .llm import ChatModel, LLMError
from .models import DCFInputs
from .nse import NSE, NSEError
from .quick import QuickCase, Valuation
from .reports import ReportError, ReportStore
from .tools import Workbench

SYMBOL = re.compile(r"[A-Z0-9][A-Z0-9&_-]{0,19}")
FORMATS: dict[str, tuple[str, Callable[[Valuation], bytes]]] = {
    "xlsx": ("application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", workbook.xlsx),
    "pdf": ("application/pdf", documents.pdf),
    "docx": ("application/vnd.openxmlformats-officedocument.wordprocessingml.document", documents.docx),
}
PORTFOLIO_FORMATS = {kind: (FORMATS[kind][0], make) for kind, make in portfolio.FORMATS.items()}
HISTORY_DAYS = 520  # the forecast needs 400 days before its month


FIRST_BETA = "Computing betas from daily prices. The first run downloads a year or more of daily files, which takes several minutes."


class Busy(RuntimeError):
    pass


@dataclass
class Job:
    id: str
    symbol: str
    options: dict
    status: str = "waiting"  # waiting, working, done, failed
    step: str = "Waiting for earlier reports to finish"
    error: str = ""
    valuation: Valuation | None = None
    portfolio: portfolio.Portfolio | None = None
    files: dict[str, bytes] = field(default_factory=dict)
    lock: threading.Lock = field(default_factory=threading.Lock)

    def file(self, kind: str) -> bytes:
        with self.lock:
            if kind not in self.files:
                formats, subject = (FORMATS, self.valuation) if self.valuation else (PORTFOLIO_FORMATS, self.portfolio)
                self.files[kind] = formats[kind][1](subject)
            return self.files[kind]


class Market:
    """Prices for the whole market, loaded once per trading day."""

    def __init__(self, cache: Path, beta_years: int = 1):
        self.cache, self.beta_years = cache, beta_years
        self._lock = threading.Lock()
        self._factors: tuple[date, dict[str, dict], list[dict]] | None = None
        self._rules: tuple[date, dict] | None = None
        self._betas: tuple[date, dict[str, Beta]] | None = None
        self._loaded: tuple[date, NSE, Panel, SavedForecaster | None] | None = None

    def get(self, log=lambda line: None) -> tuple[NSE, Panel, SavedForecaster | None]:
        with self._lock:
            today = date.today()
            if self._loaded is None or self._loaded[0] != today:
                nse = NSE(self.cache)
                panel = build_panel(nse, today - timedelta(days=HISTORY_DAYS), log)
                self._loaded = (today, nse, panel, SavedForecaster.load(panel))
            return self._loaded[1:]

    def betas(self, log=lambda line: None) -> dict[str, Beta]:
        """Every stock's beta from daily returns."""
        nse, *_ = self.get(log)
        with self._lock:
            if self._betas is None or self._betas[0] != nse.today:
                self._betas = (nse.today, compute(daily_panel(nse, self.beta_years, log), self.beta_years))
            return self._betas[1]

    def factors(self, log=lambda line: None) -> tuple[dict[str, dict], list[dict]]:
        """(every share's factor scores, the record of NSE's factor indices)."""
        nse, panel, _ = self.get(log)
        with self._lock:
            if self._factors is None or self._factors[0] != nse.today:
                self._factors = (nse.today, factors.score_market(nse, panel, latest(panel)), factors.index_record(nse, panel.dates[-1]))
            return self._factors[1:]

    def rules(self, log=lambda line: None) -> dict:
        """What the strategy lab's rules say today."""
        nse, panel, _ = self.get(log)
        with self._lock:
            if self._rules is None or self._rules[0] != nse.today:
                self._rules = (nse.today, lab.today(nse, panel, latest(panel)))
            return self._rules[1]

    def symbols(self) -> list[tuple[str, str]]:
        """(symbol, name) of every company that traded on the last day, once prices are loaded."""
        if self._loaded is None:
            return []
        nse = self._loaded[1]
        _, rows, _ = nse.trading_day(nse.today)
        return sorted({(r["TckrSymb"], r["FinInstrmNm"].title()) for r in rows
                       if r["SctySrs"] in ("EQ", "BE", "BZ") and r["ISIN"].startswith("INE")})


def add_forecast(v: Valuation, forecaster: SavedForecaster | None) -> None:
    if forecaster is None:
        v.forecast_note = "No forecast: the trained model is missing. Run `valuation-agent train`."
        return
    try:
        v.forecast = forecaster.forecast(v.symbol)
        v.forecast_report = forecaster.report
        v.forecast_note = forecaster.describe()
    except ValueError as e:
        v.forecast_note = f"No forecast: the share {e}."


def from_workbench(b: Workbench, panel: Panel, betas: dict[str, Beta]) -> Valuation:
    """The language model's valuation, in the shape the documents use."""
    s = b.submission
    v = Valuation(b.symbol, b.quote["name"].title(), b.quote["date"], b.quote["close"], weights=s["weights"],
                  summary=[s["business"], s["thesis"]] + [f"Risk: {r}" for r in s["risks"]],
                  cautions=b.cautions() + s["data_gaps"], discount=b.discount, model_text=True)
    for name, c in b.scenarios.items():
        dcf = isinstance(c.inputs, DCFInputs)
        v.method = "Free cash flow (DCF)" if dcf else "Excess return on equity"
        from .models import as_dict
        v.cases[name] = QuickCase(name, v.method, c.inputs, max(c.result.value_per_share, 0), c.rationale, as_dict(c.result))
    if b.symbol in panel.symbols:
        v.prices = [(d, float(x)) for d, x in zip(panel.dates, panel.close[:, panel.column(b.symbol)]) if x == x]
    v.performance = quick.against_market(b.nse, panel, v, betas.get(b.symbol))
    ends = sorted(b.financials.years, reverse=True)
    names = list(dict.fromkeys(k for e in ends for k in b.financials.years[e].values))
    v.figures = (["₹ crore"] + [f"Year to {e:%b %Y}" for e in ends],
                 [[k.replace("_", " ").capitalize()] + [b.financials.years[e].values.get(k) for e in ends] for k in names])
    for m in b.multiples[:1]:
        for ratio in ("P/E", "P/B"):
            x = m[ratio]
            if x["index"].get("current"):
                v.multiples.append({"ratio": ratio, "index": m["index"], "company": x["company_multiple"],
                                    "index_now": x["index"]["current"],
                                    "index_median": x["index"].get("median") or x["index"]["current"],
                                    "value_at_index": x.get("value_at_index_multiple", {}).get("current")})
    pages = sorted({(c["report"], c["page"]) for y in b.financials.years.values() for cs in y.sources.values() for c in cs})
    for r in b.store.opened():
        used = ", ".join(str(p) for q, p in pages if q == r.id)
        v.sources.append((f"Report {r.id}" + (f", figures from pages {used}" if used else ""), r.url))
    v.sources.append(("Prices, index ratios and corporate actions", "https://www.nseindia.in"))
    return v


class Service:
    """One worker: NSE limits request rates, and a local language model runs one job at a time."""

    def __init__(self, cache: Path, model: ChatModel | None = None, context: int = 32768, market: Market | None = None, beta_years: int = 1,
                 keep: int = 50, waiting: int = 20):
        self.market = market or Market(cache, beta_years)
        self.store_path, self.model, self.context, self.keep = cache, model, context, keep
        self.jobs: OrderedDict[str, Job] = OrderedDict()
        self._queue: Queue[Job] = Queue(waiting)
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._work, daemon=True)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()

    def submit(self, symbol: str, detailed: bool = False, growth: float | None = None,
               margin: float | None = None) -> Job:
        symbol = symbol.strip().upper()
        if not SYMBOL.fullmatch(symbol):
            raise ValueError("Enter an NSE symbol, such as INFY or M&M.")
        for name, x, low, high in (("Growth", growth, -.3, .5), ("Margin or return on equity", margin, 0, .8)):
            if x is not None and not low <= x <= high:
                raise ValueError(f"{name} must be between {low:.0%} and {high:.0%}.")
        if detailed and self.model is None:
            raise ValueError("This server has no language model, so only the quick report is available.")
        options = {"detailed": detailed, "growth": growth, "margin": margin, "day": date.today()}
        with self._lock:
            for job in self.jobs.values():
                if job.symbol == symbol and job.options == options and job.status != "failed":
                    return job
            return self._add(Job(uuid.uuid4().hex, symbol, options))

    def submit_portfolio(self, rows) -> Job:
        """Holdings are kept in memory with the report, and never written to disk or the log."""
        portfolio.clean(rows)  # refuse bad input now rather than in the queue
        with self._lock:
            return self._add(Job(uuid.uuid4().hex, "portfolio", {"rows": rows}))

    def _add(self, job: Job) -> Job:
        try:
            self._queue.put_nowait(job)
        except Full:
            raise Busy("Too many reports are waiting. Try again in a few minutes.") from None
        self.jobs[job.id] = job
        finished = [k for k, j in self.jobs.items() if j.status in ("done", "failed")]
        for k in finished[: max(len(self.jobs) - self.keep, 0)]:
            del self.jobs[k]
        return job

    def _work(self) -> None:
        while not self._stop.is_set():
            try:
                job = self._queue.get(timeout=.5)
            except Empty:
                continue
            job.status = "working"
            try:
                if "rows" in job.options:
                    job.portfolio = self._analyse(job)
                else:
                    job.valuation = self._value(job)
                job.step, job.status = "Ready", "done"
            except (NSEError, ReportError, LLMError, AgentError, ValueError) as e:
                job.error, job.status = str(e), "failed"
            except Exception as e:  # keep serving; the operator sees the trace
                import traceback
                traceback.print_exc()
                job.error, job.status = f"Something went wrong ({type(e).__name__}). The server log has the details.", "failed"

    def _analyse(self, job: Job) -> portfolio.Portfolio:
        job.step = "Loading market prices. The first report of the day takes a minute or two."
        nse, panel, forecaster = self.market.get()
        job.step = FIRST_BETA
        betas = self.market.betas()
        job.step = "Scoring shares on value, momentum, quality and volatility"
        scores, record = self.market.factors()
        store, estimates, quality = ReportStore(self.store_path), {}, {}
        symbols = [s for s, _, _ in portfolio.clean(job.options["rows"])]
        for n, symbol in enumerate(symbols, 1):
            job.step = f"Reading each company's results: {n} of {len(symbols)}"
            try:
                v = quick.value_company(nse, store, panel, symbol, betas=betas)
                estimates[symbol], quality[symbol] = v.value, v.quality
            except NSEError:  # not listed: the report says so
                pass
        job.step = "Writing the report"
        names = dict(self.market.symbols())
        return portfolio.analyse(job.options["rows"], snapshot.take(nse, panel, forecaster, names, estimates, betas, scores, quality, record, symbols))

    def _value(self, job: Job) -> Valuation:
        job.step = "Loading market prices. The first report of the day takes a minute or two."
        nse, panel, forecaster = self.market.get()
        job.step = FIRST_BETA
        betas = self.market.betas()
        job.step = "Scoring shares on value, momentum, quality and volatility"
        scores, record = self.market.factors()
        store = ReportStore(self.store_path)
        started = time.monotonic()
        if job.options["detailed"]:
            job.step = "The language model is reading the annual report. This can take from minutes to an hour."
            bench = Workbench(job.symbol, nse, store, betas=betas)

            def log(line: str) -> None:
                job.step = f"Reading and valuing ({(time.monotonic() - started) / 60:.0f} min): {line.strip()[:80]}"

            run(bench, self.model, context=self.context, log=log)
            v = from_workbench(bench, panel, betas)
        else:
            job.step = "Reading the company's results from NSE"
            v = quick.value_company(nse, store, panel, job.symbol, job.options["growth"], job.options["margin"], betas=betas)
        job.step = "Forecasting the share price"
        add_forecast(v, forecaster)
        v.factors, v.factor_record = scores.get(v.symbol), record
        return v
