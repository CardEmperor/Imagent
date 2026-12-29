from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import date, timedelta
from pathlib import Path

from .agent import AgentError, run
from .beta import MIN_DAYS, YEARS, compute, daily_panel
from .llm import DEFAULT_MODEL, DEFAULT_URL, ChatModel, LLMError
from .nse import NSE, NSEError
from .output import DISCLAIMER, markdown, record
from .reports import ReportError, ReportStore
from .tools import workbench


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")  # some Windows consoles have no rupee sign
    p = argparse.ArgumentParser(prog="valuation-agent", description="Value an NSE-listed company from its filings.")
    p.add_argument("--cache", type=Path, default=Path.home() / ".cache" / "valuation-agent")
    commands = p.add_subparsers(dest="command", required=True)
    v = commands.add_parser("value", help="run the agent and write a report")
    v.add_argument("symbol", help="NSE symbol, e.g. INFY")
    v.add_argument("--out", type=Path, default=Path("valuations"))
    v.add_argument("--report", type=Path, action="append", default=[], help="a report PDF you already have")
    v.add_argument("--instructions", default="", help="anything the agent should take into account")
    v.add_argument("--risk-free-rate", type=float, help="as a decimal; default: estimated from bonds traded on NSE")
    add_model_options(v)
    d = commands.add_parser("data", help="print the NSE data for a symbol, without a model")
    d.add_argument("symbol")
    f = commands.add_parser("forecast", help="monthly price forecasts for the next six months, without a model server")
    f.add_argument("symbols", nargs="*", help="NSE symbols; none: low-debt companies near their 52-week low")
    f.add_argument("--within", type=float, default=.02, help="how close to the 52-week low (default: %(default)s)")
    f.add_argument("--max-debt", type=float, default=.01, help="borrowings / equity (default: %(default)s)")
    f.add_argument("--min-market-cap", type=float, default=1000, help="INR crore (default: %(default)s)")
    f.add_argument("--out", type=Path, default=Path("forecasts"))
    r = commands.add_parser("report", help="write a quick valuation and forecast as Excel, PDF or Word, without a model server")
    r.add_argument("symbol")
    r.add_argument("--format", choices=["xlsx", "pdf", "docx"], action="append", help="repeat for several (default: all)")
    r.add_argument("--growth", type=float, help="base-case growth a year, as a decimal")
    r.add_argument("--margin", type=float, help="operating margin, or return on equity for lenders, as a decimal")
    r.add_argument("--out", type=Path, default=Path("valuations"))
    w = commands.add_parser("serve", help="run the web application, on this computer only")
    w.add_argument("--port", type=int, help="default: 8000, or the next free one")
    w.add_argument("--no-browser", action="store_true", help="do not open the page in a browser")
    w.add_argument("--detailed", action="store_true", help="also offer reports by a language model")
    add_model_options(w)
    z = commands.add_parser("beta", help="beta of every NSE stock, or the ones named, from daily bhavcopy files, as CSV")
    z.add_argument("symbols", nargs="*")
    z.add_argument("--out", type=Path, help="write to this file instead of the screen")
    for x in (v, r, w, z):
        x.add_argument("--beta-years", type=int, choices=YEARS, default=1, help="years of daily returns for beta (default: %(default)s)")
    n = commands.add_parser("train", help="retrain the forecasting model (needs PyTorch; takes about an hour on a CPU)")
    n.add_argument("--since", type=int, default=2015, help="first year of prices to learn from (default: %(default)s)")
    args = p.parse_args(argv)
    simple = {"report": report, "serve": serve, "beta": betas, "train": retrain}
    if args.command in simple:
        try:
            return simple[args.command](args)
        except (NSEError, ReportError, LLMError, OSError, ValueError) as e:
            return fail(str(e))
    if args.command == "forecast":
        try:
            return forecast(args)
        except (NSEError, ReportError, OSError) as e:
            return fail(str(e))

    bench = workbench(args.symbol, args.cache)
    try:
        if args.command == "data":
            for step in (bench.get_market_data, bench.get_price_risk, bench.list_filings):
                print(json.dumps(step(), indent=2, ensure_ascii=False))
            return 0
        model = ChatModel(args.base_url, args.model, os.environ.get("VALUATION_LLM_API_KEY", ""))
        model.check()
        bench.risk_free_rate, bench.beta_years = args.risk_free_rate, args.beta_years
        bench._quote()  # a wrong symbol fails here, before the model starts
        instructions = args.instructions
        for path in args.report:
            r = bench.store.open_file(path)
            instructions += f"\nReport {r.id} ({path.name}, {len(r.pages)} pages) is already open."
        run(bench, model, instructions=instructions.strip(), max_turns=args.max_turns, context=args.context,
            log=lambda line: print(line, file=sys.stderr, flush=True))
    except (AgentError, LLMError, NSEError, ReportError, OSError) as e:
        return fail(str(e))

    args.out.mkdir(parents=True, exist_ok=True)
    stem = args.out / f"{bench.symbol}_{bench.quote['date']}"
    stem.with_suffix(".json").write_text(json.dumps(record(bench), indent=2, ensure_ascii=False), encoding="utf-8")
    stem.with_suffix(".md").write_text(markdown(bench), encoding="utf-8")
    print(stem.with_suffix(".md"))
    return 0


def add_model_options(p: argparse.ArgumentParser) -> None:
    p.add_argument("--base-url", default=os.environ.get("VALUATION_LLM_URL", DEFAULT_URL),
                   help="OpenAI-compatible server running the model (default: $VALUATION_LLM_URL or %(default)s)")
    p.add_argument("--model", default=os.environ.get("VALUATION_LLM_MODEL", DEFAULT_MODEL),
                   help="model name on that server (default: $VALUATION_LLM_MODEL or %(default)s)")
    p.add_argument("--context", type=int, default=32768, help="the server's context window, in tokens")
    p.add_argument("--max-turns", type=int, default=80)


def log(line: str) -> None:
    print(line, file=sys.stderr, flush=True)


def report(args) -> int:
    from . import quick
    from .service import FORMATS, SYMBOL, Market, add_forecast

    symbol = args.symbol.upper()
    if not SYMBOL.fullmatch(symbol):
        return fail(f"{args.symbol!r} is not an NSE symbol")
    market = Market(args.cache, args.beta_years)
    nse, panel, forecaster = market.get(log)
    v = quick.value_company(nse, ReportStore(args.cache), panel, symbol, args.growth, args.margin, betas=market.betas(log))
    add_forecast(v, forecaster)
    scores, v.factor_record = market.factors(log)
    v.factors = scores.get(symbol)
    args.out.mkdir(parents=True, exist_ok=True)
    for kind in args.format or FORMATS:
        path = args.out / f"{symbol.replace('&', 'and')}_{v.price_date}.{kind}"
        path.write_bytes(FORMATS[kind][1](v))
        print(path)
    return 0


def serve(args) -> int:
    import threading
    import webbrowser

    from .service import Service
    from .web import create_app

    model = None
    if args.detailed:
        model = ChatModel(args.base_url, args.model, os.environ.get("VALUATION_LLM_API_KEY", ""))
        model.check()
    service = Service(args.cache, model, args.context, beta_years=args.beta_years)
    server = listen(create_app(service), args.port)
    if server is None:
        return fail(f"port {args.port} is in use, perhaps by another copy of this app; leave out --port to use a free one"
                    if args.port else "ports 8000 to 8019 are all in use; choose another with --port")
    service.start()

    def warm() -> None:
        try:
            service.market.betas(log)
            service.market.factors(log)
            log("market prices and betas are ready")
        except NSEError as e:
            log(f"could not load market prices yet: {e}")

    threading.Thread(target=warm, daemon=True).start()
    address = f"http://127.0.0.1:{server.effective_port}"
    log(f"The app is running at {address}\nKeep this window open while you use it. To stop, press Ctrl+C or close the window.")
    if not args.no_browser:
        webbrowser.open(address)
    server.run()
    return 0


def listen(app, port: int | None):
    """A server on this computer only, on `port` or the first free one from 8000; None if there is none."""
    import socket

    import waitress

    for p in [port] if port else range(8000, 8020):
        with socket.socket() as probe:  # on Windows, binding alone can succeed on a port already in use
            probe.settimeout(1)
            if probe.connect_ex(("127.0.0.1", p)) == 0:
                continue
        try:
            return waitress.create_server(app, host="127.0.0.1", port=p, threads=8, ident=None)
        except OSError:
            continue
    return None


def betas(args) -> int:
    import csv
    import io

    nse = NSE(args.cache)
    found = compute(daily_panel(nse, args.beta_years, log), args.beta_years)
    symbols = [s.upper() for s in args.symbols] or sorted(found)
    text = io.StringIO()
    w = csv.writer(text, lineterminator="\n")
    w.writerow(["symbol", "beta", "correlation", "daily_returns", "window_years"])
    for s in symbols:
        if s in found:
            b = found[s]
            w.writerow([s, round(b.beta, 4), round(b.correlation, 4), b.days, b.years])
        else:
            log(f"no beta for {s}: not on NSE, or under {MIN_DAYS} daily returns")
    if args.out:
        args.out.write_text(text.getvalue(), encoding="utf-8")
        print(args.out)
    else:
        print(text.getvalue(), end="")
    return 0


def retrain(args) -> int:
    from . import lab
    from .factors import TESTED, test_rules
    from .forecast import MODEL_DIR, months, train
    from .history import build_panel

    try:
        import torch  # noqa: F401
    except ImportError:
        return fail("training needs PyTorch: pip install -e '.[train]'")
    if not args.since <= date.today().year - 9:
        return fail("the backtest needs at least nine years of prices; use an earlier --since")
    panel = build_panel(NSE(args.cache), date(args.since, 1, 1), log)
    # Three years to learn from, then about half of the rest to set the ranges and half to test them.
    first = args.since + 3
    trained = train(panel, first, first + (panel.dates[-1].year - first + 2) // 2, log)
    trained.save()
    TESTED.write_text(json.dumps(test_rules(panel, months(panel)), indent=1), encoding="utf-8")
    lab.TESTED.write_text(json.dumps(lab.test(nse, panel, months(panel), log), separators=(",", ":")), encoding="utf-8")
    print(json.dumps(trained.comparison, indent=2))
    print(MODEL_DIR)
    return 0


def forecast(args) -> int:
    from . import monthly, screen
    from .forecast import SavedForecaster
    from .history import build_panel
    from .service import HISTORY_DAYS

    nse, store = NSE(args.cache), ReportStore(args.cache)
    if not args.symbols:
        day, end, matches, unchecked = screen.low_debt_near_low(
            nse, store, args.within, args.max_debt, args.min_market_cap, log)
        symbols = [c.symbol for c in matches]
        if not symbols:
            return fail("no company passes the screen")
    else:
        symbols = [s.upper() for s in args.symbols]
    panel = build_panel(nse, date.today() - timedelta(days=HISTORY_DAYS), log)
    model = SavedForecaster.load(panel)
    if model is None:
        return fail("the trained model is missing; run `valuation-agent train`")
    done, failed = monthly.predict(model, symbols)
    day = panel.dates[-1]
    closes = {s: float(panel.close[-1, panel.column(s)]) for s in done}
    args.out.mkdir(parents=True, exist_ok=True)
    if args.symbols:
        if not done:
            return fail("; ".join(f"{s}: {why}" for s, why in failed.items()))
        text = "\n\n".join([f"# Monthly forecasts from {day:%d %B %Y}", monthly.verdict(model),
                            monthly.forecast_section(day, closes, done), "## How accurate is this?",
                            monthly.accuracy_section(model), f"_{DISCLAIMER}_"]) + "\n"
        for s, why in failed.items():
            log(f"not forecast: {s}: {why}")
        stem = args.out / f"{'_'.join(symbols[:5])}_{day}"
    else:
        text = monthly.report(day, end, matches, unchecked, args.within, args.max_debt, args.min_market_cap,
                              model, done, failed)
        stem = args.out / f"low_debt_near_52w_low_{day}"
    Path(f"{stem}.md").write_text(text, encoding="utf-8")
    Path(f"{stem}.csv").write_text(monthly.to_csv(day, closes, done), encoding="utf-8")
    print(f"{stem}.md")
    return 0


def fail(message: str) -> int:
    print(f"error: {message}", file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())
