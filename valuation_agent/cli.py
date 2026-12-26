from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import date
from pathlib import Path

from .agent import AgentError, run
from .llm import DEFAULT_MODEL, DEFAULT_URL, ChatModel, LLMError
from .nse import NSE, NSEError
from .output import DISCLAIMER, markdown, record
from .reports import ReportError, ReportStore
from .tools import workbench


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="valuation-agent", description="Value an NSE-listed company from its filings.")
    p.add_argument("--cache", type=Path, default=Path.home() / ".cache" / "valuation-agent")
    commands = p.add_subparsers(dest="command", required=True)
    v = commands.add_parser("value", help="run the agent and write a report")
    v.add_argument("symbol", help="NSE symbol, e.g. INFY")
    v.add_argument("--out", type=Path, default=Path("valuations"))
    v.add_argument("--report", type=Path, action="append", default=[], help="a report PDF you already have")
    v.add_argument("--instructions", default="", help="anything the agent should take into account")
    v.add_argument("--risk-free-rate", type=float, help="as a decimal; default: estimated from bonds traded on NSE")
    v.add_argument("--base-url", default=os.environ.get("VALUATION_LLM_URL", DEFAULT_URL),
                   help="OpenAI-compatible server running the model (default: $VALUATION_LLM_URL or %(default)s)")
    v.add_argument("--model", default=os.environ.get("VALUATION_LLM_MODEL", DEFAULT_MODEL),
                   help="model name on that server (default: $VALUATION_LLM_MODEL or %(default)s)")
    v.add_argument("--context", type=int, default=32768, help="the server's context window, in tokens")
    v.add_argument("--max-turns", type=int, default=80)
    d = commands.add_parser("data", help="print the NSE data for a symbol, without a model")
    d.add_argument("symbol")
    f = commands.add_parser("forecast", help="monthly price forecasts for the next six months, without a model server")
    f.add_argument("symbols", nargs="*", help="NSE symbols; none: low-debt companies near their 52-week low")
    f.add_argument("--within", type=float, default=.02, help="how close to the 52-week low (default: %(default)s)")
    f.add_argument("--max-debt", type=float, default=.01, help="borrowings / equity (default: %(default)s)")
    f.add_argument("--min-market-cap", type=float, default=1000, help="INR crore (default: %(default)s)")
    f.add_argument("--since", type=int, default=2015, help="first year of prices to learn from (default: %(default)s)")
    f.add_argument("--out", type=Path, default=Path("forecasts"))
    args = p.parse_args(argv)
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
        bench.risk_free_rate = args.risk_free_rate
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
    stem.with_suffix(".json").write_text(json.dumps(record(bench), indent=2, ensure_ascii=False))
    stem.with_suffix(".md").write_text(markdown(bench))
    print(stem.with_suffix(".md"))
    return 0


def forecast(args) -> int:
    from . import monthly, screen
    from .forecast import train
    from .history import build_panel

    def log(line: str) -> None:
        print(line, file=sys.stderr, flush=True)

    if not args.since <= date.today().year - 9:
        return fail("the backtest needs at least nine years of prices; use an earlier --since")
    nse, store = NSE(args.cache), ReportStore(args.cache)
    if not args.symbols:
        day, end, matches, unchecked = screen.low_debt_near_low(
            nse, store, args.within, args.max_debt, args.min_market_cap, log)
        symbols = [c.symbol for c in matches]
        if not symbols:
            return fail("no company passes the screen")
    else:
        symbols = [s.upper() for s in args.symbols]
    panel = build_panel(nse, date(args.since, 1, 1), log)
    # Three years to learn from, then about half of the rest to choose the model and half to test it.
    first = args.since + 3
    split = first + (panel.dates[-1].year - first + 2) // 2
    model = train(panel, first, split, log)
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
    Path(f"{stem}.md").write_text(text)
    Path(f"{stem}.csv").write_text(monthly.to_csv(day, closes, done))
    print(f"{stem}.md")
    return 0


def fail(message: str) -> int:
    print(f"error: {message}", file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())
