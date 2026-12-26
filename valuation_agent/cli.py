from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import anthropic

from .agent import AgentError, run
from .nse import NSEError
from .output import markdown, record
from .reports import ReportError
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
    v.add_argument("--effort", choices=["low", "medium", "high", "xhigh", "max"], default="high")
    v.add_argument("--max-turns", type=int, default=80)
    d = commands.add_parser("data", help="print the NSE data for a symbol, without using Claude")
    d.add_argument("symbol")
    args = p.parse_args(argv)

    bench = workbench(args.symbol, args.cache)
    try:
        if args.command == "data":
            for step in (bench.get_market_data, bench.get_price_risk, bench.list_filings):
                print(json.dumps(step(), indent=2, ensure_ascii=False))
            return 0
        bench._quote()  # a wrong symbol fails here, before any tokens are spent
        instructions = args.instructions
        for path in args.report:
            r = bench.store.open_file(path)
            instructions += f"\nReport {r.id} ({path.name}, {len(r.pages)} pages) is already open."
        run(bench, instructions=instructions.strip(), effort=args.effort, max_turns=args.max_turns,
            log=lambda line: print(line, file=sys.stderr, flush=True))
    except TypeError as e:  # what the SDK raises when it finds no credentials
        if "authentication method" not in str(e):
            raise
        return fail("no Claude credentials found; run `ant auth login` or set ANTHROPIC_API_KEY")
    except anthropic.AuthenticationError as e:
        return fail(f"Claude rejected the credentials: {e.message}")
    except anthropic.APIStatusError as e:
        return fail(f"Claude API error {e.status_code}: {e.message}")
    except anthropic.APIConnectionError as e:
        return fail(f"cannot reach the Claude API: {e}")
    except anthropic.AnthropicError as e:
        return fail(str(e))
    except (AgentError, NSEError, ReportError, OSError) as e:
        return fail(str(e))

    args.out.mkdir(parents=True, exist_ok=True)
    stem = args.out / f"{bench.symbol}_{bench.quote['date']}"
    stem.with_suffix(".json").write_text(json.dumps(record(bench), indent=2, ensure_ascii=False))
    stem.with_suffix(".md").write_text(markdown(bench))
    print(stem.with_suffix(".md"))
    return 0


def fail(message: str) -> int:
    print(f"error: {message}", file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())
