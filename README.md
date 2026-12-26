# Imagent: valuation agent and price forecasts for NSE companies

Two tools for companies on India's National Stock Exchange. Both run on your own machine, with no paid API.

- **`value`**: an open-weight language model reads a company's annual report, sets out bear, base and bull cases, and
  writes a valuation against the latest NSE close.
- **`forecast`**: a model trained on past NSE prices gives monthly price ranges for the next six months, with a backtest
  that says how far to trust them.

Latest forecasts: [`forecasts/`](forecasts/).

## Forecast prices

```bash
pip install -e .
valuation-agent forecast              # companies with almost no debt, within 2% of their 52-week low
valuation-agent forecast INFY TCS     # companies you choose
```

The first run downloads about 750 days of NSE files and takes around ten minutes; later runs take about two.
`--max-debt`, `--within` and `--min-market-cap` change the screen. Each run writes a report (`.md`) and the
numbers (`.csv`).

**Method.** A stock's return over the next one to six months is forecast as the market's long-run drift plus its return
relative to the market. The relative part is learned from every regularly traded NSE company since 2015, including those since
delisted. A ridge regression and gradient-boosted trees compete on the earlier test years, and the winner is scored on later years
it was not chosen on. Ranges come from past forecast errors, with separate ones for stocks near their 52-week low.

**Accuracy.** Monthly share prices are close to unpredictable from past prices, and the backtest in every report shows it. The central
forecast has not beaten "the price stays the same". The ranges have been about right.

## Value a company

You need a server running an open-weight model that can call tools. With [Ollama](https://ollama.com):

```bash
ollama pull gpt-oss:20b
OLLAMA_CONTEXT_LENGTH=32768 ollama serve
valuation-agent value INFY
```

Ollama's default context is too short for annual reports, so set it as shown. Any server with an OpenAI-compatible API works, such as
llama.cpp, vLLM, SGLang, LM Studio or a hosted provider:

```bash
valuation-agent value INFY --base-url http://localhost:8000/v1 --model Qwen/Qwen3-32B --context 40960
```

`VALUATION_LLM_URL`, `VALUATION_LLM_MODEL` and `VALUATION_LLM_API_KEY` set the same things. The report goes to
`valuations/INFY_<date>.md`, with every input and result in a `.json` beside it. Also useful:

```bash
valuation-agent value INFY --report ~/Downloads/annual-report.pdf   # use a PDF you already have
valuation-agent value INFY --risk-free-rate 0.0727                  # instead of the estimate from NSE bond trades
valuation-agent data INFY                                           # NSE data only, no model
```

The model only chooses sources and assumptions. It cites each figure as printed, with its page, and the code rejects the whole entry
if that number is not on that page. This proves the number is in the report, not that it is the right line, so the code
also checks units and columns (for example profit / shares against reported EPS), and the report lists every figure with its page.
The code does all the arithmetic.

- **Operating companies:** ten-year free cash flow to the firm. Growth fades to a terminal rate that may not exceed the government
  bond yield, and growth must be paid for through reinvestment.
- **Banks, NBFCs, insurers:** excess returns on book equity.
- The value is rolled forward to the price date, less dividends paid since, on today's share count after any split or bonus.

**Choose the model with care.** In a full test on Infosys, gpt-oss-20b found the right pages and every figure it recorded was in the
report. But it assumed margins well above anything the company has reported, skipped an exceptional charge and got a
unit wrong in its prose. The report now flags the kinds of slip that code can detect, at the top. Treat a small model's valuation as a
first draft, and use the largest model your hardware runs well. That test took about 50 minutes on a 4-core CPU; use a GPU.

## Where the data comes from

| Input | Source |
| --- | --- |
| Prices, index levels, sector P/E and P/B | NSE's daily bhavcopy and index files |
| Dividends, splits, bonuses, symbol changes | NSE corporate actions |
| 52-week lows | NSE's daily 52-week file |
| Debt for the screen | Half-yearly results filed with NSE |
| Annual reports | NSE filings or the company's investor-relations pages |
| Government bond yield | Estimated from government bonds traded on NSE, to within about 0.2 points |

## Limits

- `value` does not do a sum of the parts, so conglomerates and holding companies are a poor fit.
- Scanned PDFs need OCR first. Some company sites block automated downloads; pass the PDF with `--report`.
- NSE's filing and corporate-action endpoints are undocumented and can change. Check NSE's terms before heavy or
  commercial use. NSE may refuse connections from some data centres.
- Buybacks, demergers and rights issues after the balance sheet are flagged in valuations, not adjusted for.

## Development

```bash
pip install -e '.[dev]'
pytest
```

The tests need no network and no model: they run the agent against a local server that replays scripted replies.

For education and research only. Not investment advice.
