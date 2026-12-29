# Imagent: valuation reports and price forecasts for NSE companies

Enter a stock symbol, get a valuation and a six-month price forecast as an Excel, PDF or Word file. Everything runs on
your own computer, with no paid API. The app answers only to the computer it runs on.

1. Install [Python](https://www.python.org/downloads/) 3.11 or later. On Windows, tick **Add python.exe to PATH** in the installer.
2. On this repository's GitHub page, choose **Code > Download ZIP**, and unzip it.
3. Double-click **`start.bat`** on Windows or **`start.command`** on a Mac. On Linux, run `./start.command`.

The first start takes a few minutes to install. Then your browser opens the app, normally at http://127.0.0.1:8000. That address works only on the
same computer, and only while the window that opened stays open. If a Mac refuses to open the file, right-click it and choose **Open**.

Or from a terminal in the project folder: `pip install -e .`, then `valuation-agent serve`.

The very first report takes around five minutes, because it downloads a year of NSE's daily files; each further year for beta adds
about four. After that, the first report of a day takes under a minute and later ones seconds.

| Command | What it does |
| --- | --- |
| `valuation-agent serve` | The web app |
| `valuation-agent report INFY` | The same report from the command line, in all three formats |
| `valuation-agent forecast` | Forecasts for companies with almost no debt near their 52-week low, or for symbols you name |
| `valuation-agent value INFY` | A valuation by an open-weight language model that reads the annual report |

Latest screen and forecasts: [`forecasts/`](forecasts/).

## Your portfolio

The **My portfolio** tab takes screenshots of your holdings, a broker's CSV file or a typed list. You check the holdings it read, then get
an Excel, PDF or Word report: gains against cost, performance and risk against the Nifty 50, how the money and the risk are spread, thinly
traded holdings, and each share's trend, rule-based value and forecast range.

Everything stays on your computer. The app keeps your holdings in memory only, and never writes them to disk.

Text recognition can misread a number or a name. Anything uncertain is highlighted, but check every row. The performance shown follows the
shares you hold now, not your past trades.

## The quick report

The figures come from the results companies file with NSE in structured form, so no language model is involved. Fixed rules, stated in
each report, turn them into bear, base and bull cases:

- **Operating companies:** ten-year free cash flow. Base growth is halfway between recent growth and 10%, and the operating margin
  stays at its level of the last twelve months. Projects under construction are added at cost.
- **Banks and lenders:** excess returns on net worth.
- **Holding companies:** net assets less a discount.

Each report also compares the share with the Nifty 50 and its sector index over one month to a year, with beta, volatility, largest fall,
10 and 40-week averages and relative strength.

**Beta** is computed from NSE's daily bhavcopy files: daily percentage returns on closes adjusted for splits and bonuses, then
Cov(share, Nifty 50) / Var(Nifty 50). The window is one year, about 247 returns; `--beta-years 3` uses more, up to five. The valuation's
discount rate uses this beta, pulled towards 1 when the share follows the market only loosely. The weekly beta that earlier versions used is still
shown, with a footnote defining it.

```bash
valuation-agent beta                      # every NSE stock, as CSV
valuation-agent beta INFY TCS --beta-years 3 --out beta.csv
```

You can replace the growth and margin in the web app or with `--growth` and `--margin`. In the Excel file every assumption is a blue
cell, and the valuation is live formulas that follow it.

The rules only see recent results. In a sample of 73 companies they came within half to twice the market price for about a third; most
Indian shares are priced for growth that recent results do not show. Outside that range the report withholds the value and gives
the growth the price implies instead, unless you enter your own assumptions. So a value being shown means the rules roughly fit, not
that they are right. Insurers, loss-making companies and new listings get a price forecast but no valuation.

## Factor strategy

Every company and portfolio report scores each share on four factors and names the strategy it fits, if any:

- **Value:** how low NSE's published P/E is.
- **Momentum:** the 6 and 12-month returns, each divided by volatility, as in NSE's own momentum indices.
- **Low volatility:** how steady the price has been.
- **Quality:** tests on the latest results: return on equity, borrowings, and profit growth.

The first three are ranks from 0 to 100 among NSE shares that trade over ₹1 crore a day; a strategy takes the top fifth. The report gives the rule for
when to sell, warns when a cheap share is still falling, and shows how NSE's factor indices have done over the past five years.

The momentum and low-volatility scores were tested monthly on NSE prices from 2016 to 2026, after 0.4% costs each way
(`valuation-agent train` repeats it). Factor strategies work across a basket of shares, can lag for years, and say little about one share.

## Strategy lab

The **Strategy lab** tab tests three strategies on NSE prices since 2016, after costs, and says whether each beat holding the Nifty 50 for the risk taken:

- **Trend filter:** hold the index only while it is above its 200-day average.
- **Steady risk:** hold less when prices swing more.
- **Hedged momentum:** buy the 30 strongest of the 200 most traded shares and sell Nifty 50 futures against them, at NSE's published futures prices.

None of the three passed in both halves of the test. Choose how much to borrow and at what interest to see what leverage would have done, including
margin calls. The page also shows what each rule says today, and downloads as Excel, PDF or Word. It places no orders.

Company and portfolio reports have a **Trend, size and borrowing** section that applies the same rules to each share.
`valuation-agent train` repeats the test.

## Forecast prices

A small transformer reads each stock's last 64 weekly and month-end prices and returns a range for each of the next six months. It
was trained on every regularly traded NSE company since 2015, including those since delisted. It ships with the package, so nothing
needs training.

It was compared with a linear model and gradient-boosted trees, refitting each January on what was known by then. It had the lowest
error on 2018 to mid-2022, and again on 2023 to 2026:

| Average over one to six months, 2023 to 2026 | Linear | Trees | Neural network |
| --- | ---: | ---: | ---: |
| Forecast error (pinball loss, lower is better) | 0.0585 | 0.0585 | 0.0569 |
| Width of the 80% range, as a share of the price | 61% | 62% | 59% |
| Prices that ended inside the range | 82% | 82% | 82% |
| Rank correlation (0 is chance, 1 is perfect) | 0.095 | 0.083 | 0.100 |

The gain is about 3% at three to six months and too small to be sure of at one month. **The central forecast is still no better than
assuming the price stays the same.** The ranges are the useful part. Reinforcement learning was not used: it learns which trades to make,
not how prices are distributed.

`valuation-agent train` repeats the comparison on newer prices and replaces the model. It needs `pip install -e '.[train]'` and about an
hour on a 4-core CPU.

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

The model only chooses sources and assumptions. It cites each figure as printed, with its page, and the code refuses it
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

To offer this in the web app as a "detailed" report, start it with `valuation-agent serve --detailed`; it takes the same
`--base-url`, `--model` and `--context`.

## Where the data comes from

| Input | Source |
| --- | --- |
| Prices, index levels, sector P/E and P/B | NSE's daily bhavcopy and index files |
| Dividends, splits, bonuses, symbol changes | NSE corporate actions |
| 52-week lows | NSE's daily 52-week file |
| Figures in quick reports, debt for the screen | Half-yearly results filed with NSE |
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
node --test tests/holdings.test.js
```

The tests need no network and no model: they run the agent against a local server that replays scripted replies.

For education and research only. Not investment advice.
