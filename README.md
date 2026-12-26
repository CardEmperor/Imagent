# Imagent: valuation agent for NSE companies

Give it an NSE symbol. Claude finds the company's annual report, reads the statements, sets out
bear, base and bull cases, and writes a report comparing the value with the latest NSE close.

```bash
pip install -e .
ant auth login   # or set ANTHROPIC_API_KEY, ant CLI: https://platform.claude.com/docs/en/cli-sdks-libraries/cli/quickstart
valuation-agent value INFY
```

The report goes to `valuations/INFY_<date>.md`, with every input and result in a `.json` beside it.

```bash
valuation-agent value INFY --report ~/Downloads/annual-report.pdf   # use a PDF you already have
valuation-agent value INFY --instructions "Assume the buyback is not repeated"
valuation-agent data INFY                                           # NSE data only, no Claude, no cost
```

`--effort` (default `high`) and `--max-turns` (default 80) bound what a run costs. Token use is printed at the end.

## Where things come from

| Input | Source |
| --- | --- |
| Price, two-year weekly beta, sector P/E and P/B | NSE's daily bhavcopy and index files |
| Dividends, splits, bonuses | NSE corporate actions |
| Annual reports, quarterly results | NSE filings, the company's investor-relations pages, or web search |
| Government bond yield | Web search, cited in the report |
| Growth, margins, reinvestment, equity risk premium, case weights | Claude's judgement, with its reasons |

Claude never types in a base-year number. It cites a figure as printed, with its page, and the code rejects
the whole entry if that number is not on that page. This proves the number is in the report, not that it is the
right line, so the code also checks units and columns (for example profit / shares against reported EPS) and the
report lists every figure with its page for you to check.

## Method

- **Operating companies:** ten-year free cash flow to the firm. Growth fades to a terminal rate that may not exceed
  the government bond yield, and growth must be paid for through reinvestment.
- **Banks, NBFCs, insurers:** excess returns on book equity.
- The value is rolled forward from the balance-sheet date to the price date, less dividends paid since, on today's
  share count after any split or bonus.
- Each report also shows what the price implies, a sensitivity table, and the sector's multiples as a cross-check.

## Limits

- It does not do a sum of the parts, so conglomerates and holding companies are a poor fit.
- Scanned PDFs need OCR first. Some company sites block automated downloads; pass the PDF with `--report`.
- NSE's filing and corporate-action endpoints are undocumented and can change. Check NSE's terms before heavy or
  commercial use. NSE may refuse connections from some data centres.
- Buybacks, demergers and rights issues after the balance sheet are flagged, not adjusted for.
- The default model, Claude Opus 5.6, needs 30-day data retention. If it declines a request, the API retries on
  another Claude model.

## Development

```bash
pip install -e '.[dev]'
pytest
```

The tests need no network or API key: they run the SDK's real tool loop against scripted Claude replies.

For education and research only. Not investment advice.
