import io
import json
import time
import tomllib
import zipfile
from datetime import date
from pathlib import Path

import numpy as np
import openpyxl
import pytest

from valuation_agent import documents, quick, workbook
from valuation_agent.history import Panel, sample_days
from valuation_agent.nse import CorporateAction, NSEError
from valuation_agent.publish import PublishError, build
from valuation_agent.service import Service
from valuation_agent.web import create_app

DAYS = sample_days(date(2025, 7, 1), date(2026, 12, 24))


def company(revenue, scale=1.0, **more):
    """A filing's text with year-to-date figures, in lakhs."""
    x = {"other": 200, "finance": 100, "exceptional": 0, "pbt": .2 * revenue, "projects": 0, **more}
    n = lambda v: f"{v * scale:,.2f}" if v >= 0 else f"({-v * scale:,.2f})"  # noqa: E731
    pat = .75 * x["pbt"]
    return f"""Level of rounding used in financial results | Lakhs
Revenue from operations | 1.00 | {n(revenue)}
Other income | 1.00 | {n(x['other'])}
(e) | Finance costs | 1.00 | {n(x['finance'])}
4 | Exceptional items | 0.00 | {n(x['exceptional'])}
5 | Total profit before tax | 1.00 | {n(x['pbt'])}
9 | Total tax expenses | 1.00 | {n(x['pbt'] * .25)}
Profit or loss, attributable to owners of parent | 1.00 | {n(pat)}
Paid-up equity share capital | 1,000.00 | 1,000.00
Face value of equity share capital | 10 | 10
Diluted earnings (loss) per share from continuing operations | 0.10 | {pat / 100:.2f}
Capital work-in-progress | {n(x['projects'])}
Non-current investments | 0.00
Current investments | 500.00
Cash and cash equivalents | 300.00
Bank balance other than cash and cash equivalents | 200.00
Total assets | 9,000.00
Total equity attributable to owners of parent | 5,000.00
Non controlling interest | 0.00
Borrowings, non-current | 1,000.00
1 | Lease liabilities | 100.00
Borrowings, current | 500.00
"""


def bank(profit):
    return f"""Level of rounding used in financial results | Lakhs
3 | Total income | 1.00 | 50,000.00
17 | Net Profit (loss) after taxes minority interest and share of profit (loss) of associates 1.00 2.00 | 1.00 | {profit:,.2f}
Paid-up equity share capital 1,000.00 1,000.00 | 1,000.00 | 1,000.00
Face value of equity share capital 10 10 | 10 | 10
Diluted earnings per share after extraordinary items 1 1 | 0.10 | {profit / 100:.2f}
Capital | 1,000.00
Reserves and surplus | 59,000.00
"""


def holding():
    return """Level of rounding used in financial results | Lakhs
Total income | 1.00 | 300.00
5 | Total profit before tax | 1.00 | 250.00
Profit or loss, attributable to owners of parent | 1.00 | 200.00
Paid-up equity share capital | 1,000.00 | 1,000.00
Face value of equity share capital | 10 | 10
Diluted earnings per share from continuing operations | 0.10 | 2.00
Loans | 0.00
Investments | 60,000.00
Total assets | 61,000.00
Total equity | 58,000.00
"""


SEP, MAR = "30-SEP-2026", "31-MAR-2026"
GOOD = {SEP: company(6000), MAR: company(10000), "30-SEP-2025": company(5000), "31-MAR-2025": company(9000)}


class Pages:
    def __init__(self, text):
        self.pages = [text]


class FakeNSE:
    session = None
    today = date(2026, 12, 24)

    def __init__(self, filings, actions=(), price=None):
        self.filings, self.actions, self.price = filings, list(actions), price or 250.0

    def quote(self, symbol):
        return {"symbol": symbol, "name": "TEST & SONS LTD", "date": "2026-12-24", "close": self.price}

    def result_filings(self, symbol):
        return [{"quarter_end": q.split()[0], "basis": (q.split() + ["Consolidated"])[1], "url": q} for q in self.filings]

    def corporate_actions(self, symbol):
        return self.actions

    def government_yield(self):
        return {"yield": .07}

    def indices(self, day):
        return [{"Index Name": "Nifty 500", "P/E": "22", "P/B": "3.5"}]

    def trading_day(self, day):
        return day, [{"TckrSymb": "TEST", "FinInstrmNm": "TEST & SONS LTD", "SctySrs": "EQ", "ISIN": "INE1"}], []

    def open(self, url, session):  # stands in for the report store too
        return Pages(self.filings[url])


@pytest.fixture(autouse=True)
def no_industry(monkeypatch):
    monkeypatch.setattr(quick, "industry", lambda nse, symbol: "")


def panel():
    rng = np.random.default_rng(1)
    market = np.cumsum(rng.normal(0, .02, len(DAYS)))
    close = 100 * np.exp(market + np.cumsum(rng.normal(0, .02, len(DAYS))))
    close *= 100 / close[-1]
    return Panel(DAYS, ["TEST"], close[:, None], np.full((len(DAYS), 1), 5.0), 25000 * np.exp(market))


def value(filings, actions=(), price=None, **options):
    nse = FakeNSE(filings, actions, price)
    return quick.value_company(nse, nse, panel(), "TEST", **options)


def test_last_twelve_months_and_dcf_inputs():
    v = value(GOOD, [CorporateAction(date(2026, 10, 5), "Bonus 1:1"), CorporateAction(date(2026, 11, 2), "Dividend - Rs 3 Per Share")], price=125)
    i = v.cases["base"].inputs
    assert i.revenue == pytest.approx(110)  # crore: 10,000 + 6,000 - 5,000 lakh
    assert i.ebit_margin == pytest.approx((2200 + 100 - 200) / 11000)
    assert i.shares == pytest.approx(2)  # 1 crore, doubled by the bonus
    assert i.distributions_per_share == 3
    assert (i.debt, i.cash_and_investments) == pytest.approx((16, 10))
    assert i.growth == pytest.approx(((1 / 9 + .2) / 2 + .1) / 2)
    assert v.cases["bear"].value < v.cases["base"].value < v.cases["bull"].value


def test_exceptional_charge_is_left_out_of_the_margin():
    hit = {**GOOD, SEP: company(6000, pbt=900, exceptional=-300)}
    assert value(hit).cases["base"].inputs.ebit_margin == pytest.approx(value(GOOD).cases["base"].inputs.ebit_margin)


def test_projects_under_construction_count_at_cost():
    v = value({**GOOD, SEP: company(6000, projects=8000)}, price=300)
    assert v.cases["base"].inputs.cash_and_investments == pytest.approx(90)
    assert any("under construction" in c for c in v.cautions)


def test_a_value_far_from_the_price_is_withheld_unless_the_user_chose_the_assumptions():
    for price in (5000, 10):
        v = value(GOOD, price=price)
        assert v.value is None and not v.cases and "do not fit" in v.not_valued
    assert value(GOOD, price=5000, growth=.1).value


def test_growth_never_destroys_value_by_assumption():
    heavy = {q: t.replace("| 5,000.00\nNon", "| 90,000.00\nNon") for q, t in GOOD.items()}  # equity far above what earns
    i = value(heavy, growth=.1).cases["base"].inputs
    assert i.sales_to_capital * i.target_ebit_margin * (1 - i.tax_rate) >= i.wacc - 1e-9


def test_standalone_results_are_used_when_consolidated_ones_are_too_recent():
    v = value({SEP: company(9999), **{f"{q} Standalone": t for q, t in GOOD.items()}})
    assert v.cases["base"].inputs.revenue == pytest.approx(110)


def test_user_assumptions_replace_the_rules():
    v = value(GOOD, growth=.12, margin=.3)
    assert (v.cases["base"].inputs.growth, v.cases["base"].inputs.target_ebit_margin) == (.12, .3)
    assert any("target margin" in c for c in v.cautions) and not any("rule, not a view" in c for c in v.cautions)


def test_bank_and_holding_company_methods():
    lender = value({SEP: bank(4500), MAR: bank(8000), "30-SEP-2025": bank(4000)}, price=600)
    assert lender.method == "Excess return on equity"
    assert lender.cases["base"].inputs.book_value == 600 and lender.cases["base"].inputs.roe == pytest.approx(85 / 600)
    assets = value({SEP: holding(), MAR: holding(), "30-SEP-2025": holding()}, price=500)
    assert assets.method == "Net assets" and assets.cases["base"].value == pytest.approx(580 * .8)


@pytest.mark.parametrize("filings,reason", [
    ({SEP: GOOD[SEP]}, "newly listed"),
    ({MAR: GOOD[MAR]}, "no results filed for 30 September 2026"),
    ({q: company(6000, pbt=-500) for q in GOOD}, "target margin"),
    ({q: "Gross premium income | 1" + chr(10) + GOOD[SEP] for q in GOOD}, "insurers")])
def test_unsuitable_companies_are_not_valued_but_still_reported(filings, reason):
    v = value(filings)
    assert v.value is None and reason in v.not_valued
    for make in (documents.pdf, documents.docx, workbook.xlsx):
        assert make(v)


FORECAST = [{"months": h, "price": 101.0, "low": 80.0, "high": 125.0, "chance_of_rise": .52} for h in range(1, 7)]


def reports():
    out = [value(GOOD), value({SEP: bank(4500), MAR: bank(8000), "30-SEP-2025": bank(4000)}, price=600),
           value({SEP: holding(), MAR: holding(), "30-SEP-2025": holding()}, price=500)]
    for v in out:
        v.forecast, v.forecast_note = FORECAST, "Note."
        v.summary.append('=HYPERLINK("http://example.com") <b>& "text"')
    return out


def test_files_open_and_untrusted_text_stays_text():
    for v in reports():
        assert documents.pdf(v).startswith(b"%PDF")
        with zipfile.ZipFile(io.BytesIO(documents.docx(v))) as z:
            text = z.read("word/document.xml").decode()
            assert "Test &amp; Sons Ltd" in text and "&lt;b&gt;" in text
        sheet = openpyxl.load_workbook(io.BytesIO(workbook.xlsx(v)))["Summary"]
        cell = next(c for row in sheet.iter_rows() for c in row if isinstance(c.value, str) and "HYPERLINK" in c.value)
        assert cell.data_type == "s"


def test_workbook_shows_the_value_and_links_it_to_formulas():
    for v in reports():
        data = workbook.xlsx(v)
        shown = openpyxl.load_workbook(io.BytesIO(data), data_only=True)["Summary"]
        live = openpyxl.load_workbook(io.BytesIO(data))["Summary"]
        assert shown["B11"].value == pytest.approx(v.value)
        assert live["C8"].value.startswith("=Model!") and live["B11"].value.startswith("=SUMPRODUCT")


class FakeMarket:
    def __init__(self, filings):
        self.nse = FakeNSE(filings)

    def get(self, log=None):
        return self.nse, panel(), None

    def symbols(self):
        return [("INFY", "Infosys Limited"), ("TEST", "Test & Sons Ltd")]


@pytest.fixture
def client(tmp_path, monkeypatch):
    market = FakeMarket(GOOD)
    monkeypatch.setattr("valuation_agent.service.ReportStore", lambda path: market.nse)
    service = Service(tmp_path, market=market)
    service.start()
    yield create_app(service).test_client()
    service.stop()


def finish(client, body):
    job = client.post("/api/reports", json=body).get_json()
    for _ in range(100):
        job = client.get(f"/api/reports/{job['id']}").get_json()
        if job["status"] in ("done", "failed"):
            return job
        time.sleep(.05)
    raise AssertionError("timed out")


def test_web_report_from_request_to_download(client):
    assert b"NSE symbol" in client.get("/").data
    job = finish(client, {"symbol": "test"})
    assert job["status"] == "done" and len(job["report"]["cases"]) == 3 and job["report"]["chart"]
    assert len(job["report"]["performance"]["returns"]) == 4 and job["report"]["performance_chart"]
    for kind, start in (("pdf", b"%PDF"), ("xlsx", b"PK"), ("docx", b"PK")):
        r = client.get(f"/reports/{job['id']}.{kind}")
        assert r.data.startswith(start) and f"TEST_2026-12-24.{kind}" in r.headers["Content-Disposition"]
    assert client.get(f"/reports/{job['id']}.exe").status_code == 404
    assert client.post("/api/reports", json={"symbol": "TEST"}).get_json()["id"] == job["id"]  # reused
    assert finish(client, {"symbol": "TEST", "growth": 12})["id"] != job["id"]


@pytest.mark.parametrize("body", [{"symbol": "../etc"}, {"symbol": ""}, {"symbol": 5}, {}, {"symbol": "TEST", "growth": 900},
                                  {"symbol": "TEST", "growth": "x"}, {"symbol": "TEST", "detailed": True}])
def test_web_refuses_bad_requests(client, body):
    r = client.post("/api/reports", json=body)
    assert r.status_code == 400 and r.get_json()["error"]


def test_web_portfolio(client, monkeypatch):
    monkeypatch.setattr("valuation_agent.snapshot.industries", lambda nse: {"TEST": "Power"})
    listed = client.get("/api/companies").get_json()
    assert listed == [{"symbol": "TEST", "name": "Test & Sons Ltd", "price": 100.0}]
    r = client.post("/api/portfolios", json={"holdings": [{"symbol": "test", "quantity": 10, "cost": 80}]})
    job = r.get_json()
    for _ in range(100):
        job = client.get(f"/api/reports/{job['id']}").get_json()
        if job["status"] in ("done", "failed"):
            break
        time.sleep(.05)
    assert job["status"] == "done" and "+25.0%" in job["portfolio"]["headline"]
    f = client.get(f"/reports/{job['id']}.pdf")
    assert f.data.startswith(b"%PDF") and "portfolio_2026-12-24.pdf" in f.headers["Content-Disposition"]
    for bad in ({}, {"holdings": []}, {"holdings": [{"symbol": "A", "quantity": -1}]}, []):
        r = client.post("/api/portfolios", json=bad)
        assert r.status_code == 400 and r.get_json()["error"]


def test_web_needs_json_and_searches_symbols(client):
    assert client.post("/api/reports", data={"symbol": "TEST"}).status_code == 400
    assert client.get("/api/symbols?q=infos").get_json() == [{"symbol": "INFY", "name": "Infosys Limited"}]
    assert client.get("/api/reports/none").status_code == 404
    assert "default-src 'self'" in client.get("/").headers["Content-Security-Policy"]


def test_public_site(tmp_path, monkeypatch):
    market = FakeMarket(GOOD)
    market.symbols = lambda: [("TEST", "Test & Sons Ltd"), ("A&B", "A And B")]
    monkeypatch.setattr("valuation_agent.publish.ReportStore", lambda path: market.nse)
    out = tmp_path / "site"
    assert build(tmp_path, out, symbols=["TEST", "A&B"], market=market) == 2
    listed = json.loads((out / "symbols.json").read_text())
    assert [c["file"] for c in listed] == ["A_and_B", "TEST"]
    for c in listed:
        for kind in ("json", "pdf", "xlsx", "docx"):
            assert (out / "reports" / f"{c['file']}.{kind}").stat().st_size > 100
    page = (out / "index.html").read_text()
    assert "data-static" in page and 'src="app.js"' in page and "127.0.0.1" not in page and "/static/" not in page
    assert build(tmp_path, out, count=5, market=market) == 1  # rebuilt; only TEST has traded
    (tmp_path / "home").mkdir()
    (tmp_path / "home" / "photo.jpg").touch()
    with pytest.raises(PublishError, match="empty folder"):
        build(tmp_path, tmp_path / "home", symbols=["TEST"], market=market)


def test_public_site_is_not_finished_when_most_reports_fail(tmp_path, monkeypatch):
    market = FakeMarket(GOOD)
    monkeypatch.setattr(market.nse, "quote", lambda symbol: (_ for _ in ()).throw(NSEError("blocked")))
    with pytest.raises(PublishError, match="only 0 of 1"):
        build(tmp_path, tmp_path / "site", symbols=["TEST"], market=market)


def test_every_file_the_app_serves_is_in_the_package():
    root = Path(__file__).parent.parent
    data = tomllib.loads((root / "pyproject.toml").read_text())["tool"]["setuptools"]["package-data"]
    packed = {f for package, globs in data.items() for g in globs for f in (root / package.replace(".", "/")).glob(g)}
    needed = [f for d in ("web/static", "web/templates", "trained") for f in (root / "valuation_agent" / d).rglob("*") if f.is_file()]
    assert needed and not [f.name for f in needed if f not in packed]
