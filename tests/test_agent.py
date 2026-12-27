import json
from datetime import date

import numpy as np
import pytest

from valuation_agent import documents, workbook
from valuation_agent.agent import AgentError, fit, run
from valuation_agent.history import Panel
from valuation_agent.llm import ChatModel, LLMError
from valuation_agent.nse import CorporateAction
from valuation_agent.output import markdown, record
from valuation_agent.reports import Report, ReportStore
from valuation_agent.service import from_workbench
from valuation_agent.tools import Workbench

from scripted import scripted_model

PAGE = """Consolidated Statement of Profit and Loss
Revenue 10,000 9,000  Other income 200  Finance cost 100  Profit before tax 2,100
Tax 525  Profit for owners 1,575  EPS 15.75  Shares 100
Equity 8,000  Borrowings 1,000  Cash 500"""


class FakeNSE:
    session = None

    def quote(self, symbol):
        return {"symbol": symbol, "name": "TEST LTD", "date": "2026-12-24", "close": 100.0}

    def corporate_actions(self, symbol):
        return [CorporateAction(date(2026, 6, 1), "Dividend - Rs 4 Per Share"),
                CorporateAction(date(2026, 9, 1), "Bonus 1:1"),
                CorporateAction(date(2026, 10, 1), "Demerger")]

    def index_ratios(self, name):
        return {"index": name, "date": "2026-12-24", "P/E": {"current": 20.0, "median": 25.0},
                "P/B": {"current": 3.0}}


@pytest.fixture
def bench(tmp_path):
    store = ReportStore(tmp_path)
    store._add(Report("R1", "https://example.com/ar.pdf", [PAGE]))
    return Workbench("TEST", FakeNSE(), store)


def figure(field, printed, **more):
    return {"field": field, "printed": printed, "page": 1, **more}


FIGURES = [figure(*x) for x in [
    ("revenue", "10,000"), ("other_income", "200"), ("finance_costs", "100"), ("profit_before_tax", "2,100"),
    ("tax", "525"), ("net_profit", "1,575"), ("eps", "15.75"), ("shares", "100"), ("equity", "8,000"),
    ("borrowings", "1,000"), ("cash", "500")]]
RECORD = ("record_financials", {"report": "R1", "year_end": "2026-03-31", "basis": "consolidated", "unit": "crore",
                                "figures": FIGURES})
RATE = ("set_discount_rate", {"risk_free_rate": .07, "equity_risk_premium": .055, "beta": 1,
                              "pre_tax_cost_of_debt": .085, "tax_rate": .25, "rationale": "test"})


def dcf_call(scenario, growth):
    return ("run_dcf", {"scenario": scenario, "growth": growth, "high_growth_years": 5, "target_ebit_margin": .2,
                        "sales_to_capital": 1.5, "terminal_growth": .05, "terminal_roic": .16,
                        "rationale": f"{scenario} evidence"})


CASES = [dcf_call("bear", .06), dcf_call("base", .1), dcf_call("bull", .14)]
SUBMIT = ("submit_valuation", {"bear_weight": .25, "base_weight": .5, "bull_weight": .25, "business": "Makes things.",
                               "thesis": "Growth.", "risks": ["Demand"], "data_gaps": []})


def replay(bench, turns, **options):
    requests = []
    with scripted_model(turns, requests) as model:
        run(bench, model, **options)
    return requests


def results(request):
    return [m["content"] for m in request["messages"] if m["role"] == "tool"]


def test_full_run_writes_a_report(bench):
    requests = replay(bench, [[RECORD], [RATE], CASES, [("run_multiples", {"index": "Nifty IT"})], [SUBMIT]])
    assert not [r for r in results(requests[-1]) if r.startswith("Error")]
    inputs = bench.scenarios["base"].inputs
    assert inputs.shares == 200  # 100 crore, doubled by the bonus after year end
    assert inputs.distributions_per_share == 2  # Rs 4 before the bonus
    assert inputs.ebit_margin == pytest.approx(.2)  # (2,100 + 100 - 200) / 10,000
    # EPS on the new share count, 7.875, at the index's median P/E of 25
    assert bench.multiples[0]["P/E"]["value_at_index_multiple"]["median"] == 196.9
    text = markdown(bench)
    assert "R1 p.1" in text and "2026-10-01: Demerger" in text and "lease liabilities" in text
    json.dumps(record(bench))
    assert bench.discount["net_debt_cr"] == 500  # borrowings of 1,000 less cash of 500


def test_language_model_valuation_in_every_format(bench, monkeypatch):
    replay(bench, [[RECORD], [RATE], CASES, [("run_multiples", {"index": "Nifty IT"})], [SUBMIT]])
    prices = Panel([date(2026, 12, 23), date(2026, 12, 24)], ["TEST"], np.array([[98.0], [100.0]]), np.ones((2, 1)), np.ones(2))
    monkeypatch.setattr("valuation_agent.quick.industry", lambda nse, symbol: "")
    v = from_workbench(bench, prices, {})
    assert v.model_text and v.value == pytest.approx(bench.submission["value_per_share"])
    assert ("Report R1, figures from pages 1", "https://example.com/ar.pdf") in v.sources
    for make in (documents.pdf, documents.docx, workbook.xlsx):
        assert len(make(v)) > 5000


def test_unverifiable_figure_goes_back_as_an_error(bench):
    bad = ("record_financials", {**RECORD[1], "figures": [figure("revenue", "12,345")]})
    requests = []
    with pytest.raises(AgentError, match="nothing more to say"), scripted_model([[bad]], requests) as model:
        run(bench, model)
    assert "12,345 is not on page 1; it is nowhere" in results(requests[1])[0]
    assert not bench.financials.years


@pytest.mark.parametrize("call,message", [
    (("record_financials", '{"report": "R1", "year_'), "bad arguments"),
    (("run_dcf", {"scenario": "best"}), "scenario"),
    (("get_market_data", {"symbol": "X"}), "symbol"),
    (("buy_shares", {}), "there is no tool")])
def test_malformed_calls_are_explained_not_run(bench, call, message):
    requests = replay(bench, [[call], [RECORD], [RATE], CASES, [SUBMIT]])
    first = results(requests[1])[0]
    assert first.startswith("Error") and message in first


def test_calls_in_a_cut_off_turn_do_not_run(bench):
    with pytest.raises(AgentError):
        replay(bench, [{"stop": "length", "calls": [RECORD]}])
    assert not bench.financials.years


def test_a_model_that_stops_early_is_reminded(bench):
    requests = replay(bench, ["I will now value it.", [RECORD], [RATE], CASES, [SUBMIT]])
    assert "not submitted yet" in requests[1]["messages"][-1]["content"]
    assert bench.submission


def test_share_capital_is_not_taken_for_a_share_count(bench):
    figures = [f for f in FIGURES if f["field"] != "shares"] + [figure("shares", "500")]
    bench.store.get("R1").pages[0] += " Share capital 500"
    bench.record_financials(**{**RECORD[1], "figures": figures})
    with pytest.raises(ValueError, match="about 100.00 crore shares"):
        bench.set_discount_rate(**RATE[1])


def test_a_loading_server_or_unreadable_reply_does_not_end_the_run(bench, monkeypatch):
    monkeypatch.setattr("time.sleep", lambda s: None)
    requests = replay(bench, [{"http": 503}] * 9 + [{"http": 500}] * 3 + [[RECORD], [RATE], CASES, [SUBMIT]])
    assert bench.submission and "not submitted yet" in requests[12]["messages"][-1]["content"]


def test_fit_drops_the_oldest_results_first():
    messages = [{"role": "system", "content": "s" * 500}, {"role": "tool", "content": "a" * 1000},
                {"role": "tool", "content": "b" * 1000}, {"role": "tool", "content": "c" * 1000}]
    fit(messages, 4000)
    assert [m["content"][0] for m in messages] == ["s", "a", "b", "c"]
    fit(messages, 3500)
    assert [m["content"][0] for m in messages] == ["s", "[", "[", "c"]


def test_missing_server_and_model_are_explained():
    with pytest.raises(LLMError, match="ollama pull"):
        ChatModel("http://127.0.0.1:9/v1").check()
    with scripted_model([], []) as model:
        model.check()
        model.model = "other"
        with pytest.raises(LLMError, match="test-model"):
            model.check()


def test_new_figures_discard_old_scenarios(bench):
    bench.record_financials(**RECORD[1])
    bench.set_discount_rate(**RATE[1])
    bench.run_dcf(**CASES[0][1])
    bench.record_financials(**RECORD[1])
    assert not bench.scenarios


def test_guards(bench):
    bench.record_financials(**RECORD[1])
    with pytest.raises(ValueError, match="set_discount_rate"):
        bench.run_dcf(**CASES[0][1])
    bench.set_discount_rate(**RATE[1])
    with pytest.raises(ValueError, match="outgrowing"):
        bench.run_dcf(**{**CASES[0][1], "terminal_growth": .08})
    with pytest.raises(ValueError, match="run these scenarios"):
        bench.submit_valuation(**SUBMIT[1])


def test_doubtful_choices_are_flagged(bench):
    bench.store.get("R1").pages[0] += " Exceptional item 50"
    bench.record_financials(**RECORD[1])
    bench.set_discount_rate(**RATE[1])
    out = bench.run_dcf(**{**CASES[1][1], "target_ebit_margin": .25})
    assert [any(w in c for c in out["cautions"]) for w in ("one year", "exceptional", "25.0% from 20.0%")] == [True] * 3
    bench.record_financials(**{**RECORD[1], "year_end": "2025-03-31"})
    bench.record_financials(**{**RECORD[1], "figures": [figure("exceptional_items", "50", subtract=True)]})
    assert bench.cautions() == []
