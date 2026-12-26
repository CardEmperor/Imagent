import json
from datetime import date

import pytest

from valuation_agent.agent import AgentError, run
from valuation_agent.nse import CorporateAction
from valuation_agent.output import markdown, record
from valuation_agent.reports import Report, ReportStore
from valuation_agent.tools import Workbench

from scripted import scripted_client

PAGE = """Consolidated Statement of Profit and Loss
Revenue 10,000 9,000  Other income 200  Finance cost 100  Profit before tax 2,100
Tax 525  Profit for owners 1,575  EPS 15.75  Shares 100
Equity 8,000  Borrowings 1,000  Cash 500"""


class FakeNSE:
    session = None

    def quote(self, symbol):
        return {"symbol": symbol, "date": "2026-12-24", "close": 100.0}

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


def tool_results(request):
    return [b for b in request["messages"][-1]["content"] if b["type"] == "tool_result"]


def test_full_run_writes_a_report(bench):
    requests = []
    run(bench, client=scripted_client([[RECORD], [RATE], CASES, [("run_multiples", {"index": "Nifty IT"})], [SUBMIT],
                                       "Done."], requests))
    assert not any(r.get("is_error") for q in requests[1:] for r in tool_results(q))
    assert all(q["fallbacks"] == "default" and "thread" not in q for q in requests)
    inputs = bench.scenarios["base"].inputs
    assert inputs.shares == 200  # 100 crore, doubled by the bonus after year end
    assert inputs.distributions_per_share == 2  # Rs 4 before the bonus
    assert inputs.ebit_margin == pytest.approx(.2)  # (2,100 + 100 - 200) / 10,000
    # EPS on the new share count, 7.875, at the index's median P/E of 25
    assert bench.multiples[0]["P/E"]["value_at_index_multiple"]["median"] == 196.9
    text = markdown(bench)
    assert "R1 p.1" in text and "2026-10-01: Demerger" in text and "lease liabilities" in text
    json.dumps(record(bench))


def test_failure_after_submission_keeps_the_valuation(bench):
    run(bench, client=scripted_client([[RECORD], [RATE], CASES, [SUBMIT]], []))  # no turn left to answer with
    assert bench.submission


def test_unverifiable_figure_goes_back_as_an_error(bench):
    requests = []
    bad = ("record_financials", {**RECORD[1], "figures": [figure("revenue", "12,345")]})
    with pytest.raises(AgentError, match="gave up"):
        run(bench, client=scripted_client([[bad], "gave up"], requests))
    result = tool_results(requests[1])[0]
    assert result["is_error"] and "12,345 is not on page 1" in json.dumps(result["content"])
    assert not bench.financials.years


@pytest.mark.parametrize("reason", ["max_tokens", "refusal"])
def test_calls_in_a_cut_off_turn_do_not_run(bench, reason):
    with pytest.raises(AgentError, match=reason):
        run(bench, client=scripted_client([{"stop": reason, "calls": [RECORD]}], []))
    assert not bench.financials.years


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
