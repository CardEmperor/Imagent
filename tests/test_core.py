from dataclasses import replace
from datetime import date

import pytest

from valuation_agent.financials import Financials, FinancialsError, appears_on_page, parse_number
from valuation_agent.models import (DCFInputs, ExcessReturnInputs, ValuationError, dcf,
                                    excess_return, growth_path, market_implied, sensitivity)
from valuation_agent.nse import CorporateAction, bond_yield, dividends_since, share_factor
from valuation_agent.reports import Report, ReportError, fetch, html_pages, page_links

BASE = DCFInputs(revenue=1000, ebit_margin=.2, debt=100, cash_and_investments=50,
                 minority_interest=10, shares=10, growth=.1, target_ebit_margin=.2, tax_rate=.25,
                 sales_to_capital=2, wacc=.12, cost_of_equity=.12, terminal_growth=.05,
                 terminal_roic=.15)


def test_dcf_matches_closed_form():
    # Constant growth with reinvestment at the terminal rate is a growing perpetuity.
    i = replace(BASE, growth=.05, terminal_growth=.05, sales_to_capital=1.0, debt=0,
                cash_and_investments=0, minority_interest=0)
    nopat1 = 1050 * .2 * .75
    reinvest1 = 50 / 1.0
    i = replace(i, terminal_roic=.05 * nopat1 / reinvest1)
    expected = (nopat1 - reinvest1) / (.12 - .05) * 1.12 ** .5
    assert dcf(i).enterprise_value == pytest.approx(expected, rel=1e-9)


def test_dcf_bridge_and_roll_forward():
    r = dcf(BASE)
    assert r.equity_value == pytest.approx(r.enterprise_value - 100 + 50 - 10)
    later = dcf(replace(BASE, years_elapsed=.5, distributions_per_share=3))
    assert later.value_per_share == pytest.approx(r.value_per_share * 1.12 ** .5 - 3)


def test_dcf_rejects_impossible_terminals():
    with pytest.raises(ValuationError):
        dcf(replace(BASE, terminal_growth=.12))
    with pytest.raises(ValuationError):
        dcf(replace(BASE, terminal_roic=.04))


def test_growth_path_ends_at_terminal():
    assert growth_path(.2, .05, 5, 10)[4] == .2
    assert growth_path(.2, .05, 5, 10)[-1] == pytest.approx(.05)
    assert growth_path(.2, .05, 10, 10)[-1] == .2


def test_excess_return_is_book_value_when_roe_equals_cost():
    i = ExcessReturnInputs(book_value=500, shares=10, roe=.13, terminal_roe=.13, growth=.1,
                           terminal_growth=.05, cost_of_equity=.13)
    assert excess_return(i).value_per_share == pytest.approx(50)
    assert excess_return(replace(i, roe=.18, terminal_roe=.15)).value_per_share > 50


def test_market_implied_round_trips():
    price = dcf(replace(BASE, growth=.137)).value_per_share
    assert market_implied(BASE, price) == ("growth", pytest.approx(.137, abs=1e-6))
    assert market_implied(BASE, 1e9) == ("growth", None)
    bank = ExcessReturnInputs(book_value=500, shares=10, roe=.17, terminal_roe=.17, growth=.1,
                              terminal_growth=.05, cost_of_equity=.13)
    price = excess_return(bank).value_per_share
    assert market_implied(replace(bank, roe=.15, terminal_roe=.13), price) == ("roe", pytest.approx(.17, abs=1e-6))
    with pytest.raises(ValuationError):
        excess_return(replace(bank, growth=.2))


def test_sensitivity_centre_is_base_case():
    s = sensitivity(BASE)
    assert s["value_per_share"][2][2] == round(dcf(BASE).value_per_share, 1)
    assert s["value_per_share"][0][2] > s["value_per_share"][4][2]


@pytest.mark.parametrize("printed,value", [
    ("1,23,456.7", 123456.7), ("(1,234)", -1234), ("-12", -12), ("₹ 45.5", 45.5), ("−3", -3)])
def test_parse_number(printed, value):
    assert parse_number(printed) == value


def test_parse_number_rejects_prose():
    with pytest.raises(FinancialsError):
        parse_number("about 12")


def test_appears_on_page():
    page = "Revenue 1,62,990 1,53,670\nTax (10,858)\nEPS 63.29"
    assert appears_on_page("1,62,990", page) and appears_on_page("(10,858)", page)
    assert not appears_on_page("62,990", page)  # tail of a longer number
    assert not appears_on_page("63", page)  # integer part only
    assert not appears_on_page("1,62,991", page)


REPORT = Report("R1", "x", ["cover", "Revenue 1,000 lakh\nCurrent borrowings 200\nNon-current 300"])
FY = date(2026, 3, 31)


def test_record_sums_and_scales():
    f = Financials()
    f.record(REPORT, FY, "consolidated", "lakh", [
        {"field": "revenue", "printed": "1,000", "page": 2},
        {"field": "borrowings", "printed": "200", "page": 2},
        {"field": "borrowings", "printed": "300", "page": 2}])
    assert f.latest().values == pytest.approx({"revenue": 10, "borrowings": 5})


def test_bad_figures_are_refused_and_good_ones_kept():
    f = Financials()
    problems = f.record(REPORT, FY, "consolidated", "lakh", [
        {"field": "revenue", "printed": "1,000", "page": 2},
        {"field": "borrowings", "printed": "200", "page": 2},
        {"field": "borrowings", "printed": "300", "page": 1},
        {"field": "cash", "printed": "777", "page": 2}])
    assert set(f.latest().values) == {"revenue"}  # half a sum is not kept
    assert "it is on 2" in problems[0] and "nowhere in this report" in problems[1]


def test_unit_mistake_is_flagged():
    f = Financials()
    r = Report("R", "x", ["Profit 5,000 Shares 100 EPS 0.50"])
    f.record(r, FY, "consolidated", "crore", [
        {"field": "net_profit", "printed": "5,000", "page": 1},
        {"field": "shares", "printed": "100", "page": 1},
        {"field": "eps", "printed": "0.50", "page": 1}])
    assert "EPS" in f.checks(f.latest())[0]


@pytest.mark.parametrize("purpose,factor,dividend", [
    ("Bonus 1:1", 2, 0),
    ("Bonus 1:2", 1.5, 0),
    ("Face Value Split (Sub-Division) - From Rs 10/- Per Share To Rs 2/- Per Share", 5, 0),
    ("Face Value Split From Rs.2 To Re.1", 2, 0),
    ("Interim Dividend - Rs 21 Per Share", 1, 21),
    ("Dividend - Rs 20 Per Share/Special Dividend - Rs 8.50 Per Share", 1, 28.5),
    ("Annual General Meeting/Dividend - Re 0.50 Per Share", 1, .5),
    ("Fv Splt Frm Rs 10 To Re 1", 10, 0),
    ("Bonus 1:1/Face Value Split (Sub-Division) - From Rs 10/- Per Share To Rs 5/- Per Share", 4, 0),
    ("Dividend - Rs 10 Per Share/Face Value Split (Sub-Division) - From Rs 10/- Per Share To Re 1/- Per Share", 10, 10),
    ("Interim Div - Rs 6/- Per Share", 1, 6),
    ("Scheme Of Arrangement - Bonus Ncrps 4:1", 1, 0),
    ("Scheme Of Arrangement - Bonus Debentures 1:1", 1, 0),
    ("Consolidation Of Equity Shares From Re 1 Per Share To Rs 10 Per Share", .1, 0),
    ("Buy Back", 1, 0)])
def test_corporate_action_parsing(purpose, factor, dividend):
    a = CorporateAction(date(2026, 6, 1), purpose)
    assert a.share_factor == pytest.approx(factor)
    assert a.dividend == pytest.approx(dividend)


def test_dividend_before_a_bonus_is_restated():
    actions = [CorporateAction(date(2026, 6, 1), "Dividend - Rs 10 Per Share"),
               CorporateAction(date(2026, 9, 1), "Bonus 1:1")]
    today = date(2026, 12, 24)
    assert share_factor(actions, FY, today) == 2
    assert dividends_since(actions, FY, today) == 5
    assert dividends_since(actions, date(2026, 6, 1), today) == 0


def test_search_prefers_the_exact_phrase():
    r = Report("R", "x", ["balance of the sheet", "Consolidated Balance Sheet as at", "nothing"])
    hits = r.search("consolidated balance sheet")
    assert hits[0]["page"] == 2 and len(hits) == 2


def test_page_links_puts_documents_first():
    links = page_links(b'<a href="/about">About</a><a href="ar.pdf">Annual Report</a>',
                       "https://example.com/investors/")
    assert links[0]["url"] == "https://example.com/investors/ar.pdf"


@pytest.mark.parametrize("url", ["file:///etc/passwd", "http://127.0.0.1/x", "http://169.254.169.254/",
                                 "http://localhost/x"])
def test_fetch_refuses_local_targets(url):
    with pytest.raises(ReportError):
        fetch(url)


def test_html_pages_keeps_table_rows_together():
    pages = html_pages(b"<script>x</script><p>Results</p><table><tr><td>Revenue</td><td>1,234</td></tr></table>")
    assert pages == ["Results\nRevenue | 1,234\n"]


def test_signs_of_charges_and_outflows():
    r = Report("R", "x", ["Exceptional item 1,289 Capex (2,727)"])
    f = Financials()
    f.record(r, FY, "consolidated", "crore", [
        {"field": "exceptional_items", "printed": "1,289", "page": 1, "subtract": True},
        {"field": "capex", "printed": "(2,727)", "page": 1}])
    assert f.latest().values == {"exceptional_items": -1289, "capex": 2727}


def test_search_puts_the_statement_above_notes_that_name_it():
    r = Report("R", "x", ["see the\nBalance Sheet for balance sheet detail, balance sheet",
                          "Balance Sheet as at March 31\nTotal assets 1,000 2,000"])
    assert r.search("balance sheet")[0]["page"] == 2


def test_bond_yield():
    assert bond_yield(100, 7, 10) == pytest.approx(.07)
    assert bond_yield(95, 7, 10) > .07


def test_a_plain_share_count_in_a_crore_statement():
    f = Financials()
    f.record(Report("R", "x", ["Shares 412,01,08,168"]), FY, "consolidated", "crore",
             [{"field": "shares", "printed": "412,01,08,168", "page": 1}])
    assert f.latest().values["shares"] == pytest.approx(412.0108168)
