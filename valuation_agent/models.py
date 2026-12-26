"""Valuation arithmetic. Pure functions: no I/O, no LLM.

Money is in INR crore, share counts in crore, per-share values in INR and
rates are decimals (0.12 = 12%).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace


class ValuationError(ValueError):
    """The inputs cannot produce a meaningful valuation."""


def cost_of_equity(risk_free: float, beta: float, equity_risk_premium: float) -> float:
    return risk_free + beta * equity_risk_premium


def wacc(
    cost_of_equity: float,
    pre_tax_cost_of_debt: float,
    tax_rate: float,
    market_cap: float,
    debt: float,
) -> float:
    total = market_cap + debt
    if market_cap <= 0 or debt < 0:
        raise ValuationError("market cap must be positive and debt non-negative")
    return (
        cost_of_equity * market_cap / total
        + pre_tax_cost_of_debt * (1 - tax_rate) * debt / total
    )


def growth_path(initial: float, terminal: float, high_years: int, years: int) -> list[float]:
    """`initial` for `high_years`, then a straight line down to `terminal` in the last year."""
    if not 1 <= high_years <= years:
        raise ValuationError("high_growth_years must be between 1 and the forecast length")
    fade = years - high_years
    return [
        initial if t <= high_years else initial + (terminal - initial) * (t - high_years) / fade
        for t in range(1, years + 1)
    ]


@dataclass(frozen=True)
class DCFInputs:
    # Base year, from the annual report
    revenue: float
    ebit_margin: float
    # Equity bridge at the balance-sheet date
    debt: float  # borrowings + lease liabilities
    cash_and_investments: float  # cash, bank balances, non-operating investments
    minority_interest: float
    shares: float  # on today's share basis, i.e. after any later split or bonus
    # Assumptions
    growth: float
    target_ebit_margin: float
    tax_rate: float
    sales_to_capital: float  # incremental revenue per rupee of net reinvestment
    wacc: float
    cost_of_equity: float
    terminal_growth: float
    terminal_roic: float
    high_growth_years: int = 5
    margin_years: int = 5
    years: int = 10
    # Balance-sheet date -> valuation date
    years_elapsed: float = 0.0
    distributions_per_share: float = 0.0  # dividends paid since the balance-sheet date


@dataclass(frozen=True)
class DCFResult:
    value_per_share: float
    enterprise_value: float
    equity_value: float  # at the balance-sheet date
    pv_forecast: float
    pv_terminal: float
    terminal_share_of_ev: float
    implied_exit_ev_ebit: float
    forecast: list[dict]


def dcf(i: DCFInputs) -> DCFResult:
    """FCFF model: revenue growth fades, margin converges, reinvestment follows sales.

    Cash flows are discounted mid-year to the balance-sheet date, bridged to
    equity there, and the equity is rolled forward to the valuation date at the
    cost of equity less dividends already paid out.
    """
    if i.revenue <= 0 or i.shares <= 0 or i.sales_to_capital <= 0:
        raise ValuationError("revenue, shares and sales_to_capital must be positive")
    if i.terminal_growth >= i.wacc:
        raise ValuationError("terminal growth must be below WACC")
    if i.terminal_roic <= max(i.terminal_growth, 0):
        raise ValuationError("terminal ROIC must exceed terminal growth")
    if i.margin_years < 1 or i.years_elapsed < 0:
        raise ValuationError("margin_years must be >= 1 and years_elapsed >= 0")

    revenue, pv, rows = i.revenue, 0.0, []
    path = growth_path(i.growth, i.terminal_growth, i.high_growth_years, i.years)
    margin = i.ebit_margin
    for t, g in enumerate(path, start=1):
        previous, revenue = revenue, revenue * (1 + g)
        margin = i.ebit_margin + (i.target_ebit_margin - i.ebit_margin) * min(t / i.margin_years, 1)
        ebit = revenue * margin
        nopat = ebit - max(ebit, 0) * i.tax_rate
        # A shrinking business is not assumed to release capital.
        reinvestment = max(revenue - previous, 0) / i.sales_to_capital
        fcff = nopat - reinvestment
        discounted = fcff / (1 + i.wacc) ** (t - 0.5)
        pv += discounted
        rows.append(
            dict(year=t, growth=g, revenue=revenue, ebit_margin=margin, nopat=nopat,
                 reinvestment=reinvestment, fcff=fcff, pv=discounted)
        )

    ebit_next = revenue * (1 + i.terminal_growth) * margin
    if ebit_next <= 0:
        raise ValuationError("the terminal EBIT margin must be positive")
    fcff_next = ebit_next * (1 - i.tax_rate) * (1 - i.terminal_growth / i.terminal_roic)
    # The perpetuity's flows are mid-year too, hence the same half-year shift.
    terminal = fcff_next / (i.wacc - i.terminal_growth) * (1 + i.wacc) ** 0.5
    pv_terminal = terminal / (1 + i.wacc) ** i.years
    ev = pv + pv_terminal
    equity = ev - i.debt + i.cash_and_investments - i.minority_interest
    per_share = equity / i.shares * (1 + i.cost_of_equity) ** i.years_elapsed
    return DCFResult(
        value_per_share=per_share - i.distributions_per_share,
        enterprise_value=ev,
        equity_value=equity,
        pv_forecast=pv,
        pv_terminal=pv_terminal,
        terminal_share_of_ev=pv_terminal / ev,
        implied_exit_ev_ebit=terminal / (revenue * margin),
        forecast=rows,
    )


@dataclass(frozen=True)
class ExcessReturnInputs:
    """For banks, NBFCs and insurers, where debt is raw material and FCFF is meaningless."""

    book_value: float  # equity attributable to owners
    shares: float
    roe: float
    terminal_roe: float
    growth: float  # book value growth
    terminal_growth: float
    cost_of_equity: float
    high_growth_years: int = 5
    years: int = 10
    years_elapsed: float = 0.0
    distributions_per_share: float = 0.0


@dataclass(frozen=True)
class ExcessReturnResult:
    value_per_share: float
    equity_value: float
    book_value: float
    pv_excess_returns: float
    pv_terminal: float
    implied_price_to_book: float
    forecast: list[dict]


def excess_return(i: ExcessReturnInputs) -> ExcessReturnResult:
    if i.book_value <= 0 or i.shares <= 0:
        raise ValuationError("book value and shares must be positive")
    if i.terminal_growth >= i.cost_of_equity:
        raise ValuationError("terminal growth must be below the cost of equity")
    if i.growth > i.roe or i.terminal_growth > i.terminal_roe:
        raise ValuationError("book growth above ROE needs new shares, which this model does not dilute for")
    book, pv, rows = i.book_value, 0.0, []
    growth = growth_path(i.growth, i.terminal_growth, i.high_growth_years, i.years)
    roes = growth_path(i.roe, i.terminal_roe, i.high_growth_years, i.years)
    for t, (g, roe) in enumerate(zip(growth, roes), start=1):
        excess = (roe - i.cost_of_equity) * book
        discounted = excess / (1 + i.cost_of_equity) ** t
        pv += discounted
        rows.append(dict(year=t, opening_book=book, roe=roe, growth=g,
                         payout=1 - g / roe if roe > 0 else None,
                         excess_return=excess, pv=discounted))
        book *= 1 + g
    terminal = (i.terminal_roe - i.cost_of_equity) * book / (i.cost_of_equity - i.terminal_growth)
    pv_terminal = terminal / (1 + i.cost_of_equity) ** i.years
    equity = i.book_value + pv + pv_terminal
    per_share = equity / i.shares * (1 + i.cost_of_equity) ** i.years_elapsed
    return ExcessReturnResult(
        value_per_share=per_share - i.distributions_per_share,
        equity_value=equity,
        book_value=i.book_value,
        pv_excess_returns=pv,
        pv_terminal=pv_terminal,
        implied_price_to_book=equity / i.book_value,
        forecast=rows,
    )


def market_implied(inputs, price: float) -> tuple[str, float | None]:
    """What the price assumes, all else as in `inputs` (reverse valuation).

    For a DCF, the revenue growth in the high-growth years. For excess returns,
    the ROE earned in every year. None if no rate up to 60% reconciles the two.
    """
    if isinstance(inputs, DCFInputs):
        name, low = "growth", -0.2

        def value(x: float) -> float:
            return dcf(replace(inputs, growth=x)).value_per_share
    else:
        name, low = "roe", max(inputs.growth, inputs.terminal_growth)

        def value(x: float) -> float:
            return excess_return(replace(inputs, roe=x, terminal_roe=x)).value_per_share
    high = 0.6
    if not value(low) < price < value(high):
        return name, None
    for _ in range(80):
        mid = (low + high) / 2
        if value(mid) < price:
            low = mid
        else:
            high = mid
    return name, (low + high) / 2


def sensitivity(inputs, rate_steps=(-0.01, -0.005, 0, 0.005, 0.01),
                growth_steps=(-0.01, -0.005, 0, 0.005, 0.01)) -> dict:
    """Value per share as the discount rate and terminal growth move."""
    is_dcf = isinstance(inputs, DCFInputs)
    model = dcf if is_dcf else excess_return
    rate_name = "wacc" if is_dcf else "cost_of_equity"
    base_rate = getattr(inputs, rate_name)
    grid = []
    for dr in rate_steps:
        row = []
        for dg in growth_steps:
            trial = replace(inputs, **{rate_name: base_rate + dr,
                                       "terminal_growth": inputs.terminal_growth + dg})
            try:
                row.append(round(model(trial).value_per_share, 1))
            except ValuationError:
                row.append(None)
        grid.append(row)
    return {
        "rate": rate_name,
        "rates": [round(base_rate + d, 4) for d in rate_steps],
        "terminal_growth": [round(inputs.terminal_growth + d, 4) for d in growth_steps],
        "value_per_share": grid,
    }


def as_dict(result) -> dict:
    return asdict(result)
