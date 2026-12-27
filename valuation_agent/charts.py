"""Charts for the reports, as PNG bytes."""

from __future__ import annotations

import io
import threading
from datetime import date

import matplotlib

matplotlib.use("Agg")
from matplotlib.dates import ConciseDateFormatter, AutoDateLocator  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

BLUE, ORANGE, INK, MUTED, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e4e4e4"
_lock = threading.Lock()  # matplotlib's font cache is shared


def _figure(height: float) -> tuple[Figure, object]:
    fig = Figure(figsize=(7.2, height), dpi=200, facecolor="white", layout="constrained")
    ax = fig.add_subplot()
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#bbbbbb")
    ax.tick_params(colors=MUTED, labelsize=8, length=0)
    ax.set_axisbelow(True)
    return fig, ax


def _png(fig: Figure) -> bytes:
    out = io.BytesIO()
    with _lock:
        fig.savefig(out, format="png")
    return out.getvalue()


def money(x: float) -> str:
    return f"₹{x:,.0f}" if x >= 100 else f"₹{x:,.2f}"


def price_and_forecast(prices: list[tuple[date, float]], forecast: list[tuple[date, dict]]) -> bytes:
    """The past price, then the forecast's 80% range and centre."""
    fig, ax = _figure(3.1)
    days, values = zip(*prices)
    ax.plot(days, values, color=BLUE, lw=2, solid_capstyle="round")
    ax.grid(axis="y", color=GRID, lw=.8)
    if forecast:
        when = [days[-1]] + [d for d, _ in forecast]
        low, mid, high = ([values[-1]] + [f[k] for _, f in forecast] for k in ("low", "price", "high"))
        ax.fill_between(when, low, high, color=ORANGE, alpha=.22, lw=0)
        ax.plot(when, mid, color=ORANGE, lw=2)
        for y, text in ((high[-1], f"High {money(high[-1])}"), (mid[-1], f"Centre {money(mid[-1])}"),
                        (low[-1], f"Low {money(low[-1])}")):
            ax.annotate(text, (when[-1], y), xytext=(6, 0), textcoords="offset points", va="center", fontsize=8, color=INK)
        ax.annotate("Forecast, 80% range", (when[len(when) // 2], max(high)), xytext=(0, 8),
                    textcoords="offset points", ha="center", fontsize=8, color=MUTED)
    ax.plot(days[-1], values[-1], "o", ms=7, color=BLUE, mec="white", mew=1.5, zorder=5)
    ax.annotate(f"Close {money(values[-1])}", (days[-1], values[-1]), xytext=(0, -20), textcoords="offset points",
                ha="right", fontsize=8, color=INK, bbox=dict(boxstyle="square,pad=.2", fc="white", ec="none", alpha=.85))
    ax.yaxis.set_major_formatter(lambda x, _: money(x) if x else "₹0")
    locator = AutoDateLocator(maxticks=9)
    ax.xaxis.set_major_locator(locator)
    ax.xaxis.set_major_formatter(ConciseDateFormatter(locator, show_offset=False))
    ax.set_ylim(bottom=0)
    ax.margins(x=0.01)
    return _png(fig)


def value_against_price(cases: list[tuple[str, float]], price: float) -> bytes:
    """Each case's value as a bar, with the market price as a line across them."""
    fig, ax = _figure(.55 + .42 * len(cases))
    names, values = zip(*cases)
    ax.barh(range(len(cases)), values, height=.55, color=BLUE)
    ax.set_yticks(range(len(cases)), names, fontsize=9, color=INK)
    ax.invert_yaxis()
    top = max(*values, price) * 1.16
    ax.set_xlim(0, top)
    for i, x in enumerate(values):
        ax.annotate(money(x), (x, i), xytext=(5, 0), textcoords="offset points", va="center", fontsize=9, color=INK,
                    bbox=dict(boxstyle="square,pad=.15", fc="white", ec="none"))
    ax.axvline(price, color=INK, lw=1.5, zorder=0 if price < min(values) else 2)
    ax.annotate(f"Price {money(price)}", (price, 1), xycoords=("data", "axes fraction"), xytext=(0, 4),
                textcoords="offset points", ha="center", fontsize=9, color=INK, annotation_clip=False)
    ax.set_xticks([])
    ax.spines["bottom"].set_visible(False)
    return _png(fig)
