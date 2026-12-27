"""NSE end-of-day prices, indices, corporate actions and filings.

Prices and index ratios come from NSE's daily bhavcopy files. Corporate
actions and filings come from the JSON endpoints behind NSE's own web pages,
which are undocumented and can change.
"""

from __future__ import annotations

import csv
import io
import json
import re
import statistics
import threading
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path

import requests

from .reports import USER_AGENT

SITE = "https://www.nseindia.in"  # moved from nseindia.com during 2026
ARCHIVES = "https://nsearchives.nseindia.com"
EQUITY_SERIES = ("EQ", "BE", "BZ", "SM", "ST")


class NSEError(RuntimeError):
    pass


FACE_VALUE_CHANGE = re.compile(
    r"(?:from|frm|split)\s*r[se]\.?\s*([\d.]+).*?to\s*r[se]\.?\s*([\d.]+)(?:\s*/-)?(?:\s*per\s*(?:equity\s*)?share)?")


@dataclass(frozen=True)
class CorporateAction:
    ex_date: date
    purpose: str

    @property
    def share_factor(self) -> float:
        """Shares after / shares before: 2.0 for a 1:1 bonus or a split from 10 to 5."""
        factor = 1.0
        text = self.purpose.lower()
        # Bonus preference shares and debentures leave the number of equity shares alone.
        if m := re.search(r"bonus(?!\s*-?\s*(?:ncrps|ncd|pref|\d*\s*deb))\D*?(\d+)\s*:\s*(\d+)", text):
            factor *= (int(m[1]) + int(m[2])) / int(m[2])
        if re.search(r"spli?t|sub-?\s*div|consolidation", text) and "reduction" not in text:
            if m := FACE_VALUE_CHANGE.search(text):
                old, new = float(m[1].rstrip(".")), float(m[2].rstrip("."))
                if new > 0:
                    factor *= old / new
        return factor

    @property
    def dividend(self) -> float:
        """INR per share; a purpose can combine an interim, a final and a special one."""
        text = FACE_VALUE_CHANGE.sub("", self.purpose.lower())
        if not re.search(r"\bdiv(?:idend)?\b", text):
            return 0.0
        return sum(float(a) for a in re.findall(
            r"(?<!premium )(?:rs\.?|re\.?|₹)\s*(\d+(?:\.\d+)?)(?=\s*(?:/-)?\s*per\s*(?:equity\s*)?sh)", text))


def _date(text: str) -> date | None:
    for fmt in ("%d-%b-%Y", "%d-%m-%Y", "%Y-%m-%d"):
        try:
            return datetime.strptime(text.strip(), fmt).date()
        except ValueError:
            pass
    return None


def _archive(url: str | None) -> str | None:
    """NSE's archive answers on two domains; use one, so that a file is cached once."""
    return url and url.replace("https://nsearchives.nseindia.in", ARCHIVES)


def _number(text: str | None) -> float | None:
    try:
        return float(text)
    except (TypeError, ValueError):
        return None


class NSE:
    def __init__(self, cache_dir: Path, today: date | None = None):
        self.dir = cache_dir / "nse"
        self.dir.mkdir(parents=True, exist_ok=True)
        self.today = today or date.today()
        self.session = requests.Session()
        self.session.headers.update({"User-Agent": USER_AGENT, "Accept": "*/*",
                                     "Accept-Language": "en-US,en;q=0.9", "Referer": SITE + "/"})
        self._lock = threading.Lock()
        self._next_request = 0.0
        self._warm = False

    # ---- transport

    def _get(self, url: str, params: dict | None = None) -> requests.Response:
        with self._lock:  # at most about three requests a second
            wait = self._next_request - time.monotonic()
            self._next_request = max(time.monotonic(), self._next_request) + 0.35
        if wait > 0:
            time.sleep(wait)
        for attempt in range(3):
            try:
                r = self.session.get(url, params=params, timeout=30)
            except requests.RequestException as e:
                error = NSEError(f"cannot reach {url}: {e}")
            else:
                if r.status_code < 500 and r.status_code != 429:
                    return r
                error = NSEError(f"{url} returned HTTP {r.status_code}")
            if attempt < 2:
                time.sleep(2 * (attempt + 1))
        raise error

    def _api(self, path: str, **params) -> object:
        for _ in range(2):
            if not self._warm:  # the API needs the cookies set by a page visit
                self._get(f"{SITE}/option-chain")
                self._warm = True
            r = self._get(f"{SITE}/api/{path}", params)
            if r.status_code == 200:
                try:
                    return r.json()
                except ValueError:
                    pass
            self._warm = False
        raise NSEError(f"NSE's {path} endpoint returned HTTP {r.status_code} without JSON")

    def _daily_file(self, url: str, name: str, day: date) -> list[dict] | None:
        """A daily CSV as rows, or None when none was published (weekend, holiday)."""
        path = self.dir / name
        if path.exists():
            text = path.read_text(encoding="utf-8")
        else:
            r = self._get(url)
            if r.status_code == 404:
                if (self.today - day).days > 7:
                    path.write_text("", encoding="utf-8")  # a holiday; do not ask again
                return None
            if r.status_code != 200:
                raise NSEError(f"{url} returned HTTP {r.status_code}")
            body = r.content
            if body[:2] == b"PK":
                with zipfile.ZipFile(io.BytesIO(body)) as z:
                    body = z.read(z.namelist()[0])
            text = body.decode("utf-8-sig")
            if "," not in text.split("\n", 1)[0] or text.lstrip().startswith("<"):
                raise NSEError(f"{url} did not return a CSV file")
            path.write_text(text, encoding="utf-8")
        if not text:
            return None
        return [{(k or "").strip(): (v or "").strip() for k, v in row.items() if isinstance(v, str)}
                for row in csv.DictReader(io.StringIO(text))]

    # ---- daily files

    def equities(self, day: date) -> list[dict] | None:
        name = f"BhavCopy_NSE_CM_0_0_0_{day:%Y%m%d}_F_0000.csv"
        return self._daily_file(f"{ARCHIVES}/content/cm/{name}.zip", name, day)

    def indices(self, day: date) -> list[dict] | None:
        name = f"ind_close_all_{day:%d%m%Y}.csv"
        return self._daily_file(f"{ARCHIVES}/content/indices/{name}", name, day)

    def trading_day(self, on_or_before: date) -> tuple[date, list[dict], list[dict]]:
        """The latest day, up to 10 back, with both an equity and an index file."""
        for back in range(11):
            day = on_or_before - timedelta(days=back)
            if day.weekday() == 6:
                continue
            rows = self.equities(day)
            indices = self.indices(day) if rows else None
            if rows and indices:
                return day, rows, indices
        raise NSEError(f"no NSE files in the 10 days up to {on_or_before}")

    @staticmethod
    def _stock_row(rows: list[dict], symbol: str) -> dict | None:
        matches = {r["SctySrs"]: r for r in rows if r["TckrSymb"] == symbol}
        return next((matches[s] for s in EQUITY_SERIES if s in matches), None)

    def quote(self, symbol: str) -> dict:
        day, rows, _ = self.trading_day(self.today)
        row = self._stock_row(rows, symbol.upper())
        if row is None:
            raise NSEError(f"{symbol} did not trade on NSE on {day}; check the symbol")
        return {"symbol": symbol.upper(), "name": row.get("FinInstrmNm", ""), "isin": row["ISIN"],
                "series": row["SctySrs"], "date": day.isoformat(), "close": float(row["ClsPric"]),
                "traded_value_cr": round(float(row["TtlTrfVal"]) / 1e7, 2)}

    def government_yield(self) -> dict:
        """Turnover-weighted yield of the 8 to 12-year government bonds traded on NSE.

        The file gives a bond's year of maturity but not its coupon dates, so maturity is taken as
        mid-year and half a coupon as accrued. That can move the result by about 0.2 points.
        """
        day, rows, _ = self.trading_day(self.today)
        found = []
        for r in rows:
            m = re.fullmatch(r"GOI LOAN\s+(\d+(?:\.\d+)?)%\s+(\d{4})", r.get("FinInstrmNm", ""))
            if r["SctySrs"] != "GS" or not m:
                continue
            coupon, years = float(m[1]), int(m[2]) + 0.5 - (day.year + day.timetuple().tm_yday / 365)
            if 8 <= years <= 12:
                clean = float(r["ClsPric"]) - coupon / 4
                found.append((bond_yield(clean, coupon, years), float(r["TtlTrfVal"]), r["TckrSymb"]))
        if not found:
            raise NSEError(f"no 8 to 12-year government bond traded on NSE on {day}; pass --risk-free-rate")
        total = sum(value for _, value, _ in found)
        return {"yield": round(sum(y * v for y, v, _ in found) / total, 4), "date": day.isoformat(),
                "bonds": {s: round(y, 4) for y, _, s in found},
                "source": "estimated from government bonds traded on NSE, to within about 0.2 points"}

    def index_ratios(self, name: str) -> dict:
        """P/E, P/B and yield now, with the range over month-ends of the last three years."""
        day, _, rows = self.trading_day(self.today)
        latest = self._index_row(rows, name)
        if latest is None:
            names = [r["Index Name"] for r in rows]
            close = [n for n in names if any(w in n.lower() for w in name.lower().split()
                                             if w != "nifty")]
            raise NSEError(f"no NSE index {name!r}; similar: {', '.join(close[:15]) or 'none'}")
        history: dict[str, list[float]] = {"P/E": [], "P/B": []}
        for _, _, past in self._sample([day - timedelta(days=30 * k) for k in range(1, 37)]):
            row = self._index_row(past, name)
            for ratio, values in history.items():
                if row and (v := _number(row.get(ratio))):
                    values.append(v)
        out = {"index": latest["Index Name"], "date": day.isoformat(),
               "close": _number(latest["Closing Index Value"]),
               "dividend_yield_pct": _number(latest.get("Div Yield"))}
        for ratio, values in history.items():
            out[ratio] = {"current": _number(latest.get(ratio))}
            if values:
                out[ratio] |= {"median": round(statistics.median(values), 2), "min": min(values),
                               "max": max(values), "month_samples": len(values)}
        return out

    @staticmethod
    def _index_row(rows: list[dict], name: str) -> dict | None:
        return next((r for r in rows if r["Index Name"].lower() == name.strip().lower()), None)

    def _sample(self, days: list[date]) -> list[tuple[date, list[dict], list[dict]]]:
        def load(day):
            try:
                return self.trading_day(day)
            except NSEError:
                return None
        with ThreadPoolExecutor(4) as pool:
            return [x for x in pool.map(load, days) if x]

    def price_risk(self, symbol: str, index: str = "Nifty 50", weeks: int = 104) -> dict:
        """Two-year weekly beta and total price move, adjusted for splits and bonuses."""
        symbol = symbol.upper()
        actions = self.corporate_actions(symbol)
        latest, *_ = self.trading_day(self.today)
        points: dict[date, tuple[float, float]] = {}
        for day, rows, indices in self._sample([latest - timedelta(weeks=k) for k in range(weeks + 1)]):
            stock, bench = self._stock_row(rows, symbol), self._index_row(indices, index)
            if stock and bench:
                points[day] = (float(stock["ClsPric"]) / share_factor(actions, day, self.today),
                               float(bench["Closing Index Value"]))
        series = [points[d] for d in sorted(points)]
        if len(series) < 40:
            raise NSEError(f"only {len(series)} weekly prices for {symbol}; beta needs 40. "
                           "Use a comparable company's beta or 1.0, and say so")
        stock_r = [b[0] / a[0] - 1 for a, b in zip(series, series[1:])]
        index_r = [b[1] / a[1] - 1 for a, b in zip(series, series[1:])]
        beta = statistics.covariance(stock_r, index_r) / statistics.variance(index_r)
        prices = [p[0] for p in series]
        first = min(points)
        return {
            "symbol": symbol, "benchmark": index, "from": first.isoformat(), "to": latest.isoformat(),
            "weekly_observations": len(stock_r), "raw_beta": round(beta, 3),
            "adjusted_beta": round(beta * 2 / 3 + 1 / 3, 3),
            "correlation": round(statistics.correlation(stock_r, index_r), 3),
            "annual_volatility": round(statistics.stdev(stock_r) * 52**0.5, 3),
            "stock_return": round(prices[-1] / prices[0] - 1, 4),
            "index_return": round(series[-1][1] / series[0][1] - 1, 4),
            "weekly_close_range": [round(min(prices), 2), round(max(prices), 2)],
        }

    # ---- corporate actions and filings

    def corporate_actions(self, symbol: str, years: int = 5) -> list[CorporateAction]:
        cached = self.dir / f"actions_{symbol.upper()}_{self.today}_{years}.json"
        if cached.exists():
            data = json.loads(cached.read_text(encoding="utf-8"))
        else:
            data = self._api("corporates-corporateActions", index="equities", symbol=symbol.upper(),
                             from_date=f"{self.today - timedelta(days=365 * years):%d-%m-%Y}",
                             to_date=f"{self.today:%d-%m-%Y}")
            if not isinstance(data, list):
                raise NSEError("NSE returned corporate actions in an unexpected shape")
            cached.write_text(json.dumps(data), encoding="utf-8")
        actions = [CorporateAction(d, row.get("subject", "")) for row in data
                   if (d := _date(row.get("exDate", "")))]
        return sorted(actions, key=lambda a: a.ex_date, reverse=True)

    def annual_reports(self, symbol: str) -> list[dict]:
        data = self._api("annual-reports", index="equities", symbol=symbol.upper())
        return [{"from": r.get("fromYr"), "to": r.get("toYr"), "url": _archive(r.get("fileName"))}
                for r in data.get("data", [])]

    def result_filings(self, symbol: str) -> list[dict]:
        """Quarterly results filed since 2025, newest first, as iXBRL web documents."""
        rows, page = [], 1
        while page <= 4:  # 20 filings a page
            data = self._api("integrated-filing-results", index="equities", symbol=symbol.upper(),
                             type="Integrated Filing- Financials", page=page, size=20, period_ended="all")
            found = data.get("data", [])
            rows += found
            if len(found) < 20:
                break
            page += 1
        return [{"quarter_end": r.get("qe_Date"), "basis": r.get("consolidated"),
                 "audited": r.get("audited"), "url": _archive(r.get("ixbrl"))} for r in rows]


def bond_yield(clean_price: float, coupon: float, years: float) -> float:
    """Annual yield, compounded half-yearly, of a bond with face value 100."""
    low, high = 0.0, 0.5
    for _ in range(60):
        y = (low + high) / 2
        discount = (1 + y / 2) ** (-2 * years)
        price = coupon * (1 - discount) / y + 100 * discount
        low, high = (y, high) if price > clean_price else (low, y)
    return (low + high) / 2


def share_factor(actions: list[CorporateAction], after: date, until: date) -> float:
    """How many of today's shares one share held on `after` has become."""
    factor = 1.0
    for a in actions:
        if after < a.ex_date <= until:
            factor *= a.share_factor
    return factor


def dividends_since(actions: list[CorporateAction], after: date, until: date) -> float:
    """Dividends per share gone ex since `after`, on today's share basis."""
    return sum(a.dividend / share_factor(actions, a.ex_date, until)
               for a in actions if after < a.ex_date <= until)
