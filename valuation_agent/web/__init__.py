"""The web application."""

from __future__ import annotations

import base64

from flask import Flask, Response, abort, jsonify, render_template, request

from .. import charts, documents, factors, performance, portfolio, rendering
from ..nse import NSEError
from ..quick import Valuation
from ..service import FORMATS, Busy, Job, Service


def create_app(service: Service) -> Flask:
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = 64 * 1024

    @app.after_request
    def headers(r: Response) -> Response:
        r.headers["Content-Security-Policy"] = ("default-src 'self'; img-src 'self' data: blob:; script-src 'self' 'wasm-unsafe-eval'; "
                                                "worker-src 'self'; connect-src 'self' data: blob:; frame-ancestors 'none'; "
                                                "base-uri 'none'; form-action 'self'")
        r.headers["X-Content-Type-Options"] = "nosniff"
        r.headers["Referrer-Policy"] = "no-referrer"
        return r

    @app.get("/")
    def index():
        return render_template("index.html", detailed=service.model is not None)

    @app.get("/api/symbols")
    def symbols():
        """Up to ten companies whose symbol or name matches."""
        q = request.args.get("q", "").strip().upper()[:40]
        if not q:
            return jsonify([])
        every = service.market.symbols()
        starts = [x for x in every if x[0].startswith(q)]
        rest = [x for x in every if not x[0].startswith(q) and (q in x[0] or q in x[1].upper())]
        return jsonify([{"symbol": s, "name": n} for s, n in (starts + rest)[:10]])

    @app.get("/api/companies")
    def companies():
        """Every company with its last price, to recognise holdings by. Loads prices if need be."""
        try:
            _, panel, _ = service.market.get()
        except NSEError as e:
            return jsonify(error=str(e)), 503
        names = dict(service.market.symbols())
        last = dict(zip(panel.symbols, panel.close[-1]))
        return jsonify([{"symbol": s, "name": n, "price": round(float(last[s]), 2)} for s, n in names.items()
                        if s in last and last[s] == last[s]])

    @app.post("/api/portfolios")
    def analyse():
        body = request.get_json(silent=True)
        if not isinstance(body, dict):
            return jsonify(error="Add at least one holding."), 400
        try:
            return jsonify(describe(service.submit_portfolio(body.get("holdings")))), 202
        except ValueError as e:
            return jsonify(error=str(e)), 400
        except Busy as e:
            return jsonify(error=str(e)), 503

    @app.post("/api/reports")
    def create():
        # Requiring JSON keeps other sites' forms from starting jobs.
        body = request.get_json(silent=True)
        if not isinstance(body, dict) or not isinstance(body.get("symbol"), str):
            return jsonify(error="Enter an NSE symbol."), 400
        try:
            job = service.submit(body["symbol"], body.get("detailed") is True, share(body.get("growth")),
                                 share(body.get("margin")))
        except ValueError as e:
            return jsonify(error=str(e)), 400
        except Busy as e:
            return jsonify(error=str(e)), 503
        return jsonify(describe(job)), 202

    @app.get("/api/reports/<job_id>")
    def status(job_id: str):
        return jsonify(describe(find(job_id)))

    @app.get("/reports/<job_id>.<kind>")
    def download(job_id: str, kind: str):
        job = find(job_id)
        if kind not in FORMATS or job.status != "done":
            abort(404)
        day = job.valuation.price_date if job.valuation else job.portfolio.dates[-1].isoformat()
        name = f"{job.symbol.replace('&', 'and')}_{day}.{kind}"
        return Response(job.file(kind), mimetype=FORMATS[kind][0],
                        headers={"Content-Disposition": f'attachment; filename="{name}"'})

    def find(job_id: str) -> Job:
        return service.jobs.get(job_id) or abort(404)

    return app


def share(x) -> float | None:
    """A percentage from the form as a fraction."""
    if x is None or x == "":
        return None
    if isinstance(x, bool) or not isinstance(x, (int, float)):
        raise ValueError("Growth and margin must be numbers.")
    return x / 100


def describe(job: Job) -> dict:
    out = {"id": job.id, "symbol": job.symbol, "status": job.status, "step": job.step, "error": job.error}
    if job.status == "done" and job.portfolio:
        out["portfolio"] = portfolio.for_page(job.portfolio)
    elif job.status == "done":
        v = job.valuation
        chart = charts.price_and_forecast(v.prices, documents.forecast_dates(v)) if v.prices else b""
        out["report"] = {**summary_of(v), "chart": data_url(chart),
                         "performance_chart": data_url(performance_chart(v))}
    return out


def data_url(png: bytes) -> str | None:
    return "data:image/png;base64," + base64.b64encode(png).decode() if png else None


def performance_chart(v: Valuation) -> bytes:
    p = v.performance
    if not p or not v.prices:
        return b""
    return charts.rebased([(v.symbol, v.prices), ("Nifty 50", p["nifty_prices"])]
                          + ([(p["sector_index"], p["sector_prices"])] if p["sector_index"] else []))


def summary_of(v: Valuation) -> dict:
    """What the page shows of a report, apart from the chart."""
    return {
        "name": v.name, "price": v.price, "price_date": v.price_date, "value": v.value, "method": v.method,
        "headline": documents.headline(v), "summary": v.summary, "cautions": v.cautions, "not_valued": v.not_valued,
        "model_text": v.model_text, "forecast_note": v.forecast_note,
        "cases": [{"name": n, "value": v.cases[n].value, "rationale": v.cases[n].rationale}
                  for n in documents.CASES if n in v.cases],
        "forecast": [{"date": f"{d:%d %b %Y}", "price": f["price"], "low": f["low"], "high": f["high"],
                      "chance_of_rise": f["chance_of_rise"]} for d, f in documents.forecast_dates(v)],
        "performance": {
            "verdict": performance.verdict(v.performance), "sector": v.performance["sector_index"],
            "returns": v.performance["returns"], "indicators": performance.indicators(v.performance, v.price),
            "footnote": performance.footnote(v.performance)}
        if v.performance else None,
        "factors": rendering.for_page([factors.section(v.symbol, v.factors, v.quality, v.factor_record)])
        if v.factor_record or v.factors or v.quality else [],
    }
