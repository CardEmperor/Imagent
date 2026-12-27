"""The web application."""

from __future__ import annotations

import base64

from flask import Flask, Response, abort, jsonify, render_template, request

from .. import charts, documents
from ..quick import Valuation
from ..service import FORMATS, Busy, Job, Service


def create_app(service: Service | None) -> Flask:
    """`service` is None only when the page is rendered for the static site."""
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = 4096

    @app.after_request
    def headers(r: Response) -> Response:
        r.headers["Content-Security-Policy"] = ("default-src 'self'; img-src 'self' data:; frame-ancestors 'none'; "
                                                "base-uri 'none'; form-action 'self'")
        r.headers["X-Content-Type-Options"] = "nosniff"
        r.headers["Referrer-Policy"] = "no-referrer"
        return r

    @app.get("/")
    def index():
        return render_template("index.html", static=False, detailed=service.model is not None)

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
        if kind not in FORMATS or job.valuation is None:
            abort(404)
        name = f"{job.symbol.replace('&', 'and')}_{job.valuation.price_date}.{kind}"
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
    if job.status == "done":
        v = job.valuation
        chart = charts.price_and_forecast(v.prices, documents.forecast_dates(v)) if v.prices else b""
        out["report"] = {**summary_of(v), "chart": "data:image/png;base64," + base64.b64encode(chart).decode() if chart else None}
    return out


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
        "has_chart": bool(v.prices),
    }
