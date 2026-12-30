"""Solar ROI Prediction API + dashboard.

Canonical endpoints (v1):
    GET  /api/v1/health      service + profile readiness
    GET  /api/v1/sites       configured sites, coordinates and tariff basis
    POST /api/v1/roi-report  validated ROI projection (JSON)
    GET  /                   HTML dashboard (browser) or JSON index (API clients)

Legacy aliases kept for existing clients: /health, /tariffs, /roi-report.

All financial logic lives in ``solar_common.project_system`` so the API and
``stage56_financial_roi.py`` always agree.
"""
from __future__ import annotations

import logging
import math
import os
import sys
from pathlib import Path

from flask import Flask, jsonify, request

from solar_common import (
    BASE_DIR,
    _UNSET,
    city_key,
    load_config,
    load_site_profile,
    project_system,
    sites_dir_default,
)

VERSION = "1.0.0"
LOG_DIR = BASE_DIR / "logs"
LOG_DIR.mkdir(exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler(LOG_DIR / "api.log", mode="a", encoding="utf-8"),
        logging.StreamHandler(sys.stdout),
    ],
)
log = logging.getLogger("api")

app = Flask(__name__)
app.json.sort_keys = False

CONFIG = load_config()

REQUIRED_FIELDS = ("system_kwp", "install_cost_rs", "monthly_usage_kwh", "city")
OPTIONAL_FIELDS = (
    "net_metering_pct",
    "annual_om_rs",
    "tariff_escalation",
    "discount_rate",
    "horizon_years",
    "degradation_rate",
    "om_escalation",
    "inverter_replacement_year",
    "inverter_replacement_cost_rs",
)
_ALLOWED_FIELDS = set(REQUIRED_FIELDS) | set(OPTIONAL_FIELDS)

# (min, max, integer, allow_null)
_LIMITS = {
    "system_kwp": (None, 100.0, False, False),           # > 0 enforced separately
    "install_cost_rs": (None, 1e9, False, False),         # > 0 enforced separately
    "monthly_usage_kwh": (0.0, 1e6, False, False),
    "net_metering_pct": (0.0, 1.0, False, False),
    "annual_om_rs": (0.0, 1e7, False, False),
    "tariff_escalation": (0.0, 0.25, False, False),
    "discount_rate": (0.0, 0.30, False, False),
    "horizon_years": (1.0, 30.0, True, False),
    "degradation_rate": (0.0, 0.05, False, False),
    "om_escalation": (0.0, 0.25, False, False),
    "inverter_replacement_year": (1.0, 30.0, True, True),
    "inverter_replacement_cost_rs": (0.0, 1e8, False, False),
}


# ─────────────────────────────────────────────────────────────────────────────
# Validation
# ─────────────────────────────────────────────────────────────────────────────

def validate_payload(body) -> tuple[dict | None, list[dict]]:
    """Validate a raw ROI request body.

    Returns ``(clean_payload, errors)``. ``clean_payload`` is None when any
    error was found. Error messages are safe to show to API clients.
    """
    if not isinstance(body, dict):
        return None, [{"field": "body", "message": "Request body must be a JSON object"}]

    errors: list[dict] = []

    for field in body:
        if field not in _ALLOWED_FIELDS:
            errors.append({"field": field, "message": "Unknown field"})

    for field in REQUIRED_FIELDS:
        if field not in body or body[field] is None:
            errors.append({"field": field, "message": "This field is required"})

    clean: dict = {}

    # city
    if "city" in body and body["city"] is not None:
        city = body["city"]
        if not isinstance(city, str) or not city.strip():
            errors.append({"field": "city", "message": "city must be a non-empty string"})
        else:
            key = city_key(city)
            if key not in CONFIG["sites"]:
                supported = ", ".join(sorted(CONFIG["sites"]))
                errors.append({
                    "field": "city",
                    "message": f"Unknown city '{city}'. Supported cities: {supported}",
                })
            else:
                clean["city"] = key

    # numeric fields
    for field in _ALLOWED_FIELDS - {"city"}:
        if field not in body:
            continue
        value = body[field]
        if value is None:
            if field == "inverter_replacement_year":
                clean[field] = None  # explicit null disables replacement
            elif field in REQUIRED_FIELDS:
                pass  # already reported as required
            else:
                errors.append({"field": field, "message": "Must be a number, not null"})
            continue

        if isinstance(value, bool) or not isinstance(value, (int, float)):
            errors.append({"field": field, "message": "Must be a number"})
            continue
        if not math.isfinite(float(value)):
            errors.append({"field": field, "message": "Must be a finite number"})
            continue

        lo, hi, is_int, _ = _LIMITS[field]
        fval = float(value)

        if field in ("system_kwp", "install_cost_rs"):
            if fval <= 0:
                errors.append({"field": field, "message": f"{field} must be greater than 0"})
                continue
        if lo is not None and fval < lo:
            errors.append({"field": field, "message": f"{field} must be at least {lo:g}"})
            continue
        if hi is not None and fval > hi:
            errors.append({"field": field, "message": f"{field} must be at most {hi:g}"})
            continue
        if is_int:
            if fval != int(fval):
                errors.append({"field": field, "message": f"{field} must be an integer"})
                continue
            clean[field] = int(fval)
        else:
            clean[field] = fval

    if errors:
        return None, errors
    return clean, []


def _error_response(status: int, message: str, fields: list[dict] | None = None):
    payload = {"error": message}
    if fields is not None:
        payload["fields"] = fields
    return jsonify(payload), status


# ─────────────────────────────────────────────────────────────────────────────
# Data helpers
# ─────────────────────────────────────────────────────────────────────────────

def _profile_status() -> dict:
    """Which configured sites have a generated Stage 4 profile."""
    sdir = sites_dir_default()
    ready = sorted(k for k in CONFIG["sites"] if (sdir / f"{k}.json").exists())
    missing = sorted(k for k in CONFIG["sites"] if k not in ready)
    return {"ready": ready, "missing": missing, "dir": str(sdir)}


def _site_payload(key: str, site: dict, ready: list[str]) -> dict:
    tariff = site["tariff"]
    return {
        "city": key,
        "name": site.get("name", key.title()),
        "lat": site["lat"],
        "lon": site["lon"],
        "altitude_m": site.get("altitude_m"),
        "tz": site.get("tz"),
        "tilt_deg": site.get("tilt_deg"),
        "azimuth_deg": site.get("azimuth_deg"),
        "discom": site.get("discom"),
        "profile_ready": key in ready,
        "tariff": {
            "effective_from": tariff.get("effective_from"),
            "source": tariff.get("source"),
            "note": tariff.get("note"),
            "per_unit_addon_rs": tariff.get("per_unit_addon", 0.0),
            "surcharge_pct": tariff.get("surcharge_pct", 0.0),
            "fixed_charge_rs_per_kw_month": tariff.get("fixed_charge_rs_per_kw_month", 0.0),
            "slabs": tariff.get("usage_tiers") or tariff.get("slabs", []),
            "usage_tiers": tariff.get("usage_tiers"),
        },
    }


def _sites_payload() -> dict:
    status = _profile_status()
    fin = CONFIG["finance"]
    return {
        "default_city": CONFIG.get("default_city", "delhi"),
        "default_system_kwp": CONFIG.get("default_system_kwp", 6.0),
        "sites": [_site_payload(k, v, status["ready"]) for k, v in CONFIG["sites"].items()],
        "subsidy_slabs": {
            "up_to_1_kwp": 30_000,
            "up_to_2_kwp": 60_000,
            "up_to_3_kwp": 78_000,
            "above_3_kwp": "78000 + 9000 per additional kWp, capped at 10 kWp (141000)",
        },
        "defaults": {
            "net_metering_pct": fin["net_metering_pct"],
            "tariff_escalation": fin["tariff_escalation"],
            "discount_rate": fin["discount_rate"],
            "horizon_years": fin["horizon_years"],
            "degradation_rate": fin["degradation_rate_per_year"],
            "om_rs_per_kwp_year": fin["om_rs_per_kwp_year"],
            "om_escalation": fin["om_escalation"],
            "inverter_replacement_year": fin.get("inverter_replacement_year"),
            "inverter_replacement_rs_per_kwp": fin.get("inverter_replacement_rs_per_kwp", 0.0),
        },
        "disclaimer": (
            "Indicative estimates. Tariffs exclude local FPPAS/FAC adjustments, "
            "electricity duty, meter rent and state subsidies unless noted in the "
            "site's tariff note. Verify against your latest bill and DISCOM order."
        ),
    }


def _run_roi(clean: dict) -> dict:
    """Run the shared projection for a validated payload."""
    city = clean["city"]
    profile = load_site_profile(city)
    kwargs = {
        "config": CONFIG,
        "city": city,
        "system_kwp": clean["system_kwp"],
        "install_cost_rs": clean["install_cost_rs"],
        "monthly_usage_kwh": clean["monthly_usage_kwh"],
        "monthly_profile": profile["monthly"],
        "hourly_kwh_per_kwp": profile["hourly"],
        "site_meta": profile["meta"],
    }
    for field in OPTIONAL_FIELDS:
        if field in clean:
            kwargs[field] = clean[field]
    return project_system(**kwargs)


# ─────────────────────────────────────────────────────────────────────────────
# API routes
# ─────────────────────────────────────────────────────────────────────────────

def _health():
    status = _profile_status()
    default_city = city_key(CONFIG.get("default_city", "delhi"))
    default_ready = default_city in status["ready"]
    payload = {
        "status": "ok" if default_ready else "degraded",
        "version": VERSION,
        "default_city": default_city,
        "forecast_ready": default_ready,
        "profiles_ready": status["ready"],
        "profiles_missing": status["missing"],
    }
    return jsonify(payload), 200 if default_ready else 503


@app.route("/api/v1/health", methods=["GET"])
@app.route("/health", methods=["GET"])
def health():
    return _health()


@app.route("/api/v1/sites", methods=["GET"])
@app.route("/tariffs", methods=["GET"])
def sites():
    return jsonify(_sites_payload())


@app.route("/api/v1/roi-report", methods=["POST"])
@app.route("/roi-report", methods=["POST"])
def roi_report():
    if not request.is_json:
        return _error_response(415, "Content-Type must be application/json")
    try:
        body = request.get_json(silent=True)
    except Exception:
        body = None
    if body is None:
        return _error_response(400, "Request body is not valid JSON")

    clean, errors = validate_payload(body)
    if errors:
        return _error_response(422, "Validation failed", errors)

    try:
        result = _run_roi(clean)
    except FileNotFoundError as exc:
        log.warning("ROI request for %s but profile missing: %s", clean.get("city"), exc)
        return _error_response(
            503,
            f"No generation profile is available for '{clean.get('city')}' yet. "
            "Run stage1 -> stage2 -> stage4 for that city.",
        )
    except Exception:
        log.exception("ROI calculation failed for payload: %s", clean)
        return _error_response(500, "Internal ROI calculation error")
    return jsonify(result)


# ─────────────────────────────────────────────────────────────────────────────
# Root: JSON index or HTML dashboard
# ─────────────────────────────────────────────────────────────────────────────

def _wants_html() -> bool:
    accept = request.headers.get("Accept", "")
    if "text/html" not in accept:
        return False
    return "application/json" not in accept or accept.index("text/html") < accept.index("application/json")


@app.route("/", methods=["GET"])
def root():
    if not _wants_html():
        status = _profile_status()
        return jsonify({
            "service": "Solar ROI Prediction API",
            "version": VERSION,
            "docs": "GET / for the HTML dashboard; GET /api/v1/sites for inputs and tariff basis",
            "endpoints": {
                "GET  /api/v1/health": "Service and profile readiness",
                "GET  /api/v1/sites": "Configured sites, coordinates and tariff basis",
                "POST /api/v1/roi-report": "Validated ROI projection (JSON)",
                "GET  /": "HTML dashboard (Accept: text/html) or this JSON index",
            },
            "aliases": {
                "GET  /health": "/api/v1/health",
                "GET  /tariffs": "/api/v1/sites",
                "POST /roi-report": "/api/v1/roi-report",
            },
            "sites": list(CONFIG["sites"].keys()),
            "forecast_ready": city_key(CONFIG.get("default_city", "delhi")) in status["ready"],
        })

    site_options = "".join(
        f'<option value="{k}"{" selected" if k == CONFIG.get("default_city") else ""}>'
        f'{v.get("name", k.title())}</option>'
        for k, v in CONFIG["sites"].items()
    )
    default_kwp = float(CONFIG.get("default_system_kwp", 6.0))
    default_cost = int(round(default_kwp * 45_000))
    fin = CONFIG["finance"]
    html = _DASHBOARD_HTML.format(
        site_options=site_options,
        default_kwp=default_kwp,
        default_cost=default_cost,
        default_usage=450,
        default_om_per_kwp=fin["om_rs_per_kwp_year"],
        default_net_metering=fin["net_metering_pct"] * 100,
        default_escalation=fin["tariff_escalation"] * 100,
        default_discount=fin["discount_rate"] * 100,
        default_horizon=fin["horizon_years"],
        default_degradation=fin["degradation_rate_per_year"] * 100,
    )
    return app.response_class(html, status=200, mimetype="text/html")


_DASHBOARD_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Solar ROI Predictor</title>
<link rel="icon" href="data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 16 16'%3E%3Ccircle cx='8' cy='8' r='6' fill='%23e08e0b'/%3E%3C/svg%3E">
<style>
  :root {{ --ink:#1f2933; --muted:#5c6b7a; --line:#d9e2ec; --bg:#f5f8fb; --card:#fff;
          --brand:#0b6e4f; --accent:#e08e0b; --bad:#c0392b; }}
  * {{ box-sizing: border-box; }}
  body {{ font-family: system-ui, -apple-system, "Segoe UI", Roboto, Arial, sans-serif; margin:0;
          color:var(--ink); background:var(--bg); line-height:1.45; }}
  header {{ background:linear-gradient(120deg,#0b6e4f,#0a4f6f); color:#fff; padding:24px 20px; }}
  header h1 {{ margin:0 0 4px; font-size:1.55rem; }}
  header p {{ margin:0; opacity:.9; font-size:.92rem; max-width:820px; }}
  main {{ max-width:1080px; margin:0 auto; padding:20px; display:grid; gap:20px;
          grid-template-columns: minmax(300px, 380px) 1fr; align-items:start; }}
  @media (max-width: 860px) {{ main {{ grid-template-columns: 1fr; }} }}
  .card {{ background:var(--card); border:1px solid var(--line); border-radius:10px; padding:18px;
           box-shadow:0 1px 2px rgba(15,23,42,.04); }}
  h2 {{ font-size:1.05rem; margin:0 0 12px; }}
  label {{ display:block; font-size:.83rem; color:var(--muted); margin:10px 0 4px; font-weight:600; }}
  input, select {{ width:100%; padding:9px 10px; border:1px solid #bcccdc; border-radius:6px;
                   font-size:.95rem; background:#fff; color:var(--ink); }}
  input:focus, select:focus {{ outline:2px solid #8fd3bd; border-color:var(--brand); }}
  .grid2 {{ display:grid; grid-template-columns:1fr 1fr; gap:0 12px; }}
  details {{ margin-top:14px; border-top:1px dashed var(--line); padding-top:10px; }}
  summary {{ cursor:pointer; font-weight:600; color:var(--brand); font-size:.9rem; }}
  button {{ margin-top:16px; width:100%; padding:11px; border:0; border-radius:7px; background:var(--brand);
            color:#fff; font-size:1rem; font-weight:600; cursor:pointer; }}
  button:disabled {{ opacity:.6; cursor:wait; }}
  .hint {{ font-size:.78rem; color:var(--muted); margin-top:6px; }}
  .error {{ background:#fdecea; border:1px solid #f5b7b1; color:#922b21; border-radius:7px; padding:10px 12px;
            font-size:.88rem; margin-top:12px; white-space:pre-line; display:none; }}
  .placeholder {{ color:var(--muted); font-size:.92rem; }}
  .kpis {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(150px,1fr)); gap:12px; }}
  .kpi {{ background:#f8fafc; border:1px solid var(--line); border-radius:8px; padding:12px; }}
  .kpi .label {{ font-size:.76rem; color:var(--muted); text-transform:uppercase; letter-spacing:.03em; }}
  .kpi .value {{ font-size:1.25rem; font-weight:700; margin-top:2px; }}
  .kpi.good .value {{ color:var(--brand); }}
  .kpi.warn .value {{ color:var(--accent); }}
  table {{ width:100%; border-collapse:collapse; font-size:.86rem; }}
  th, td {{ text-align:left; padding:6px 8px; border-bottom:1px solid var(--line); }}
  th {{ color:var(--muted); font-weight:600; }}
  td.num, th.num {{ text-align:right; font-variant-numeric:tabular-nums; }}
  .charts {{ display:grid; gap:16px; margin-top:16px; }}
  .chart-title {{ font-size:.85rem; font-weight:600; color:var(--muted); margin-bottom:6px; }}
  svg {{ width:100%; height:auto; display:block; }}
  .foot {{ font-size:.78rem; color:var(--muted); margin-top:14px; }}
  .pill {{ display:inline-block; font-size:.72rem; padding:2px 8px; border-radius:999px; background:#e6f4ef;
           color:#0b6e4f; font-weight:600; margin-left:6px; }}
</style>
</head>
<body>
<header>
  <h1>Solar ROI Predictor</h1>
  <p>Rooftop PV generation from NASA POWER weather + pvlib, state slab tariffs, PM Surya Ghar subsidy and
     a monthly cash-flow model. Estimates only &mdash; verify tariffs and site conditions before investing.</p>
</header>
<main>
  <section class="card">
    <h2>Your rooftop system</h2>
    <form id="roi-form" novalidate>
      <label for="city">City</label>
      <select id="city" name="city">{site_options}</select>

      <div class="grid2">
        <div>
          <label for="system_kwp">System size (kWp)</label>
          <input id="system_kwp" name="system_kwp" type="number" min="0.1" max="100" step="0.1" value="{default_kwp}" required>
        </div>
        <div>
          <label for="install_cost_rs">Install cost (Rs)</label>
          <input id="install_cost_rs" name="install_cost_rs" type="number" min="1000" step="1000" value="{default_cost}" required>
        </div>
      </div>
      <div class="hint">Install cost is auto-filled at Rs 45,000/kWp until you edit it.</div>

      <label for="monthly_usage_kwh">Average monthly electricity use (kWh)</label>
      <input id="monthly_usage_kwh" name="monthly_usage_kwh" type="number" min="0" step="1" value="{default_usage}" required>

      <details>
        <summary>Advanced assumptions</summary>
        <div class="grid2">
          <div>
            <label for="net_metering_pct">Net metering credit (%)</label>
            <input id="net_metering_pct" type="number" min="0" max="100" step="1" value="{default_net_metering}">
          </div>
          <div>
            <label for="tariff_escalation">Tariff escalation (%/yr)</label>
            <input id="tariff_escalation" type="number" min="0" max="25" step="0.5" value="{default_escalation}">
          </div>
          <div>
            <label for="discount_rate">Discount rate (%/yr)</label>
            <input id="discount_rate" type="number" min="0" max="30" step="0.5" value="{default_discount}">
          </div>
          <div>
            <label for="horizon_years">Horizon (years, 1-30)</label>
            <input id="horizon_years" type="number" min="1" max="30" step="1" value="{default_horizon}">
          </div>
          <div>
            <label for="degradation_rate_pct">Panel degradation (%/yr)</label>
            <input id="degradation_rate_pct" type="number" min="0" max="5" step="0.1" value="{default_degradation}">
          </div>
          <div>
            <label for="annual_om_rs">Annual O&amp;M (Rs)</label>
            <input id="annual_om_rs" type="number" min="0" step="100" value="">
          </div>
        </div>
        <div class="hint">Leave annual O&amp;M blank to use Rs {default_om_per_kwp} per kWp per year from config.</div>
      </details>

      <button type="submit" id="submit-btn">Calculate ROI</button>
      <div class="error" id="form-error" role="alert"></div>
    </form>
  </section>

  <section class="card" id="results-card">
    <h2>Results <span class="pill" id="site-pill" style="display:none"></span></h2>
    <div id="placeholder" class="placeholder">Enter your system details and press <strong>Calculate ROI</strong>.</div>
    <div id="results" style="display:none">
      <div class="kpis" id="kpis"></div>
      <div class="charts">
        <div>
          <div class="chart-title">Cumulative net cash flow (Rs) &mdash; where the curve crosses zero is payback</div>
          <div id="cashflow-chart"></div>
        </div>
        <div>
          <div class="chart-title">Year-1 monthly generation (kWh)</div>
          <div id="generation-chart"></div>
        </div>
      </div>
      <div style="margin-top:16px">
        <div class="chart-title">Year-by-year summary</div>
        <div style="overflow-x:auto">
          <table id="annual-table">
            <thead><tr><th>Year</th><th class="num">Generation kWh</th><th class="num">Self-used kWh</th>
              <th class="num">Exported kWh</th><th class="num">Bill savings Rs</th><th class="num">Export credit Rs</th>
              <th class="num">O&amp;M + replacement Rs</th><th class="num">Net Rs</th></tr></thead>
            <tbody></tbody>
          </table>
        </div>
      </div>
      <div class="foot" id="assumptions"></div>
    </div>
  </section>
</main>

<script>
(function () {{
  const form = document.getElementById("roi-form");
  const btn = document.getElementById("submit-btn");
  const errBox = document.getElementById("form-error");
  const placeholder = document.getElementById("placeholder");
  const results = document.getElementById("results");
  const kwpInput = document.getElementById("system_kwp");
  const costInput = document.getElementById("install_cost_rs");
  const COST_PER_KWP = 45000;
  let costTouched = false;

  costInput.addEventListener("input", function () {{ costTouched = true; }});
  kwpInput.addEventListener("input", function () {{
    const kwp = parseFloat(kwpInput.value);
    if (!costTouched && isFinite(kwp) && kwp > 0) {{
      costInput.value = Math.round(kwp * COST_PER_KWP);
    }}
  }});

  function num(id) {{
    const v = document.getElementById(id).value.trim();
    return v === "" ? null : Number(v);
  }}
  function fmt(n, digits) {{
    if (n === null || n === undefined || !isFinite(n)) return "n/a";
    return Number(n).toLocaleString("en-IN", {{ maximumFractionDigits: digits === undefined ? 0 : digits,
                                               minimumFractionDigits: digits === undefined ? 0 : digits }});
  }}
  function el(tag, cls, text) {{
    const e = document.createElement(tag);
    if (cls) e.className = cls;
    if (text !== undefined) e.textContent = text;
    return e;
  }}
  function showError(msg) {{
    errBox.textContent = msg;
    errBox.style.display = "block";
  }}
  function clearError() {{ errBox.style.display = "none"; errBox.textContent = ""; }}

  function svgLineChart(points, opts) {{
    const W = 720, H = 220, P = {{ l: 62, r: 16, t: 14, b: 30 }};
    const xs = points.map(p => p.x), ys = points.map(p => p.y);
    const xmin = Math.min.apply(null, xs), xmax = Math.max.apply(null, xs);
    let ymin = Math.min.apply(null, ys), ymax = Math.max.apply(null, ys);
    if (opts.includeZero) {{ ymin = Math.min(ymin, 0); ymax = Math.max(ymax, 0); }}
    if (ymin === ymax) {{ ymax = ymin + 1; }}
    const pad = (ymax - ymin) * 0.08; ymin -= pad; ymax += pad;
    const sx = x => P.l + (x - xmin) / Math.max(xmax - xmin, 1) * (W - P.l - P.r);
    const sy = y => P.t + (1 - (y - ymin) / (ymax - ymin)) * (H - P.t - P.b);
    const ns = "http://www.w3.org/2000/svg";
    const svg = document.createElementNS(ns, "svg");
    svg.setAttribute("viewBox", "0 0 " + W + " " + H);
    svg.setAttribute("role", "img");
    svg.setAttribute("aria-label", opts.label || "chart");
    function add(tag, attrs, text) {{
      const e = document.createElementNS(ns, tag);
      for (const k in attrs) e.setAttribute(k, attrs[k]);
      if (text !== undefined) e.textContent = text;
      svg.appendChild(e);
      return e;
    }}
    for (let i = 0; i <= 4; i++) {{
      const yv = ymin + (ymax - ymin) * i / 4, y = sy(yv);
      add("line", {{ x1: P.l, x2: W - P.r, y1: y, y2: y, stroke: "#e5edf4", "stroke-width": 1 }});
      add("text", {{ x: P.l - 6, y: y + 4, "text-anchor": "end", "font-size": 10, fill: "#5c6b7a" }},
          opts.fmtY ? opts.fmtY(yv) : Math.round(yv).toLocaleString("en-IN"));
    }}
    if (opts.zeroLine && ymin < 0 && ymax > 0) {{
      const y0 = sy(0);
      add("line", {{ x1: P.l, x2: W - P.r, y1: y0, y2: y0, stroke: "#94a3b8", "stroke-width": 1.2, "stroke-dasharray": "4 3" }});
    }}
    if (opts.markerX !== undefined && opts.markerX !== null) {{
      const mx = sx(opts.markerX);
      add("line", {{ x1: mx, x2: mx, y1: P.t, y2: H - P.b, stroke: "#e08e0b", "stroke-width": 2 }});
      add("text", {{ x: Math.min(mx + 5, W - 110), y: P.t + 12, "font-size": 10, fill: "#b45309", "font-weight": 600 }},
          opts.markerLabel || "");
    }}
    const d = points.map((p, i) => (i ? "L" : "M") + sx(p.x).toFixed(1) + " " + sy(p.y).toFixed(1)).join(" ");
    add("path", {{ d: d, fill: "none", stroke: opts.color || "#0b6e4f", "stroke-width": 2.2,
                   "stroke-linejoin": "round", "stroke-linecap": "round" }});
    const ticks = Math.min(6, points.length);
    for (let i = 0; i < ticks; i++) {{
      const p = points[Math.round(i * (points.length - 1) / Math.max(ticks - 1, 1))];
      add("text", {{ x: sx(p.x), y: H - 10, "text-anchor": "middle", "font-size": 10, fill: "#5c6b7a" }},
          opts.fmtX ? opts.fmtX(p.x) : p.x);
    }}
    if (opts.pointX !== undefined) {{
      const p = points[opts.pointX];
      if (p) add("circle", {{ cx: sx(p.x), cy: sy(p.y), r: 4, fill: opts.color || "#0b6e4f" }});
    }}
    return svg;
  }}

  function svgBarChart(values, labels, opts) {{
    const W = 720, H = 190, P = {{ l: 48, r: 10, t: 12, b: 26 }};
    const ns = "http://www.w3.org/2000/svg";
    const svg = document.createElementNS(ns, "svg");
    svg.setAttribute("viewBox", "0 0 " + W + " " + H);
    svg.setAttribute("role", "img");
    svg.setAttribute("aria-label", opts.label || "chart");
    const max = Math.max.apply(null, values) * 1.08 || 1;
    const bw = (W - P.l - P.r) / values.length;
    for (let i = 0; i <= 3; i++) {{
      const yv = max * i / 3, y = P.t + (1 - yv / max) * (H - P.t - P.b);
      const line = document.createElementNS(ns, "line");
      line.setAttribute("x1", P.l); line.setAttribute("x2", W - P.r);
      line.setAttribute("y1", y); line.setAttribute("y2", y);
      line.setAttribute("stroke", "#e5edf4");
      svg.appendChild(line);
      const t = document.createElementNS(ns, "text");
      t.setAttribute("x", P.l - 6); t.setAttribute("y", y + 4);
      t.setAttribute("text-anchor", "end"); t.setAttribute("font-size", 10); t.setAttribute("fill", "#5c6b7a");
      t.textContent = Math.round(yv).toLocaleString("en-IN");
      svg.appendChild(t);
    }}
    values.forEach((v, i) => {{
      const h = (v / max) * (H - P.t - P.b);
      const x = P.l + i * bw + bw * 0.16;
      const r = document.createElementNS(ns, "rect");
      r.setAttribute("x", x); r.setAttribute("y", H - P.b - h);
      r.setAttribute("width", bw * 0.68); r.setAttribute("height", Math.max(h, 0));
      r.setAttribute("rx", 2); r.setAttribute("fill", opts.color || "#2b7bba");
      svg.appendChild(r);
      const t = document.createElementNS(ns, "text");
      t.setAttribute("x", P.l + (i + 0.5) * bw); t.setAttribute("y", H - 8);
      t.setAttribute("text-anchor", "middle"); t.setAttribute("font-size", 10); t.setAttribute("fill", "#5c6b7a");
      t.textContent = labels[i];
      svg.appendChild(t);
    }});
    return svg;
  }}

  function kpi(label, value, cls) {{
    const box = el("div", "kpi" + (cls ? " " + cls : ""));
    box.appendChild(el("div", "label", label));
    box.appendChild(el("div", "value", value));
    return box;
  }}

  function render(data) {{
    const res = data.result, sub = data.subsidy, inp = data.input, site = inp.site;
    const kpis = document.getElementById("kpis");
    kpis.textContent = "";
    kpis.appendChild(kpi("Payback", res.payback_readable, res.payback_month ? "warn" : ""));
    kpis.appendChild(kpi("Net profit (" + res.horizon_years + " yr)", "Rs " + fmt(res.net_profit_horizon_rs), res.net_profit_horizon_rs > 0 ? "good" : ""));
    kpis.appendChild(kpi("NPV @ " + fmt(inp.discount_rate * 100, 1) + "%", "Rs " + fmt(res.npv_rs), res.npv_rs > 0 ? "good" : ""));
    kpis.appendChild(kpi("Annual IRR", res.irr_annual_pct === null ? "n/a" : fmt(res.irr_annual_pct, 1) + "%", res.irr_annual_pct !== null && res.irr_annual_pct > 0 ? "good" : ""));
    kpis.appendChild(kpi("PM Surya Ghar subsidy", "Rs " + fmt(sub.pm_surya_ghar_rs), "good"));
    kpis.appendChild(kpi("Net investment", "Rs " + fmt(sub.net_investment_rs)));
    kpis.appendChild(kpi("Generation (" + res.horizon_years + " yr)", fmt(res.total_kwh) + " kWh"));
    kpis.appendChild(kpi("Year-1 specific yield", fmt(res.specific_yield_kwh_per_kwp) + " kWh/kWp"));
    kpis.appendChild(kpi("Self-used / exported", fmt(res.self_consumed_kwh) + " / " + fmt(res.exported_kwh) + " kWh"));
    kpis.appendChild(kpi("CO2 avoided", fmt(res.co2_saved_tonnes, 1) + " t"));

    const cf = data.monthly_cashflow;
    const netCost = sub.net_investment_rs;
    const cfPoints = [{{ x: 0, y: -netCost }}].concat(cf.map(r => ({{ x: r.month_idx, y: r.cumulative_rs - netCost }})));
    const cfBox = document.getElementById("cashflow-chart");
    cfBox.textContent = "";
    cfBox.appendChild(svgLineChart(cfPoints, {{
      includeZero: true, zeroLine: true, color: "#0b6e4f", pointX: cfPoints.length - 1,
      markerX: res.payback_month, markerLabel: res.payback_month ? "payback" : "",
      fmtX: x => x === 0 ? "0" : (x % 12 === 0 ? "Yr " + (x / 12) : "M" + x),
      fmtY: y => (y < 0 ? "-" : "") + Math.round(Math.abs(y) / 1000) + "k",
      label: "Cumulative net cash flow in rupees"
    }}));

    const yr1 = cf.filter(r => r.year === 1).sort((a, b) => a.month - b.month);
    const months = ["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"];
    const genBox = document.getElementById("generation-chart");
    genBox.textContent = "";
    genBox.appendChild(svgBarChart(yr1.map(r => r.kwh_generated), months,
      {{ color: "#2b7bba", label: "Year-1 monthly generation in kWh" }}));

    const byYear = new Map();
    cf.forEach(r => {{
      let y = byYear.get(r.year);
      if (!y) {{ y = {{ gen: 0, self: 0, exp: 0, save: 0, credit: 0, cost: 0, net: 0 }}; byYear.set(r.year, y); }}
      y.gen += r.kwh_generated; y.self += r.self_consumed_kwh; y.exp += r.exported_kwh;
      y.save += r.grid_savings_rs; y.credit += r.export_credit_rs;
      y.cost += r.om_cost_rs + r.replacement_cost_rs; y.net += r.net_monthly_rs;
    }});
    const tbody = document.querySelector("#annual-table tbody");
    tbody.textContent = "";
    Array.from(byYear.keys()).sort((a, b) => a - b).forEach(year => {{
      const y = byYear.get(year), tr = document.createElement("tr");
      [["Year " + year, false], [fmt(y.gen), true], [fmt(y.self), true], [fmt(y.exp), true],
       [fmt(y.save), true], [fmt(y.credit), true], [fmt(y.cost), true], [fmt(y.net), true]].forEach(([v, isNum]) => {{
        const td = el("td", isNum ? "num" : "", v); tr.appendChild(td);
      }});
      tbody.appendChild(tr);
    }});

    const pill = document.getElementById("site-pill");
    pill.textContent = site.name + (site.discom ? " - " + site.discom : "");
    pill.style.display = "inline-block";
    document.getElementById("assumptions").textContent =
      "Tariff basis: " + (res.tariff_basis.effective_from || "n/a") + " - " + (res.tariff_basis.source || "") + ". " +
      (inp.horizon_years + " year horizon, " + fmt(inp.tariff_escalation * 100, 1) + "% tariff escalation, " +
       fmt(inp.discount_rate * 100, 1) + "% discount rate, " + fmt(inp.degradation_rate * 100, 1) +
       "%/yr degradation, exports credited at " + fmt(inp.net_metering_pct * 100, 0) + "% of blended tariff. " +
       "PM Surya Ghar subsidy Rs " + fmt(sub.pm_surya_ghar_rs) + ". Estimates only - verify before investing.");
    placeholder.style.display = "none";
    results.style.display = "block";
  }}

  form.addEventListener("submit", async function (ev) {{
    ev.preventDefault();
    clearError();
    const payload = {{
      city: document.getElementById("city").value,
      system_kwp: num("system_kwp"),
      install_cost_rs: num("install_cost_rs"),
      monthly_usage_kwh: num("monthly_usage_kwh"),
    }};
    const nm = num("net_metering_pct"); if (nm !== null) payload.net_metering_pct = nm / 100;
    const te = num("tariff_escalation"); if (te !== null) payload.tariff_escalation = te / 100;
    const dr = num("discount_rate"); if (dr !== null) payload.discount_rate = dr / 100;
    const hz = num("horizon_years"); if (hz !== null) payload.horizon_years = hz;
    const dg = num("degradation_rate_pct"); if (dg !== null) payload.degradation_rate = dg / 100;
    const om = num("annual_om_rs"); if (om !== null) payload.annual_om_rs = om;

    btn.disabled = true; btn.textContent = "Calculating...";
    try {{
      const resp = await fetch("/api/v1/roi-report", {{
        method: "POST", headers: {{ "Content-Type": "application/json" }}, body: JSON.stringify(payload)
      }});
      const data = await resp.json();
      if (!resp.ok) {{
        if (data.fields && data.fields.length) {{
          showError(data.fields.map(f => "- " + f.field + ": " + f.message).join("\\n"));
        }} else {{
          showError(data.error || ("Request failed with status " + resp.status));
        }}
        return;
      }}
      render(data);
    }} catch (err) {{
      showError("Could not reach the API: " + err.message);
    }} finally {{
      btn.disabled = false; btn.textContent = "Calculate ROI";
    }}
  }});
}})();
</script>
</body>
</html>
"""


if __name__ == "__main__":
    host = os.environ.get("SOLAR_API_HOST", "127.0.0.1")
    port = int(os.environ.get("SOLAR_API_PORT", CONFIG.get("api_port", 5001)))
    print("=== Solar ROI Prediction API ===")
    status = _profile_status()
    print(f"Profiles ready: {', '.join(status['ready']) or 'none'}")
    if status["missing"]:
        print(f"Profiles missing: {', '.join(status['missing'])}")
    log.info("Starting Solar ROI API on http://%s:%d", host, port)
    app.run(host=host, port=port, debug=False)
