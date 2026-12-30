<div align="center">

# Solar ROI Predictor

**Rooftop solar economics for 12 Indian cities — physics-based generation, slab tariffs, per-site export rates and a 25-year monthly cash-flow model.**

[![Python](https://img.shields.io/badge/Python-3.11-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://python.org)
[![pvlib](https://img.shields.io/badge/pvlib-Physics%20Engine-F7931E?style=for-the-badge)](https://pvlib-python.readthedocs.io)
[![Flask](https://img.shields.io/badge/Flask-REST%20API-000000?style=for-the-badge&logo=flask&logoColor=white)](https://flask.palletsprojects.com)
[![License: MIT](https://img.shields.io/badge/License-MIT-8B5CF6?style=for-the-badge)](LICENSE)

[Product spec](docs/PRD.md) · [API spec](docs/openapi.yaml) · [Postman collection](docs/solar_roi.postman_collection.json) · [Security policy](SECURITY.md)

</div>

> [!WARNING]
> **Disclaimer:** This is an educational planning model built from satellite weather data,
> physics-based PV simulation and indicative DISCOM tariff schedules. It is not investment,
> tax or engineering advice. Verify tariffs and export rates against your latest electricity
> bill and get a site survey before buying a system.

## Headline result — New Delhi, 6 kWp

Assumptions: Rs 2,70,000 installed cost, 450 kWh/month usage, residential load profile,
Delhi's Rs 5.50/kWh base export rate, 25-year horizon, 5% tariff escalation and 7% discount rate.

| Payback | Annual IRR | 25-year NPV | 25-year net profit |
|:---:|:---:|:---:|:---:|
| **3 years 10 months** | **32.11%** | **Rs 5,54,394** | **Rs 15,76,783** |

## Table of Contents

- [The Problem](#the-problem)
- [How It Works](#how-it-works)
- [Results](#results)
  - [New Delhi — 6 kWp](#new-delhi--6-kwp)
  - [All 12 cities](#all-12-cities--same-6-kwp--rs-270000--450-kwh-defaults)
- [Tech Stack](#tech-stack)
- [Getting Started](#getting-started)
- [Running the Pipeline](#running-the-pipeline)
  - [Start the API & Dashboard](#start-the-api--dashboard)
- [API Reference](#api-reference)
  - [Example](#example)
  - [Request validation](#request-validation)
- [Financial Model Defaults](#financial-model-defaults)
- [Testing](#testing)
- [Project Structure](#project-structure)
- [Known Limitations](#known-limitations)
- [License](#license)
- [Author](#author)

---

## The Problem

Solar quotes usually hide the number that matters: **when do I break even, and how much do I actually keep?**
Generic calculators get this wrong because they ignore location, tariff slabs, export rules, load shape and real costs:

| Blind spot | Why it matters |
|---|---|
| **Location** | Delhi, Mumbai and Chennai get different irradiance, temperatures and monsoon seasons. A national-average yield is not your roof's yield. |
| **Slab tariffs** | Indian domestic tariffs are progressive, vary by DISCOM and change every financial year. Telangana and Tamil Nadu even switch slabs based on total monthly usage. |
| **Export rules** | Surplus export is settled at state-specific Rs/kWh rates (APPC, generic rooftop tariffs or buy-back rates), often far below the retail slab. Each of the 12 cities carries its own base/low/high export band and source. |
| **Losses** | Soiling, mismatch, wiring, connections, light-induced degradation, nameplate tolerance, availability and daytime shading all reduce delivered AC energy. |
| **Degradation & replacement** | Panels lose about 0.5% output per year, and the inverter usually needs replacing around year 12. |
| **Subsidy formula** | PM Surya Ghar Muft Bijli Yojana pays a capped central subsidy depending on system size; state top-ups are configurable per site and default to zero until verified. |

This project estimates the cash flow month by month for **12 Indian cities** using real hourly weather
and pvlib physics, with a sensitivity tornado and per-city export-rate bands.

---

## How It Works

```text
NASA POWER hourly weather (2016-2025, UTC)
                  |
   pvlib ModelChain: CEC module + auto-selected CEC inverter
   SAPM cell temperature, physical AOI, 11% PVWatts losses, horizon shading
                  |
   Per-site 10-year generation profile (monthly climatology, P50/P90,
   representative-year hourly shape per kWp)
                  |
   25-year monthly financial model: slab tariffs, PM Surya Ghar + state
   subsidy, hourly self-consumption against a load profile, per-site
   Rs/kWh export credit, degradation, O&M, inverter replacement
                  |
   payback, NPV, IRR, CO2 offset + export-rate scenarios + NPV tornado
```

1. **Weather** — Hourly GHI, DNI, DHI, 2 m temperature and 10 m wind speed come from the
   [NASA POWER](https://power.larc.nasa.gov/) API in UTC for 2016–2025 (87,672 hours including
   leap days). Completeness must be at least 99%.

2. **PV physics** — Each site is simulated with its own latitude, longitude, altitude, timezone
   and tilt (fixed south-facing, tilt ≈ latitude). The reference system is 20 × Canadian Solar
   CS6X-300M modules (10 per string, 2 strings, 6.0006 kWp DC) with an automatically selected
   CEC inverter sized for a DC/AC ratio near 1.2. Losses are applied with pvlib's PVWatts loss
   model (11.0% total: soiling 2.5, mismatch 2.0, wiring 2.0, connections 0.5, LID 1.5,
   nameplate 1.0, availability 1.5). A uniform 5° horizon ring is applied as beam-only shading.

3. **Generation profile** — Only complete local calendar years count (10 years: 2016–2025).
   The pipeline builds a per-site monthly generation profile per kWp, P50 and P90 annual yields,
   and a representative-year hourly profile normalised to 1 kWp.

4. **Finance** — The monthly model runs over a 25-year horizon (default):
   - **Generation:** monthly profile scaled by system size (or re-simulated in pvlib with
     `exact_sizing` and an auto-selected inverter) and degraded 0.5%/year.
   - **Tariffs & subsidy:** site-specific slab schedule escalated 5%/year, PM Surya Ghar subsidy
     plus configured/overridden state top-up.
   - **Self-consumption & export:** hourly generation matched against a named or custom 24-hour
     load shape and an optional Jan–Dec monthly usage profile; exports credited at
     `exported kWh × effective site Rs/kWh export rate`.
   - **Costs:** O&M at ₹750/kWp/year escalating 5%/year, and a one-off inverter replacement in
     year 12 at ₹8,000/kWp.
   - **Outputs:** payback, discounted payback, NPV, IRR, total generation, CO2 offset, low/base/high
     export-rate scenarios and a ranked one-at-a-time NPV tornado.

---

## Results

All figures below come from the regenerated pipeline (NASA POWER 2016–2025, pvlib 0.12, 11% losses).

**Defaults:** 6 kWp · Rs 2,70,000 installed cost · 450 kWh/month usage · residential load profile ·
25-year horizon · 5% tariff escalation · 7% discount rate · full configured site export rate
(`net_metering_pct = 1.0`) · zero state top-up.

### New Delhi — 6 kWp

| Metric | Value |
|---|---:|
| Specific yield (10-year mean) | 1,327 kWh/kWp/year |
| P50 / P90 annual yield | 1,334 / 1,367 kWh/kWp |
| Year 1 generation | 7,961 kWh |
| Year 10 generation | 7,610 kWh |
| Year 25 generation | 7,058 kWh |
| 25-year generation | 1,87,523 kWh |
| Site export credit rate | Rs 5.50/kWh base (low Rs 4.50, high Rs 5.92) |
| PM Surya Ghar subsidy | Rs 1,05,000 |
| State subsidy | Rs 0 (configurable/overridable) |
| Net investment after subsidy | Rs 1,65,000 |
| **Payback period** | **3 years 10 months** |
| Discounted payback | 4.42 years |
| **25-year net profit** | **Rs 15,76,783** |
| **NPV at 7%** | **Rs 5,54,394** |
| **Annual IRR** | **32.11%** |
| Self-consumed / exported | 46,582 / 1,40,940 kWh |
| CO2 offset (25 years) | 153.8 tonnes |

**Export-rate sensitivity for Delhi**

| Case | Export rate (Rs/kWh) | Payback | NPV at 7% | Annual IRR |
|---|---:|---|---:|---:|
| Low | 4.50 | 4 years 5 months | Rs 4,44,358 | 27.34% |
| Base | 5.50 | 3 years 10 months | Rs 5,54,394 | 32.11% |
| High | 5.92 | 3 years 7 months | Rs 6,00,609 | 34.14% |

<p align="center">
  <img src="plots/delhi_forecast.png" alt="Delhi 10-year generation profile" width="49%">
  <img src="plots/roi_analysis.png" alt="ROI analysis" width="49%">
</p>

### All 12 cities — same 6 kWp / Rs 2,70,000 / 450 kWh defaults

| City | Specific yield (kWh/kWp/yr) | P50 (kWh/kWp/yr) | Base export rate (Rs/kWh) | Payback | IRR | NPV at 7% |
|---|---:|---:|---:|---|---:|---:|
| Delhi | 1,327 | 1,334 | 5.50 | 3 years 10 months | 32.11% | Rs 5,54,394 |
| Mumbai | 1,380 | 1,383 | 2.82 | 4 years 10 months | 25.27% | Rs 3,96,290 |
| Bengaluru | 1,387 | 1,400 | 2.58 | 6 years 3 months | 18.70% | Rs 2,42,245 |
| Hyderabad | 1,347 | 1,341 | 2.57 | 5 years 2 months | 23.40% | Rs 3,53,374 |
| Chennai | 1,337 | 1,327 | 2.25 | 5 years 3 months | 22.82% | Rs 3,37,881 |
| Kolkata | 1,211 | 1,227 | 2.75 | 5 years 5 months | 22.12% | Rs 3,23,013 |
| Pune | 1,333 | 1,348 | 2.82 | 3 years 6 months | 35.61% | Rs 6,37,667 |
| Ahmedabad | 1,503 | 1,491 | 2.25 | 5 years 2 months | 23.19% | Rs 3,47,131 |
| Jaipur | 1,501 | 1,501 | 3.26 | 4 years 5 months | 27.35% | Rs 4,44,104 |
| Lucknow | 1,292 | 1,290 | 2.00 | 7 years 3 months | 15.59% | Rs 1,72,589 |
| Chandigarh | 1,554 | 1,565 | 3.61 | 4 years 9 months | 25.33% | Rs 3,98,731 |
| Bhopal | 1,422 | 1,417 | 2.14 | 6 years 2 months | 19.08% | Rs 2,51,557 |

> [!NOTE]
> Yields differ because weather, latitude and tilt differ. Payback and IRR differences are driven
> mostly by state tariff schedules and each city's configured export credit rate: high-tariff
> states (e.g. Pune) still show short paybacks, while low export-rate states (e.g. Lucknow,
> Chennai, Kolkata) are much more sensitive to the low end of their export band.
>
> Several export rates are explicitly marked indicative/secondary-source in `config/config.json`
> — especially Chennai, Kolkata, Hyderabad, Bhopal, Gujarat and Uttar Pradesh. Re-verify the
> current DISCOM order before relying on these numbers.

---

## Tech Stack

| Layer | Tool |
|---|---|
| Weather data | NASA POWER API |
| PV physics | pvlib-python (CEC module/inverter databases, SAPM temperature, PVWatts losses) |
| API | Flask |
| Data | pandas + numpy |
| Exports | openpyxl (multi-sheet Excel) + csv |
| Visualisation | matplotlib (pipeline) + inline SVG (dashboard) |
| Tests | pytest |

---

## Getting Started

Requires **Python 3.11+** (tested on 3.11 in CI).

```bash
git clone https://github.com/PranjalSingh25/Solar-Power-Forecasting-Prediction
cd Solar-Power-Forecasting-Prediction

python -m venv venv
source venv/bin/activate          # macOS / Linux
# venv\Scripts\activate           # Windows

pip install -r requirements.txt
```

`config/config.json` is the single source of truth for cities, coordinates, tilted orientation,
tariff slabs, per-site export credit bands, state subsidy blocks, load profiles, system losses,
forecast horizon and finance defaults.

---

## Running the Pipeline

```bash
# 1. Fetch 2016-2025 hourly weather from NASA POWER for every configured city
python stage1_fetch_weather.py --city all
# -> data/raw/<city>_hourly.csv (UTC) + data/raw/<city>_meta.json

# 2. Simulate hourly AC power for every city
python stage2_simulate_pv.py --city all
# -> data/processed/<city>_hourly.csv + <city>_sim_meta.json

# 3. Build per-site 10-year generation profiles (monthly climatology, P50/P90, representative year)
python stage4_forecast_10yr.py --city all
# -> data/processed/sites/<city>.json, <city>_hourly_1kwp.csv.gz, plots/<city>_forecast.png

# 4. Run the financial model + ROI report for one system
python stage56_financial_roi.py --city delhi --kwp 6 --install-cost 270000 --monthly-usage 450
# -> data/processed/roi_analysis.csv, plots/roi_analysis.png
```

`--city` accepts any key from `config/config.json` (`delhi`, `mumbai`, `bangalore`, `hyderabad`,
`chennai`, `kolkata`, `pune`, `ahmedabad`, `jaipur`, `lucknow`, `chandigarh`, `bhopal`) or `all`.
Stage 1 takes a few minutes for all 12 cities; later runs reuse complete cached files unless
`--force` is passed.

### CLI options

| Area | Flags |
|---|---|
| System & usage | `--city`, `--kwp`, `--install-cost`, `--monthly-usage`, `--monthly-profile` (12 Jan–Dec kWh values), `--load-profile` |
| Export & subsidy | `--export-rate`, `--state-subsidy`, `--net-metering-pct` |
| Finance assumptions | `--tariff-escalation`, `--discount-rate`, `--horizon-years`, `--degradation-rate`, `--annual-om`, `--om-escalation` |
| Inverter | `--inverter-replacement-year`, `--inverter-replacement-cost`, `--no-inverter-replacement` |
| Sizing & output | `--exact-sizing`, `--export-csv [path]`, `--export-xlsx [path]`, `--no-plot` |

Run `python stage56_financial_roi.py --help` for exact defaults and descriptions.

> [!TIP]
> `--exact-sizing` (API: `"exact_sizing": true`) re-runs pvlib for the requested kWp instead of
> linearly scaling the reference profile: modules are rebuilt with whole-module rounding, the
> inverter is auto-selected, and the resulting profile is cached under
> `data/processed/sites/_resimulated/<city>_<kwp>kwp/`. It needs Stage 1 raw weather and returns
> `503` with guidance when unavailable; the default path works from the reference profile alone.

If a city has no profile yet, `POST /api/v1/roi-report` returns `503` with a message telling you
to run stages 1 → 2 → 4 for that city.

### Start the API & Dashboard

```bash
python app.py
# Dashboard + API at http://127.0.0.1:5001
```

Open `http://127.0.0.1:5001` in a browser for the interactive dashboard:

- City selector with a live export-rate hint
- System size, install cost, monthly usage and load profile
- Optional monthly usage profile and export-rate/state-subsidy overrides
- Exact-sizing toggle and advanced finance assumptions
- KPI cards, SVG charts (cash flow, monthly generation, export sensitivity, NPV tornado)
- Annual and export-scenario tables
- CSV/Excel download buttons and a 2–6 system comparison table

Requests with `Accept: application/json` (curl, requests, Postman) to `/` get a JSON index instead.

![Solar ROI dashboard](docs/dashboard.png)

---

## API Reference

Full contract: [docs/openapi.yaml](docs/openapi.yaml).
Import [docs/solar_roi.postman_collection.json](docs/solar_roi.postman_collection.json) into Postman
for ready-made requests.

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/api/v1/health` | Service status and which city profiles are ready |
| `GET` | `/api/v1/sites` | 12 configured sites, coordinates, DISCOM tariff basis, export credit bands, state subsidy blocks, subsidy slabs, load profiles and finance defaults |
| `POST` | `/api/v1/roi-report` | Validated monthly ROI projection (JSON) with export scenarios and NPV tornado |
| `POST` | `/api/v1/compare` | Compare 2–6 systems side by side; returns rows plus best NPV/IRR/payback/net profit |
| `POST` | `/api/v1/roi-export?format=csv\|xlsx` | Download the monthly cash flow as CSV or a multi-sheet Excel report |
| `GET` | `/` | HTML dashboard (browser) or JSON index (API clients) |

**Legacy aliases:** `GET /health`, `GET /tariffs`, `POST /roi-report`.

### Example

```bash
curl -X POST http://127.0.0.1:5001/api/v1/roi-report \
  -H "Content-Type: application/json" \
  -d '{
    "system_kwp": 6.0,
    "install_cost_rs": 270000,
    "monthly_usage_kwh": 450,
    "city": "delhi"
  }'
```

<details>
<summary><strong>Show abridged response</strong> — <code>monthly_cashflow</code> has 300 rows by default</summary>

```json
{
  "input": {
    "system_kwp": 6.0,
    "install_cost_rs": 270000.0,
    "city": "delhi",
    "monthly_usage_kwh": 450.0,
    "load_profile": "residential",
    "net_metering_pct": 1.0,
    "export_rate_rs_per_kwh": 5.5,
    "state_subsidy_rs": 0.0,
    "tariff_escalation": 0.05,
    "discount_rate": 0.07,
    "horizon_years": 25,
    "degradation_rate": 0.005,
    "annual_om_rs": 4500.0,
    "om_escalation": 0.05,
    "inverter_replacement_year": 12,
    "inverter_replacement_cost_rs": 48000.0
  },
  "subsidy": {
    "pm_surya_ghar_rs": 105000,
    "state_subsidy_rs": 0.0,
    "total_subsidy_rs": 105000.0,
    "net_investment_rs": 165000.0
  },
  "result": {
    "payback_month": 46,
    "payback_readable": "3 years 10 months",
    "payback_discounted_years": 4.42,
    "net_profit_horizon_rs": 1576783.0,
    "npv_rs": 554394.0,
    "irr_annual_pct": 32.11,
    "total_kwh": 187522.8,
    "self_consumed_kwh": 46582.3,
    "exported_kwh": 140940.4,
    "co2_saved_tonnes": 153.77,
    "specific_yield_kwh_per_kwp": 1326.8
  },
  "sensitivity": {
    "base_npv_rs": 554394.0,
    "export_compensation": { "rate_rs_per_kwh": 5.5, "scenarios": ["..."] },
    "tornado": ["..."]
  },
  "monthly_cashflow": [
    {
      "month_idx": 1,
      "year": 1,
      "month": 1,
      "kwh_generated": 522.3,
      "export_rate_rs_per_kwh": 5.5,
      "...": "..."
    }
  ]
}
```

</details>

### Request validation

All financial fractions are **fractions, not percentages** (e.g. `0.05` = 5%). Unknown fields are rejected.

**Required fields**

| Field | Allowed values |
|---|---|
| `system_kwp` | `> 0`, `≤ 100` |
| `install_cost_rs` | `> 0`, `≤ 1e9` |
| `monthly_usage_kwh` | `0–1e6` |
| `city` | One of the 12 configured keys, case-insensitive |

**Optional fields**

| Field | Allowed values / notes |
|---|---|
| `net_metering_pct` | `0–1` export eligibility multiplier; `1.0` = full configured site rate |
| `export_rate_rs_per_kwh` | `0–20` override of the site export rate |
| `state_subsidy_rs` | `0–1e6` state top-up override |
| `load_profile` | Named preset: `residential`, `evening_heavy`, `daytime_heavy`, `flat` |
| `monthly_usage_profile_kwh` | Exactly 12 non-negative values (Jan–Dec) |
| `load_shape_hourly` | Exactly 24 non-negative weights, normalised by the engine |
| `tariff_escalation` | `0–0.25` |
| `discount_rate` | `0–0.30` |
| `horizon_years` | Integer `1–30` |
| `degradation_rate` | `0–0.05` |
| `annual_om_rs` | `0–1e7`; overrides the per-kWp default |
| `om_escalation` | `0–0.25` |
| `inverter_replacement_year` | Integer `1–30`, or `null` to disable |
| `inverter_replacement_cost_rs` | `0–1e8` |
| `exact_sizing` | Boolean |

`POST /api/v1/compare` accepts `{"systems": [ ... ]}` with **2–6** complete ROI payloads (each
with its own required and optional fields); anything else returns `422`.

`POST /api/v1/roi-export?format=csv|xlsx` takes a normal ROI payload (default `csv`; `excel` is an
alias for `xlsx`) and returns an attachment with the filename in `X-Export-Filename`.

**Errors are JSON, never stack traces:**

| Status | Meaning |
|---|---|
| `400` | Body is not valid JSON |
| `415` | `Content-Type` is not `application/json` |
| `422` | Validation failed — `{"error": "Validation failed", "fields": [{"field", "message"}]}` |
| `503` | City profile is missing, or exact re-simulation needs Stage 1 raw weather |
| `500` | Unexpected server error (generic message; details go to `logs/api.log` only) |

---

## Financial Model Defaults

| Parameter | Default | Basis |
|---|---|---|
| PM Surya Ghar subsidy | ₹30,000 ≤1 kWp; ₹60,000 ≤2 kWp; ₹78,000 ≤3 kWp; +₹9,000 per extra kWp up to 10 kWp (cap ₹1,41,000) | MNRE, Feb 2024 |
| State subsidy | ₹0 unless the site's `state_subsidy` block is populated; override with `state_subsidy_rs` | Per-site config, verify current notification |
| Panel degradation | 0.5%/year | Typical warranties |
| Tariff escalation | 5%/year | Assumption (configurable 0–25%) |
| Discount rate | 7%/year | Assumption for NPV and discounted payback |
| O&M | ₹750/kWp/year, escalating 5%/year | Conservative estimate |
| Inverter replacement | Year 12 at ₹8,000/kWp (₹48,000 for 6 kWp) | Assumption (disable with `null` year) |
| Export credit | Exported kWh × effective site Rs/kWh rate; `net_metering_pct` scales eligibility (default 1.0) | Per-site base/low/high with source and note in `config/config.json` |
| Self-consumption | Hourly representative-year generation vs 24-hour load profile × monthly usage; optional Jan–Dec usage profile | Named load profiles (`residential` default, `evening_heavy`, `daytime_heavy`, `flat`) or custom 24 weights |
| Generation basis | Linear scaling from the site's reference kWp profile (default); opt-in `exact_sizing` re-runs pvlib with auto-selected inverter | Tested on 6.0 kWp reference design; exact path cached |
| CO2 factor | 0.82 kg/kWh | CEA India grid factor (indicative) |
| Tariff basis | Per-site slab schedule with `source`, `effective_from` and `note` in `config/config.json` | See `GET /api/v1/sites` |

> [!IMPORTANT]
> Tariffs cover energy charges and specified surcharges/add-ons; local FPPAS/FAC adjustments,
> electricity duty, meter rent and state free-unit schemes are excluded unless stated in each
> site's tariff note. Export credit uses indicative surplus-settlement/buy-back rates and does not
> model within-month retail netting, banking or year-end lapse rules; where netting applies,
> export-heavy cases are conservative. Several notes flag items to re-verify against the latest
> DISCOM order. Time-of-use (ToU) tariffs are not modelled yet: no verified ToU schedule has been
> encoded, so no ToU rates are invented.

---

## Testing

```bash
python -m pytest tests -q
```

- **197 tests** (190 pass + 7 real-artifact skips on a fresh clone) run without network access or
  pre-generated data. They use synthetic per-city profiles and cover the financial engine,
  tariff/subsidy math, export-rate/load-profile/state-subsidy behaviour, sensitivity contracts,
  exact-sizing failure handling, validation, API compare/export edge cases, dashboard markup
  (install-cost input bounds, inline SVG favicon, P2 controls), `project_system` invariants and
  docs alignment (OpenAPI paths/request fields, Postman routes, CLI flags, README links and
  Python version claim).
- Real-data integration checks (`TestRealArtifacts`) run automatically when `data/raw/delhi_*`
  and `data/processed/*` exist. They verify coordinates, checksums, UTC/local timestamps, Delhi
  GHI fidelity, shading ≤ unshaded power, 12 complete profiles with 8,760/8,784-row representative
  years, sane ROI ranges and the exact re-simulation path. They skip cleanly on a fresh checkout
  without generated data.
- CI (`.github/workflows/test.yml`) runs the test suite on Python 3.11 for pushes and pull
  requests, plus OpenAPI/Postman validation.
- Live NASA pipeline check: `.github/workflows/live-weather.yml` runs manually (`workflow_dispatch`)
  or monthly to fetch weather, simulate, build a profile and run the full suite with real artifacts.

---

## Project Structure

```text
Solar-Power-Forecasting-Prediction/
├── app.py                          Flask API + single-page dashboard
├── solar_common.py                 Shared config/profile loader, tariffs, subsidy, IRR, engine, sensitivity
├── reporting.py                    CSV / multi-sheet Excel export helpers
├── sizing.py                       Optional pvlib per-system re-simulation + cache
├── stage1_fetch_weather.py         NASA POWER hourly fetch per site + metadata/checksum
├── stage2_simulate_pv.py           pvlib simulation, inverter selection, losses, horizon shading
├── stage4_forecast_10yr.py         10-year site profiles, P50/P90, representative year, plots
├── stage56_financial_roi.py        CLI + saved report/plot/export around project_system
├── config/
│   └── config.json                 12 sites, tariffs, export bands, subsidies, load profiles, finance
├── tests/
│   ├── conftest.py                 Synthetic site profiles + shared fixtures
│   ├── test_pipeline.py            Unit, API, dashboard and real-artifact tests
│   └── test_docs.py                OpenAPI/Postman/README/CLI alignment checks
├── docs/
│   ├── PRD.md                      Product requirements and edge cases
│   ├── openapi.yaml                OpenAPI 3.0 contract
│   ├── solar_roi.postman_collection.json
│   └── dashboard.png               Dashboard screenshot
├── data/                           Generated (gitignored): raw weather, processed data, profiles
├── plots/                          Generated charts (per-city forecast, ROI analysis)
├── requirements.txt                Pinned dependency ranges
├── SECURITY.md                     Vulnerability reporting and hardening notes
└── .github/workflows/
    ├── test.yml                    CI tests + docs validation
    └── live-weather.yml            Manual/monthly live NASA pipeline check
```

---

## Known Limitations

- **Simulated, not measured.** Generation comes from NASA POWER reanalysis weather and pvlib
  physics, not from a meter on your roof. Real systems can differ by 5–15%+ due to microclimate,
  soiling, wiring condition, partial shading and downtime.
- **Climatology, not a weather forecast.** The 10-year profile reuses the 2016–2025 distribution;
  P50/P90 describe interannual generation variability, not a forward weather prediction. The
  25-year projection applies only panel degradation.
- **Uniform horizon shading.** A 5° obstruction ring is applied; real urban horizons need a
  measured azimuth/elevation profile.
- **Indicative tariffs and export rates.** Each schedule carries a source and effective date, but
  DISCOM orders, surcharges, state subsidies and export settlement rates change often; several
  city export rates are flagged indicative/secondary-source in the config notes and must be
  re-verified.
- **Simplified net metering.** Export credit values surplus units at the configured Rs/kWh rate
  with an eligibility multiplier; within-month retail netting, banking, caps and year-end lapse
  rules are not modelled.
- **No ToU tariffs or financing.** Time-of-use schedules, loans/EMI and tax depreciation are not
  modelled; no verified ToU rates are encoded.
- **Load shape is generic.** Self-consumption uses named 24-hour presets or a custom 24-value
  shape, not metered smart-meter data. Monthly usage can be varied with a 12-value profile.
- **Sizing approximation vs exact path.** By default other kWp sizes scale the 6.0 kWp reference
  hourly profile linearly; use `exact_sizing`/`--exact-sizing` to rebuild modules, auto-select an
  inverter and re-run pvlib, at the cost of needing raw weather and compute time.
- **India-only financial model.** Physics works anywhere, but tariffs, subsidy and net metering
  are Indian residential.
- **Not hardened for public internet exposure.** The Flask app is intended for local/personal
  use; see [SECURITY.md](SECURITY.md).

---

## License

MIT License — see [LICENSE](LICENSE) for details.

## Author

**Pranjal Singh**

[![LinkedIn](https://img.shields.io/badge/LinkedIn-Connect-0A66C2?style=flat-square&logo=linkedin)](https://www.linkedin.com/in/pranjal-singh-265937286/)
[![GitHub](https://img.shields.io/badge/GitHub-Follow-181717?style=flat-square&logo=github)](https://github.com/PranjalSingh25)

<div align="center">

*Is solar actually worth it for me, and exactly when will I get my money back?*

</div>
