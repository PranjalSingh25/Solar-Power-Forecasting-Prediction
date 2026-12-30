<div align="center">

# Solar ROI Predictor

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://python.org)
[![pvlib](https://img.shields.io/badge/pvlib-Physics%20Engine-F7931E?style=for-the-badge)](https://pvlib-python.readthedocs.io)
[![Flask](https://img.shields.io/badge/Flask-REST%20API-000000?style=for-the-badge&logo=flask&logoColor=white)](https://flask.palletsprojects.com)
[![License: MIT](https://img.shields.io/badge/License-MIT-8B5CF6?style=for-the-badge)](LICENSE)

A solar investment calculator for the Indian residential rooftop market.

> With a 6 kWp system in New Delhi at Rs 2,70,000 installed cost and 450 kWh/month
> household usage, the model estimates a **4 year 11 month** payback, an annual
> IRR of **24.5%**, a 25-year NPV of **Rs 3.78 lakh** (7% discount rate) and a
> 25-year net profit of **Rs 11.50 lakh** after the PM Surya Ghar subsidy.

</div>

Product spec: [docs/PRD.md](docs/PRD.md) · API spec: [docs/openapi.yaml](docs/openapi.yaml) · Postman collection: [docs/solar_roi.postman_collection.json](docs/solar_roi.postman_collection.json) · Security policy: [SECURITY.md](SECURITY.md)

> **Disclaimer:** This is an educational planning model built from satellite weather
> data, physics-based PV simulation and indicative DISCOM tariff schedules. It is
> not investment, tax or engineering advice. Verify tariffs against your latest
> electricity bill and get a site survey before buying a system.

## The Problem

Solar quotes usually hide the number that matters: when do I break even, and how much do I actually keep? Generic calculators get this wrong because they ignore location, tariff slabs, degradation and real costs:

- **Location matters.** Delhi, Mumbai and Chennai get different irradiance, temperatures and monsoon seasons. A national-average yield is not your roof's yield.
- **Tariffs are slabs, not a single rate.** Indian domestic tariffs are progressive, vary by DISCOM and change every financial year. Telangana and Tamil Nadu even switch slabs based on total monthly usage.
- **Losses are real.** Soiling, mismatch, wiring, connections, light-induced degradation, nameplate tolerance, availability and daytime shading all reduce delivered AC energy.
- **Degradation and replacement costs.** Panels lose about 0.5% output per year, and the inverter usually needs replacing around year 12.
- **Subsidy is a formula.** PM Surya Ghar Muft Bijli Yojana pays a capped central subsidy depending on system size.

This project estimates the cash flow month by month for **12 Indian cities** using real hourly weather and pvlib physics.

## How It Works

```
NASA POWER hourly weather (2016-2025, UTC)
                  |
   pvlib ModelChain: CEC module + auto-selected CEC inverter
   SAPM cell temperature, physical AOI, 11% PVWatts losses, horizon shading
                  |
   Per-site 10-year generation profile (monthly climatology, P50/P90,
   representative-year hourly shape per kWp)
                  |
   25-year monthly financial model: slab tariffs, subsidy, hourly
   self-consumption, net-metering export credit, degradation, O&M,
   inverter replacement -> payback, NPV, IRR, CO2 offset
```

1. **Weather** — Hourly GHI, DNI, DHI, 2 m temperature and 10 m wind speed come from the [NASA POWER](https://power.larc.nasa.gov/) API in UTC for 2016–2025 (87,672 hours including leap days). Completeness must be at least 99%.
2. **PV physics** — Each site is simulated with its own latitude, longitude, altitude, timezone and tilt (fixed south-facing, tilt ≈ latitude). The reference system is 20 × Canadian Solar CS6X-300M modules (10 per string, 2 strings, 6.0006 kWp DC) with an automatically selected CEC inverter sized for a DC/AC ratio near 1.2. Losses are applied with pvlib's PVWatts loss model (11.0% total: soiling 2.5, mismatch 2.0, wiring 2.0, connections 0.5, LID 1.5, nameplate 1.0, availability 1.5). A uniform 5° horizon ring is applied as beam-only shading.
3. **Generation profile** — Only complete local calendar years count (10 years: 2016–2025). The pipeline builds a per-site monthly generation profile per kWp, P50 and P90 annual yields, and a representative-year hourly profile normalised to 1 kWp.
4. **Finance** — The monthly profile is scaled by system size, degraded 0.5%/year, and converted to rupees using the site's actual slab schedule (escalated 5%/year), PM Surya Ghar subsidy, hourly self-consumption against a 24-hour load shape, net-metering export credit at 80% of the consumer's blended effective tariff, escalating O&M (₹750/kWp/year + 5%/year) and a one-off inverter replacement in year 12 (₹8,000/kWp). Results include payback, discounted payback, NPV, IRR, total generation and CO2 offset.

## Results

All figures below come from the regenerated pipeline (NASA POWER 2016–2025, pvlib 0.12, 11% losses). Defaults: 6 kWp, Rs 2,70,000 installed cost, 450 kWh/month usage, 25-year horizon, 5% tariff escalation, 7% discount rate, 80% net metering.

### New Delhi — 6 kWp

| Metric | Value |
|---|---|
| Specific yield (10-year mean) | 1,327 kWh/kWp/year |
| P50 / P90 annual yield | 1,334 / 1,367 kWh/kWp |
| Year 1 generation | 7,961 kWh |
| Year 10 generation | 7,610 kWh |
| Year 25 generation | 7,058 kWh |
| 25-year generation | 1,87,523 kWh |
| PM Surya Ghar subsidy | Rs 1,05,000 |
| Net investment after subsidy | Rs 1,65,000 |
| Payback period | 4 years 11 months |
| Discounted payback | 5.83 years |
| 25-year net profit | Rs 11,49,833 |
| NPV at 7% | Rs 3,77,604 |
| Annual IRR | 24.47% |
| Self-consumed / exported | 46,582 / 1,40,940 kWh |
| CO2 offset (25 years) | 153.8 tonnes |

![Delhi 10-year generation profile](plots/delhi_forecast.png)

![ROI analysis](plots/roi_analysis.png)

### All 12 cities — same 6 kWp / Rs 2,70,000 / 450 kWh defaults

| City | Specific yield (kWh/kWp/yr) | P50 (kWh/kWp/yr) | Payback | IRR | NPV at 7% |
|---|---:|---:|---|---:|---:|
| Delhi | 1,327 | 1,334 | 4 years 11 months | 24.47% | Rs 3,77,604 |
| Mumbai | 1,380 | 1,383 | 3 years | 42.91% | Rs 7,92,677 |
| Bengaluru | 1,387 | 1,400 | 4 years 3 months | 29.01% | Rs 4,79,860 |
| Hyderabad | 1,347 | 1,341 | 3 years 3 months | 38.49% | Rs 6,98,006 |
| Chennai | 1,337 | 1,327 | 3 years 4 months | 36.95% | Rs 6,59,941 |
| Kolkata | 1,211 | 1,227 | 3 years 5 months | 36.71% | Rs 6,59,689 |
| Pune | 1,333 | 1,348 | 1 year 11 months | 74.40% | Rs 14,12,878 |
| Ahmedabad | 1,503 | 1,491 | 2 years 9 months | 47.64% | Rs 8,92,981 |
| Jaipur | 1,501 | 1,501 | 3 years | 43.05% | Rs 7,97,020 |
| Lucknow | 1,292 | 1,290 | 4 years 4 months | 28.49% | Rs 4,69,851 |
| Chandigarh | 1,554 | 1,565 | 5 years | 24.21% | Rs 3,72,378 |
| Bhopal | 1,422 | 1,417 | 3 years 6 months | 35.14% | Rs 6,21,383 |

Yields are driven by the physics model and differ across cities because weather, latitude and tilt differ. Payback and IRR differences are mostly driven by state tariff schedules and subsidy; high-tariff states (e.g. Pune, Mumbai) show very short paybacks under the default 80%-of-blended-tariff export credit. Verify your DISCOM's actual export compensation before relying on those numbers.

## Tech Stack

| Layer | Tool |
|---|---|
| Weather data | NASA POWER API |
| PV physics | pvlib-python (CEC module/inverter databases, SAPM temperature, PVWatts losses) |
| API | Flask |
| Data | pandas + numpy |
| Visualisation | matplotlib (pipeline) + inline SVG (dashboard) |
| Tests | pytest |

## Getting Started

Requires **Python 3.10+** (tested on 3.11).

```bash
git clone https://github.com/PranjalSingh25/Solar-Power-Forecasting-Prediction
cd Solar-Power-Forecasting-Prediction
python -m venv venv
# Windows: venv\Scripts\activate
source venv/bin/activate
pip install -r requirements.txt
```

`config/config.json` is the single source of truth for cities, coordinates, tilted orientation, tariff slabs, system losses, forecast horizon and finance defaults.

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

`--city` accepts any key from `config/config.json` (`delhi`, `mumbai`, `bangalore`, `hyderabad`, `chennai`, `kolkata`, `pune`, `ahmedabad`, `jaipur`, `lucknow`, `chandigarh`, `bhopal`) or `all`. Stage 1 takes a few minutes for all 12 cities; later runs reuse complete cached files unless `--force` is passed. Run `python stage56_financial_roi.py --help` for all finance options.

If a city has no profile yet, `POST /api/v1/roi-report` returns `503` with a message telling you to run stages 1 → 2 → 4 for that city.

### Start the API & Dashboard

```bash
python app.py
# Dashboard + API at http://127.0.0.1:5001
```

Open `http://127.0.0.1:5001` in a browser for the interactive dashboard (city selector, system size, cost, usage, advanced assumptions, KPI cards, charts and annual cash-flow table). Requests with `Accept: application/json` (curl, requests, Postman) to `/` get a JSON index instead.

![Solar ROI dashboard](docs/dashboard.png)

## API Reference

Full contract: [docs/openapi.yaml](docs/openapi.yaml). Import [docs/solar_roi.postman_collection.json](docs/solar_roi.postman_collection.json) into Postman for ready-made requests.

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/api/v1/health` | Service status and which city profiles are ready |
| `GET` | `/api/v1/sites` | 12 configured sites, coordinates, DISCOM tariff basis, subsidy slabs, finance defaults |
| `POST` | `/api/v1/roi-report` | Validated monthly ROI projection (JSON) |
| `GET` | `/` | HTML dashboard (browser) or JSON index (API clients) |

Legacy aliases remain for existing clients: `GET /health`, `GET /tariffs`, `POST /roi-report`.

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

Response (abridged; `monthly_cashflow` has 12 × horizon rows, 300 by default):

```json
{
  "input": {
    "system_kwp": 6.0,
    "install_cost_rs": 270000.0,
    "city": "delhi",
    "monthly_usage_kwh": 450.0,
    "net_metering_pct": 0.8,
    "tariff_escalation": 0.05,
    "discount_rate": 0.07,
    "horizon_years": 25,
    "degradation_rate": 0.005,
    "annual_om_rs": 4500.0,
    "om_escalation": 0.05,
    "inverter_replacement_year": 12,
    "inverter_replacement_cost_rs": 48000.0
  },
  "subsidy": { "pm_surya_ghar_rs": 105000, "net_investment_rs": 165000.0 },
  "result": {
    "payback_month": 59,
    "payback_readable": "4 years 11 months",
    "payback_discounted_years": 5.83,
    "net_profit_horizon_rs": 1149833.0,
    "npv_rs": 377604.0,
    "irr_annual_pct": 24.47,
    "total_kwh": 187522.8,
    "self_consumed_kwh": 46582.4,
    "exported_kwh": 140940.4,
    "co2_saved_tonnes": 153.77,
    "specific_yield_kwh_per_kwp": 1326.8
  },
  "monthly_cashflow": [
    { "month_idx": 1, "year": 1, "month": 1, "kwh_generated": 522.3, "...": "..." }
  ]
}
```

### Request validation

Required fields: `system_kwp` (> 0, ≤ 100), `install_cost_rs` (> 0, ≤ 1e9), `monthly_usage_kwh` (0–1e6), `city` (one of the 12 keys, case-insensitive). Optional fields (fractions, not percentages): `net_metering_pct` (0–1), `tariff_escalation` (0–0.25), `discount_rate` (0–0.30), `horizon_years` (integer 1–30), `degradation_rate` (0–0.05), `annual_om_rs` (0–1e7; overrides the per-kWp default), `om_escalation` (0–0.25), `inverter_replacement_year` (integer 1–30 or `null` to disable), `inverter_replacement_cost_rs` (0–1e8). Unknown fields are rejected.

Errors are JSON, never stack traces:

| Status | Meaning |
|---|---|
| `400` | Body is not valid JSON |
| `415` | `Content-Type` is not `application/json` |
| `422` | Validation failed — `{"error": "Validation failed", "fields": [{"field", "message"}]}` |
| `503` | City is valid but its generation profile has not been generated yet |
| `500` | Unexpected server error (generic message; details go to `logs/api.log` only) |

## Financial Model Defaults

| Parameter | Default | Basis |
|---|---|---|
| PM Surya Ghar subsidy | ₹30,000 ≤1 kWp; ₹60,000 ≤2 kWp; ₹78,000 ≤3 kWp; +₹9,000 per extra kWp up to 10 kWp (cap ₹1,41,000) | MNRE, Feb 2024 |
| Panel degradation | 0.5%/year | Typical warranties |
| Tariff escalation | 5%/year | Assumption (configurable 0–25%) |
| Discount rate | 7%/year | Assumption for NPV and discounted payback |
| O&M | ₹750/kWp/year, escalating 5%/year | Conservative estimate |
| Inverter replacement | Year 12 at ₹8,000/kWp (₹48,000 for 6 kWp) | Assumption (disable with `null` year) |
| Net-metering export credit | 80% of the consumer's blended effective tariff | Configurable 0–100%; fixed charges are not counted as savings |
| Self-consumption | Hourly representative-year generation vs 24-value household load shape | Same monthly usage every month |
| CO2 factor | 0.82 kg/kWh | CEA India grid factor (indicative) |
| Tariff basis | Per-site slab schedule with `source`, `effective_from` and `note` in `config/config.json` | See `GET /api/v1/sites` |

Tariffs cover energy charges and specified surcharges/add-ons; local FPPAS/FAC adjustments, electricity duty, meter rent and state free-unit schemes are excluded unless stated in each site's tariff note. Several notes flag items to re-verify against the latest DISCOM order.

## Testing

```bash
python -m pytest tests -q
```

- **167 tests** run without network access or pre-generated data: they use synthetic per-city profiles and cover the financial engine, tariff/subsidy math, validation, API edge cases, dashboard markup, `project_system` invariants (e.g. linear scaling with kWp, city changes generation, savings never exceed the bill) and docs alignment (OpenAPI paths/request fields, Postman routes, README links).
- Real-data integration checks (`TestRealArtifacts`) run automatically when `data/raw/delhi_*` and `data/processed/*` exist; they verify coordinates, checksums, UTC/local timestamps, Delhi GHI fidelity, shading ≤ unshaded power, 12 complete profiles with 8,760/8,784-row representative years, and sane ROI ranges. They skip cleanly on a fresh checkout without generated data.
- CI (`.github/workflows/test.yml`) runs the test suite on Python 3.11 for pushes and pull requests, plus OpenAPI YAML validation.

## Project Structure

```
Solar-Power-Forecasting-Prediction/
├── app.py                          Flask API + single-page dashboard
├── solar_common.py                 Shared config/profile loader, tariffs, subsidy, IRR, financial engine
├── stage1_fetch_weather.py         NASA POWER hourly fetch per site + metadata/checksum
├── stage2_simulate_pv.py           pvlib simulation, inverter selection, losses, horizon shading
├── stage4_forecast_10yr.py         10-year site profiles, P50/P90, representative year, plots
├── stage56_financial_roi.py        CLI + saved report/plot around project_system
├── config/config.json              12 sites, tariffs, system, forecast and finance defaults
├── tests/
│   ├── conftest.py                 Synthetic site profiles + shared fixtures
│   └── test_pipeline.py            Unit, API, dashboard and real-artifact tests
├── docs/
│   ├── PRD.md                      Product requirements and edge cases
│   ├── openapi.yaml                OpenAPI 3.0 contract
│   ├── solar_roi.postman_collection.json
│   └── dashboard.png               Screenshot of the dashboard
├── data/                           Generated (gitignored): raw weather, processed simulation, profiles
├── plots/                          Generated charts (per-city forecast, ROI analysis)
├── requirements.txt                Pinned dependency ranges
├── SECURITY.md                     Vulnerability reporting and hardening notes
└── .github/workflows/test.yml      CI test workflow
```

## Known Limitations

- **Simulated, not measured.** Generation comes from NASA POWER reanalysis weather and pvlib physics, not from a meter on your roof. Real systems can differ by 5–15%+ due to microclimate, soiling, wiring condition, partial shading and downtime.
- **Climatology, not a weather forecast.** The 10-year profile reuses the 2016–2025 distribution; P50/P90 describe interannual generation variability, not a forward weather prediction. The 25-year projection applies only panel degradation.
- **Uniform horizon shading.** A 5° obstruction ring is applied; real urban horizons need a measured azimuth/elevation profile.
- **Indicative tariffs.** Each schedule carries a source and effective date, but DISCOM orders, surcharges and state subsidies change often; a few add-ons/breakpoints are flagged as needing re-verification in the config notes.
- **Simplified net metering.** Exports are credited at a configurable percentage of the blended effective tariff, and net-metering rules (banking, settlement, caps) vary by state.
- **India-only financial model.** Physics works anywhere, but tariffs, subsidy and net metering are Indian residential.
- **Not hardened for public internet exposure.** The Flask app is intended for local/personal use; see [SECURITY.md](SECURITY.md).

## License

MIT License — see [LICENSE](LICENSE) for details.

## Author

**Pranjal Singh**

[![LinkedIn](https://img.shields.io/badge/LinkedIn-Connect-0A66C2?style=flat-square&logo=linkedin)](https://www.linkedin.com/in/pranjal-singh-265937286/)
[![GitHub](https://img.shields.io/badge/GitHub-Follow-181717?style=flat-square&logo=github)](https://github.com/PranjalSingh25)

<div align="center">

*Is solar actually worth it for me, and exactly when will I get my money back?*

</div>
