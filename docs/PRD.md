# Product Requirements Document — Solar ROI Predictor

**Status:** Implemented (v1.0.0)
**Last updated:** 2026-12-30
**Scope:** Indian residential rooftop solar (PM Surya Ghar, net metering, domestic DISCOM tariffs)

## 1. Problem

Homeowners in India receive solar quotes with confidently stated payback periods that are rarely reproducible. A useful answer must be specific to the site (irradiance, temperature, monsoon, latitude), the hardware (module, inverter, losses, shading), the household's consumption pattern, and the applicable DISCOM tariff and subsidy rules. Off-the-shelf calculators hide assumptions, use a single national yield, freeze tariffs, ignore degradation or inverter replacement, or accept nonsense inputs.

This product provides a transparent, reproducible, locally runnable calculator and API that answers: **given a city, system size, installed cost and monthly electricity use, what are the monthly cash flows over the system's life, and when does the investment pay back?**

## 2. Goals

- Generate site-specific hourly PV output for the 12 configured Indian cities from real weather data (NASA POWER, 2016–2025 UTC).
- Make a city selection change the physical generation profile, not only the tariff.
- Apply physics-based losses and identify the exact weather file and coordinates behind every number.
- Use real, dated DISCOM slab/tier tariff schedules rather than a flat national tariff.
- Model PM Surya Ghar subsidy, panel degradation, escalating O&M, inverter replacement, hourly self-consumption and net-metering export credit.
- Expose a strict, well-documented JSON API and a usable browser dashboard that share one financial engine with the CLI.
- Keep the test suite reliable offline using synthetic profiles, and validate real generated artifacts when present.

## 3. Non-goals

- Weather forecasting (the 10-year profile is a climatology, not a forecast).
- Site surveying, LiDAR horizon measurement, or CAD/roof layout design.
- Commercial/industrial, agricultural, or utility-scale solar economics.
- State-specific subsidies (e.g. Delhi 200-free-unit, Gruha Jyothi), tax depreciation, loans/EMI, or time-of-use tariffs.
- Multi-user accounts, persistent storage, billing, or public-internet hardening.
- Guaranteeing DISCOM tariff accuracy; tariffs are indicative and sourced in config.

## 4. Target Users

| User | Need |
|---|---|
| Homeowner evaluating a quote | Quick payback, NPV, IRR and monthly cash flow for their city and usage |
| Solar installer / consultant | Consistent, transparent baseline and an API to compare sizes, cities and assumptions |
| Developer / analyst | Documented OpenAPI contract, reproducible pipeline, config-driven assumptions and tested financial primitives |

## 5. User Stories

1. As a homeowner, I select my city, enter system size, installed cost and monthly usage, and see payback, net profit, NPV, IRR, generation and CO₂ offset with charts and an annual table.
2. As a homeowner, I open "Advanced assumptions" to change net metering, tariff escalation, discount rate, horizon, degradation and O&M, and see results update.
3. As a user, I understand the tariff basis (DISCOM, effective date, source, exclusions) behind my result.
4. As an installer, I call `POST /api/v1/roi-report` with a city and system size and receive the same numbers as the CLI.
5. As an installer, I double the system size and see generation and subsidy scale as expected rather than duplicate output.
6. As an API consumer, I receive a structured `422` listing every invalid/missing/unknown field instead of a stack trace or a silent fallback.
7. As an operator, I can fetch/simulate/build profiles for one city or all cities, and the API reports `503` if a profile is missing.
8. As a maintainer, I can run `pytest` offline and know the old bugs (wrong-location data, kWp ignored, free-form inputs, exploding IRR, generic city, static dashboard) cannot return.

## 6. Functional Requirements

### 6.1 Configuration (`config/config.json`)

- Single source of truth for API port, default city/system size, weather range/parameters/completeness threshold, system design (module, strings, modules per string, inverter selection mode, DC/AC target, tilt rule, azimuth, temperature model, horizon ring, loss percentages), forecast horizon/degradation, finance defaults and load shape.
- 12 sites only: `delhi`, `mumbai`, `bangalore`, `hyderabad`, `chennai`, `kolkata`, `pune`, `ahmedabad`, `jaipur`, `lucknow`, `chandigarh`, `bhopal`. No `generic` site.
- Each site defines name, latitude, longitude, altitude, timezone, tilt, azimuth, DISCOM and a tariff object with `effective_from`, `source`, `note`, slab or usage-tier table, surcharge/add-on and fixed charge.
- Tariff tables must be progressive, end in an open-ended slab (`upto_kwh: null`), and have strictly increasing finite breakpoints.

### 6.2 Stage 1 — Weather fetch (`stage1_fetch_weather.py`)

- Fetch hourly `ALLSKY_SFC_SW_DWN`, `ALLSKY_SFC_SW_DNI`, `ALLSKY_SFC_SW_DIFF`, `T2M`, `WS10M`, `RH2M` from NASA POWER in UTC for 2016-01-01 through 2025-12-31 (87,672 hours).
- Validate completeness (≥ 99%), non-negative irradiance sanity and no missing hours.
- Write `data/raw/<city>_hourly.csv` (UTC index) and `data/raw/<city>_meta.json` with coordinates, request parameters, row count, completeness and SHA-256 of the CSV.
- Support `--city <key>|all`, optional year overrides and `--force`; reuse a cached file when it matches config and checksum.

### 6.3 Stage 2 — PV simulation (`stage2_simulate_pv.py`)

- Load raw CSV only after verifying coordinates in `<city>_meta.json` match config and the CSV checksum matches metadata.
- Convert UTC timestamps to the site's timezone (Asia/Kolkata for all configured sites).
- Choose default tilt as the site latitude (config override allowed) and south-facing azimuth.
- Build a CEC module model (Canadian Solar CS6X-300M) with 10 modules per string × 2 strings (6.0006 kWp). Auto-select the CEC inverter closest to the target DC/AC ratio (~1.2) at 240 V; allow explicit inverter override.
- Run pvlib `ModelChain` with SAPM open-rack glass-glass cell temperature, physical AOI, no spectral loss, and PVWatts losses (11.0% total, itemised in config).
- Apply a uniform 5° horizon ring using a horizon-aware solar-position mask; shading blocks beam irradiance only. Run a second pass with shaded POA, effective irradiance and cell temperature consistent with the first.
- Write `data/processed/<city>_hourly.csv` (site-local timestamps) with weather, `simulated_ac_power_W`, `shading_factor`, `ac_power_shaded_W` and `system_kwp`, plus `<city>_sim_meta.json` recording provenance, inverter, losses, annual generation and full local years used.
- Enforce physical invariants: power ≥ 0, shaded power ≤ unshaded power, AC power ≤ inverter rating.
- Count annual averages over complete local calendar years only (≥ 8,000 hourly rows), excluding partial boundary years introduced by UTC→local conversion.

### 6.4 Stage 4 — Site generation profile (`stage4_forecast_10yr.py`)

- Verify processed simulation metadata coordinates against config.
- Normalise shaded AC power to kWh per kWp and keep complete local years only (10 years: 2016–2025).
- Produce per-site `data/processed/sites/<city>.json` containing: coordinates and provenance, 12 monthly rows (`month`, `kwh_per_kwp`, `p50_kwh_per_kwp`, `p90_kwh_per_kwp`), annual mean/P50/P90 kWh/kWp, years used, representative year, representative-year hourly filename and checksum/provenance fields.
- Produce `<city>_hourly_1kwp.csv.gz` for the representative year (closest to median annual yield), reindexed to a full calendar year on the same minute offset as the local timestamps (8,760 rows; 8,784 in a leap year), with missing boundary night hours zero-filled.
- Save `plots/<city>_forecast.png` showing the 10-year monthly profile with spread.
- Monthly profile values must be positive, months 1–12 in order, P50 ≤ P90, and monthly sums consistent with annual yield.

### 6.5 Financial engine (`solar_common.py`, CLI `stage56_financial_roi.py`)

- Validate all inputs and raise `ValueError` on non-finite, wrong-type, out-of-range values (the API maps these to `422`).
- PM Surya Ghar subsidy: ₹30k ≤1 kWp, ₹60k ≤2 kWp, ₹78k ≤3 kWp, +₹9k per additional kWp up to 10 kWp (cap ₹1,41,000); net cost = max(0, install cost − subsidy).
- Energy charge: progressive slabs or usage-tier table selected by total monthly units; apply `per_unit_addon` per unit and `surcharge_pct` on energy charges. Fixed charges are excluded from savings.
- Blended tariff: average effective rate at a given usage; 0 units is priced at the top marginal slab (used for export credit).
- Self-consumption: representative-year hourly generation scaled by system kWp vs a 24-value normalised load shape × monthly usage, aggregated per calendar month. Fallback to monthly energy balance if no hourly profile.
- Projection over `horizon_years` (default 25): monthly generation = monthly kWh/kWp × kWp × (1 − degradation)^(year−1); grid savings = bill(usage) − bill(max(usage − self-consumed, 0)); export credit = exports × blended tariff × net-metering %; O&M = annual O&M × (1 + escalation)^(year−1) / 12 (default O&M = ₹750/kWp/yr); one-off inverter replacement in the configured year (default 12, ₹8,000/kWp; `null` disables).
- Outputs: payback month/readable/discounted years, net profit over horizon, NPV at the discount rate (monthly compounding equivalent), annual IRR from monthly IRR via bisection (or `null` when no sign change, never overflow), total/self-consumed/exported kWh, specific yield, CO₂ offset (0.82 kg/kWh) and tariff basis.
- CLI accepts `--city`, `--kwp`, `--install-cost`, `--monthly-usage`, `--no-plot`; writes `data/processed/roi_analysis.csv` and `plots/roi_analysis.png`.

### 6.6 API (`app.py`)

| Method | Path | Behaviour |
|---|---|---|
| GET | `/api/v1/health` | `200` with `status: ok` if the default city profile exists, else `503` with `degraded`; lists ready/missing profiles |
| GET | `/api/v1/sites` | `200` with sites, coordinates, profile readiness, tariff basis, subsidy slabs, finance defaults, disclaimer |
| POST | `/api/v1/roi-report` | `200` projection JSON; errors as below |
| GET | `/` | JSON index for API clients; HTML dashboard when `Accept` prefers `text/html` |

- Legacy aliases: `/health` → `/api/v1/health`, `/tariffs` → `/api/v1/sites`, `/roi-report` → `/api/v1/roi-report`.
- Request handling: non-JSON content type → `415`; malformed JSON → `400`; unknown/missing/invalid fields → `422` with `{error, fields:[{field,message}]}`; missing city profile → `503`; unexpected error → `500` generic message, traceback only in `logs/api.log`.
- Required: `system_kwp` (>0, ≤100), `install_cost_rs` (>0, ≤1e9), `monthly_usage_kwh` (0–1e6), `city` (configured key, trimmed/case-insensitive). Optional numeric fields are finite JSON numbers (booleans rejected) with bounds: `net_metering_pct` 0–1, `tariff_escalation` 0–0.25, `discount_rate` 0–0.30, `horizon_years` integer 1–30, `degradation_rate` 0–0.05, `annual_om_rs` 0–1e7, `om_escalation` 0–0.25, `inverter_replacement_year` integer 1–30 or `null`, `inverter_replacement_cost_rs` 0–1e8. Unknown fields rejected.
- Dashboard: form with city select, system size, install cost (auto-filled at ₹45,000/kWp until edited), monthly usage, advanced assumptions (net metering %, tariff escalation %, discount %, horizon, degradation %, annual O&M), submit button, error display, KPI cards, SVG charts (cumulative cash flow with payback marker, monthly generation) and annual cash-flow table. No external JS/CSS dependencies.

### 6.7 Documentation and operations

- `README.md` documents current pipeline, numbers, API and limitations.
- `docs/openapi.yaml` is the OpenAPI 3.0 contract for canonical routes, aliases and schemas.
- `docs/solar_roi.postman_collection.json` provides ready requests including validation error examples.
- `SECURITY.md` states supported versions, private vulnerability reporting and deployment hardening.
- `.github/workflows/test.yml` runs tests on Python 3.11 and validates the OpenAPI file.

## 7. Edge Cases

| Case | Expected behaviour |
|---|---|
| Unknown city (e.g. `atlantis`, `generic`) | `422` listing supported cities |
| `system_kwp` 0, negative, string, `null`, missing | `422` on that field |
| Missing several fields | `422` reports all missing fields |
| Unknown field | `422` "Unknown field" |
| `tariff_escalation` 2.0 or 5 (percent confusion) | `422` (must be a fraction ≤0.25) |
| Negative `monthly_usage_kwh` | `422` |
| Zero `monthly_usage_kwh` | Valid: no self-consumption savings, export credit only |
| `system_kwp` > 10 | Valid up to 100 kWp; subsidy capped at ₹1,41,000 |
| Install cost below subsidy | Net cost clamped to 0; discounted payback starts at 0 and other metrics are computed normally |
| Extreme but valid assumptions with no payback | `payback_*` and `irr_annual_pct` are `null`, never a crash/overflow |
| Different system sizes | Generation scales linearly with kWp (single inverter sizing is NOT re-optimised by the financial engine) |
| Missing profile for a valid city | `503` with instruction to run stage 1 → 2 → 4 |
| Non-JSON content type | `415` |
| Invalid JSON body | `400` |
| Partial boundary year from UTC→IST conversion | Excluded from annual statistics; representative year reindexed to full 8,760/8,784 hours |
| No sign change in cash flows | IRR returns `null` |
| Horizon day/month boundary (Telangana, Tamil Nadu tiers) | Charge jumps at the tier threshold as in the DISCOM schedule |

## 8. Non-Functional Requirements

- **Determinism:** same config, profiles and inputs produce identical results; profiles carry checksums/provenance.
- **Performance:** API request < 100 ms using local profiles; synthetic test suite < 15 s offline; pipeline runs city-by-city from CLI.
- **Robustness:** no 500s for client input errors; no stack traces in API responses; file/network failures logged.
- **Maintainability:** one financial engine (`project_system`) used by CLI and API; one config file; dependency ranges pinned in `requirements.txt`.
- **Portability:** Python 3.10+ on Windows/Linux/macOS.

## 9. Success Metrics

- `pytest` passes fully offline (synthetic tests) and with generated data (real-artifact tests).
- All 12 configured cities have generated profiles; health reports 12/12 ready.
- Real-artifact checks confirm Delhi raw weather is 87,672 UTC hours, processed data is local IST, coordinates match config, GHI matches raw, shading never increases power, and each representative year has 8,760/8,784 rows.
- Regression tests fail against each legacy bug: 45°N processed data, kWp ignored (3 vs 6 kWp identical), negative/zero/string inputs, `generic` fallback, 2.0 escalation overflow, static dashboard.
- Delhi defaults fall within plausible ranges: yield 1,300–1,750 kWh/kWp/yr, payback 2–6 years, annual IRR 5–60%.

## 10. Assumptions and Risks

- NASA POWER hourly data is reanalysis/satellite-derived; local microclimate and pollution may differ.
- Uniform 5° horizon shading understates complex urban skylines.
- Tariffs change frequently; several config notes flag indicative add-ons/breakpoints that require re-verification. High-tariff schedules can produce very short modelled paybacks under the 80%-of-blended-tariff export assumption.
- The load shape is a generic 24-hour profile, not metered smart-meter data.
- Inverter selection is based on the reference 6.0 kWp design; the financial engine scales monthly energy linearly for other sizes.

## 11. Out of Scope / Future Work

- Per-system inverter sizing and clipping in the financial projection.
- Measured horizon profiles and partial-shading simulation.
- State subsidies, time-of-use tariffs and financing/EMI modelling.
- Multi-year weather scenarios (e.g. synthetic future years) and sensitivity/uncertainty bands on financial returns.
- Persistent API usage limits, authentication and container deployment.
