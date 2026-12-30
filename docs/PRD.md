# Product Requirements Document — Solar ROI Predictor

**Status:** Implemented (v2.0.0)
**Last updated:** 2026-12-30
**Scope:** Indian residential rooftop solar (PM Surya Ghar, net metering, domestic DISCOM tariffs)

## 1. Problem

Homeowners in India receive solar quotes with confidently stated payback periods that are rarely reproducible. A useful answer must be specific to the site (irradiance, temperature, monsoon, latitude), the hardware (module, inverter, losses, shading), the household's consumption pattern, and the applicable DISCOM tariff, export and subsidy rules. Off-the-shelf calculators hide assumptions, use a single national yield, freeze tariffs, credit exports at the retail tariff, ignore degradation or inverter replacement, or accept nonsense inputs.

This product provides a transparent, reproducible, locally runnable calculator and API that answers: **given a city, system size, installed cost, monthly electricity use and load pattern, what are the monthly cash flows over the system's life, when does the investment pay back, and how much do export-rate and other assumptions move the answer?**

## 2. Goals

- Generate site-specific hourly PV output for the 12 configured Indian cities from real weather data (NASA POWER, 2016–2025 UTC).
- Make a city selection change the physical generation profile, not only the tariff.
- Apply physics-based losses and identify the exact weather file and coordinates behind every number.
- Use real, dated DISCOM slab/tier tariff schedules rather than a flat national tariff.
- Value exported surplus at each site's configured Rs/kWh export rate (with low/base/high bands), not a percentage of the retail tariff.
- Model PM Surya Ghar subsidy, configurable state top-ups, panel degradation, escalating O&M, inverter replacement, hourly self-consumption against a load profile and optional seasonal usage profile.
- Quantify uncertainty with low/base/high export-rate scenarios and a one-at-a-time NPV tornado.
- Expose a strict, well-documented JSON API and a usable browser dashboard that share one financial engine with the CLI, with side-by-side system comparison and CSV/Excel export.
- Support exact per-system pvlib re-simulation (auto-sized inverter, cached) as an opt-in alternative to linear kWp scaling.
- Keep the test suite reliable offline using synthetic profiles, and validate real generated artifacts when present.

## 3. Non-goals

- Weather forecasting (the 10-year profile is a climatology, not a forecast).
- Site surveying, LiDAR horizon measurement, or CAD/roof layout design.
- Commercial/industrial, agricultural, or utility-scale solar economics.
- Tax depreciation, loans/EMI or financing structures.
- Time-of-use (ToU) tariffs until verified state ToU schedules are added; rates must not be fabricated.
- Multi-user accounts, persistent storage, billing, or public-internet hardening.
- Guaranteeing DISCOM tariff/export-rate accuracy; rates are indicative and sourced in config with explicit caveats.

## 4. Target Users

| User | Need |
|---|---|
| Homeowner evaluating a quote | Quick payback, NPV, IRR, monthly cash flow and sensitivity to export rates for their city and usage |
| Solar installer / consultant | Consistent, transparent baseline, CSV/Excel export and an API to compare sizes, cities and assumptions |
| Developer / analyst | Documented OpenAPI contract, reproducible pipeline, config-driven assumptions and tested financial primitives |

## 5. User Stories

1. As a homeowner, I select my city, enter system size, installed cost and monthly usage, and see payback, net profit, NPV, IRR, generation and CO₂ offset with charts and an annual table.
2. As a homeowner, I open "Advanced assumptions" to change export eligibility, export-rate/state-subsidy overrides, load profile, monthly usage profile, tariff escalation, discount rate, horizon, degradation and O&M, and see results update.
3. As a homeowner, I see the city's export credit rate (base/low/high), the load profile used, and the export-rate scenario table and NPV tornado so I know which inputs drive the result.
4. As a user, I understand the tariff and export basis (DISCOM, effective date, source, caveats/exclusions) behind my result.
5. As an installer, I call `POST /api/v1/roi-report` with a city and system size and receive the same numbers as the CLI.
6. As an installer, I add 2–6 saved systems and call `POST /api/v1/compare` to see side-by-side payback/NPV/IRR and the best option per metric.
7. As an installer, I download a projection as CSV or a multi-sheet Excel workbook from the dashboard or `POST /api/v1/roi-export`.
8. As an installer, I double the system size and see generation and subsidy scale as expected; when I need inverter clipping accounted for, I opt into exact re-simulation.
9. As an API consumer, I receive a structured `422` listing every invalid/missing/unknown field instead of a stack trace or a silent fallback.
10. As an operator, I can fetch/simulate/build profiles for one city or all cities, and the API reports `503` if a profile or required raw weather is missing.
11. As a maintainer, I can run `pytest` offline and know the old bugs (wrong-location data, kWp ignored, free-form inputs, exploding IRR, generic city, static dashboard, export credited at retail tariff) cannot return.

## 6. Functional Requirements

### 6.1 Configuration (`config/config.json`)

- Single source of truth for API port, default city/system size, weather range/parameters/completeness threshold, system design (module, strings, modules per string, inverter selection mode, DC/AC target, tilt rule, azimuth, temperature model, horizon ring, loss percentages), forecast horizon/degradation, finance defaults, load profiles and per-site export/state-subsidy data.
- 12 sites only: `delhi`, `mumbai`, `bangalore`, `hyderabad`, `chennai`, `kolkata`, `pune`, `ahmedabad`, `jaipur`, `lucknow`, `chandigarh`, `bhopal`. No `generic` site.
- Each site defines name, latitude, longitude, altitude, timezone, tilt, azimuth, DISCOM, a tariff object with `effective_from`, `source`, `note`, slab or usage-tier table, surcharge/add-on and fixed charge, an `export_credit` block (`rate_rs_per_kwh`, `low_rs_per_kwh`, `high_rs_per_kwh`, `basis`, `source`, `note`) and a `state_subsidy` block (`fixed_rs`, `rs_per_kwp`, `cap_rs`, `source`, `note`, defaulting to zero).
- Tariff tables must be progressive, end in an open-ended slab (`upto_kwh: null`), and have strictly increasing finite breakpoints.
- Finance has `net_metering_pct: 1.0` (export eligibility multiplier), named 24-hour `load_profiles` (normalised to sum to 1), `default_load_profile: residential`, and the legacy `load_shape_hourly` kept in sync.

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
- Support an optional target-kWp re-simulation path: rebuild the module layout with whole-module rounding for the requested kWp, auto-select an inverter for the resulting DC/AC ratio, and record `requested_kwp`, `layout_mode`, `modules_total` and inverter metadata. String voltage is not validated in this financial simulation.

### 6.4 Stage 4 — Site generation profile (`stage4_forecast_10yr.py`)

- Verify processed simulation metadata coordinates against config.
- Normalise shaded AC power to kWh per kWp and keep complete local years only (10 years: 2016–2025).
- Produce per-site `data/processed/sites/<city>.json` containing: coordinates and provenance, 12 monthly rows (`month`, `kwh_per_kwp`, `p50_kwh_per_kwp`, `p90_kwh_per_kwp`), annual mean/P50/P90 kWh/kWp, years used, representative year, representative-year hourly filename and checksum/provenance fields.
- Produce `<city>_hourly_1kwp.csv.gz` for the representative year (closest to median annual yield), reindexed to a full calendar year on the same minute offset as the local timestamps (8,760 rows; 8,784 in a leap year), with missing boundary night hours zero-filled.
- Save `plots/<city>_forecast.png` showing the 10-year monthly profile with spread.
- Monthly profile values must be positive, months 1–12 in order, P50 ≤ P90, and monthly sums consistent with annual yield.
- Export a shared `profile_from_processed(...)` helper so exact re-simulation reuses identical profile-building logic without overwriting the reference profile by default.

### 6.5 Financial engine (`solar_common.py`, CLI `stage56_financial_roi.py`)

- Validate all inputs and raise `ValueError` on non-finite, wrong-type, out-of-range values (the API maps these to `422`).
- PM Surya Ghar subsidy: ₹30k ≤1 kWp, ₹60k ≤2 kWp, ₹78k ≤3 kWp, +₹9k per additional kWp up to 10 kWp (cap ₹1,41,000). State subsidy: configured per site (`fixed_rs + rs_per_kwp × kWp`, optional cap) or overridden with `state_subsidy_rs`; default zero. Total subsidy is PM Surya Ghar + state subsidy and net cost is clamped at 0.
- Energy charge: progressive slabs or usage-tier table selected by total monthly units; apply `per_unit_addon` per unit and `surcharge_pct` on energy charges. Fixed charges are excluded from savings.
- Blended tariff: average effective rate at a given usage, used for self-consumed bill savings, not for exports.
- Export credit: `exported_kwh × (effective export_rate_rs_per_kwh) × tariff_multiplier × net_metering_pct`, where `export_rate_rs_per_kwh` is the site's configured base (or request override), the tariff multiplier tracks escalation, and `net_metering_pct` is an eligibility multiplier defaulting to 1.0. No retail-tariff fraction is applied.
- Self-consumption: representative-year hourly generation scaled by system kWp vs a 24-value normalised load shape × monthly usage (or a 12-value Jan–Dec usage profile), aggregated per calendar month; optional generation factor for sensitivity runs. Fallback to monthly energy balance if no hourly profile.
- Projection over `horizon_years` (default 25): monthly generation = monthly kWh/kWp × kWp × generation factor × (1 − degradation)^(year−1); grid savings = bill(usage) − bill(max(usage − self-consumed, 0)); O&M = annual O&M × (1 + escalation)^(year−1) / 12 (default O&M = ₹750/kWp/yr); one-off inverter replacement in the configured year (default 12, ₹8,000/kWp; `null` disables).
- Outputs: payback month/readable/discounted years, net profit over horizon, NPV at the discount rate (monthly compounding equivalent), annual IRR from monthly IRR via bisection (or `null` when no sign change, never overflow), total/self-consumed/exported kWh, specific yield, CO₂ offset (0.82 kg/kWh) and tariff/export basis.
- Sensitivity (returned on the default report): low/base/high export-rate scenarios using each site's configured band (or override ± band) and a ranked one-at-a-time NPV tornado varying export rate, tariff escalation, discount rate, installed cost, degradation, monthly usage (±20%), generation (±10%) and O&M. Recursive scenario runs omit the sensitivity block.
- Exact sizing: optional `exact_sizing`/`--exact-sizing` loads or re-simulates a per-kWp profile via `sizing.py` (cached under `data/processed/sites/_resimulated/<city>_<kwp>kwp/`) and reports generation-basis metadata; default scales the reference profile linearly. Missing raw weather raises `ResimulationUnavailable` (API `503`, CLI exit code 2).
- CLI accepts `--city`, `--kwp`, `--install-cost`, `--monthly-usage`, `--monthly-profile`, `--load-profile`, `--export-rate`, `--state-subsidy`, `--net-metering-pct`, `--tariff-escalation`, `--discount-rate`, `--horizon-years`, `--degradation-rate`, `--annual-om`, `--om-escalation`, `--inverter-replacement-year`, `--inverter-replacement-cost`, `--no-inverter-replacement`, `--exact-sizing`, `--export-csv [path]`, `--export-xlsx [path]` and `--no-plot`; writes `data/processed/roi_analysis.csv` and `plots/roi_analysis.png` (2×3 panel plot with export scenarios and tornado).
- Reporting (`reporting.py`): CSV monthly cash-flow export, comparison CSV, multi-sheet Excel workbook (Summary, Annual, Monthly, Export scenarios, Sensitivity tornado) with filenames `solar_roi_<city>_<kwp>kwp_<horizon>yr.<ext>`.

### 6.6 API (`app.py`)

| Method | Path | Behaviour |
|---|---|---|
| GET | `/api/v1/health` | `200` with `status: ok` if the default city profile exists, else `503` with `degraded`; lists ready/missing profiles |
| GET | `/api/v1/sites` | `200` with sites, coordinates, profile readiness, tariff basis, export credit bands, state subsidy blocks, subsidy slabs, load profiles and finance defaults, disclaimer |
| POST | `/api/v1/roi-report` | `200` projection JSON including sensitivity; errors as below |
| POST | `/api/v1/compare` | `200` comparison rows + best NPV/IRR/payback/net profit for 2–6 complete ROI payloads under `systems` |
| POST | `/api/v1/roi-export?format=csv\|xlsx` | `200` attachment: monthly CSV or multi-sheet XLSX; `format` defaults to `csv`, `excel` aliases `xlsx`; filename in `X-Export-Filename` |
| GET | `/` | JSON index for API clients; HTML dashboard when `Accept` prefers `text/html` |

- Legacy aliases: `/health` → `/api/v1/health`, `/tariffs` → `/api/v1/sites`, `/roi-report` → `/api/v1/roi-report`.
- Request handling: non-JSON content type → `415`; malformed JSON → `400`; unknown/missing/invalid fields → `422` with `{error, fields:[{field,message}]}`; missing city profile or unavailable exact re-simulation → `503`; unexpected error → `500` generic message, traceback only in `logs/api.log`.
- Required: `system_kwp` (>0, ≤100), `install_cost_rs` (>0, ≤1e9), `monthly_usage_kwh` (0–1e6), `city` (configured key, trimmed/case-insensitive). Optional: `net_metering_pct` 0–1, `export_rate_rs_per_kwh` 0–20, `state_subsidy_rs` 0–1e6, `load_profile` (configured preset), `monthly_usage_profile_kwh` (12 non-negative values), `load_shape_hourly` (24 non-negative weights with positive sum), `tariff_escalation` 0–0.25, `discount_rate` 0–0.30, `horizon_years` integer 1–30, `degradation_rate` 0–0.05, `annual_om_rs` 0–1e7, `om_escalation` 0–0.25, `inverter_replacement_year` integer 1–30 or `null`, `inverter_replacement_cost_rs` 0–1e8, `exact_sizing` boolean. Unknown fields rejected.
- Dashboard: form with city select (live export-rate hint), system size, install cost (auto-filled at ₹45,000/kWp until edited), monthly usage, load profile, optional monthly usage profile, export-rate/state-subsidy overrides, exact-sizing checkbox, advanced assumptions, submit button, error display, KPI cards, inline SVG charts (cumulative cash flow with payback marker, monthly generation, export-rate sensitivity, NPV tornado), export-scenario and annual cash-flow tables, CSV/Excel download buttons and a 2–6 system comparison builder/table. Inline SVG favicon, no external JS/CSS dependencies.

### 6.7 Documentation and operations

- `README.md` documents current pipeline, numbers, API, CLI flags, Python 3.11+ requirement and limitations.
- `docs/openapi.yaml` is the OpenAPI 3.0 contract (v2.0.0) for canonical routes, aliases and schemas.
- `docs/solar_roi.postman_collection.json` provides ready requests (v2.0.0) including compare, export and validation error examples.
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
| Negative `monthly_usage_kwh`, `export_rate_rs_per_kwh`, `state_subsidy_rs` | `422` |
| Zero `monthly_usage_kwh` | Valid: no self-consumption savings, export credit only |
| `net_metering_pct = 0` | Valid: no export credit; generation unchanged |
| `load_profile` unknown / wrong type | `422` |
| `monthly_usage_profile_kwh` not 12 values or negative | `422`; valid 12 values override flat monthly usage |
| `load_shape_hourly` not 24 values, negative or all zero | `422`; valid weights are normalised and labelled `custom` |
| `export_rate_rs_per_kwh` override | Accepted 0–20; response marks `overridden: true`; low/base/high band centres on override |
| `system_kwp` > 10 | Valid up to 100 kWp; subsidy capped at ₹1,41,000 |
| Install cost below subsidy | Net cost clamped to 0; discounted payback starts at 0 and other metrics are computed normally |
| Extreme but valid assumptions with no payback | `payback_*` and `irr_annual_pct` are `null`, never a crash/overflow |
| Default system sizes | Generation scales linearly with kWp |
| `exact_sizing = true` without raw weather | `503` with actionable guidance on report/compare/export; explicit `false` uses reference profile |
| `compare` with fewer than 2 or more than 6 systems | `422` on `systems`; nested validation errors prefixed `systems[i].<field>` |
| `roi-export` bad format | `422` on `format` |
| Missing profile for a valid city | `503` with instruction to run stage 1 → 2 → 4 |
| Non-JSON content type | `415` |
| Invalid JSON body | `400` |
| Partial boundary year from UTC→IST conversion | Excluded from annual statistics; representative year reindexed to full 8,760/8,784 hours |
| No sign change in cash flows | IRR returns `null` |
| Horizon day/month boundary (Telangana, Tamil Nadu tiers) | Charge jumps at the tier threshold as in the DISCOM schedule |

## 8. Non-Functional Requirements

- **Determinism:** same config, profiles and inputs produce identical results; profiles carry checksums/provenance; sensitivity is deterministic and sorted by NPV swing.
- **Performance:** API request ~0.4 s including sensitivity using local profiles; synthetic test suite well under a minute offline; exact re-simulation is cached per city/kWp; pipeline runs city-by-city from CLI.
- **Robustness:** no 500s for client input errors; no stack traces in API responses; file/network failures logged.
- **Maintainability:** one financial engine (`project_system`) used by CLI and API; one config file; dependency ranges pinned in `requirements.txt`.
- **Portability:** Python 3.11+ on Windows/Linux/macOS (tested on 3.11).

## 9. Success Metrics

- `pytest` passes fully offline (synthetic tests) and with generated data (real-artifact tests).
- All 12 configured cities have generated profiles; health reports 12/12 ready.
- Real-artifact checks confirm Delhi raw weather is 87,672 UTC hours, processed data is local IST, coordinates match config, GHI matches raw, shading never increases power, each representative year has 8,760/8,784 rows, and exact re-simulation selects an inverter and caches its profile.
- Regression tests fail against each legacy bug: 45°N processed data, kWp ignored (3 vs 6 kWp identical), export credited as a tariff fraction, zero/string inputs, `generic` fallback, 2.0 escalation overflow, static dashboard, install-cost input bounds, missing favicon.
- Delhi defaults fall within plausible ranges: yield 1,300–1,750 kWh/kWp/yr, payback 2–6 years, annual IRR 5–60%; sensitivity low ≤ base ≤ high NPV.

## 10. Assumptions and Risks

- NASA POWER hourly data is reanalysis/satellite-derived; local microclimate and pollution may differ.
- Uniform 5° horizon shading understates complex urban skylines.
- Tariffs and export rates change frequently; several config notes flag indicative/secondary-source rates and add-ons that require re-verification. Export rates are surplus-settlement/buy-back values and do not model within-month retail netting, banking or year-end lapse; export-heavy cases may be conservative where netting applies.
- The load shape is a generic 24-hour profile (or user-supplied shape), not metered smart-meter data.
- By default inverter selection is based on the reference 6.0 kWp design and other sizes scale monthly energy linearly; exact per-system sizing is opt-in and requires raw weather.
- State subsidies default to zero unless a verified top-up is configured; central PM Surya Ghar slabs are encoded.

## 11. Out of Scope / Future Work

- Time-of-use (ToU) tariffs — intentionally deferred until verified state ToU schedules are added; no rates are fabricated.
- Financing/EMI and tax modelling.
- Measured horizon profiles and partial-shading simulation.
- Verified state top-up schedules and DISCOM-specific netting/banking/settlement rules.
- Multi-year weather scenarios (e.g. synthetic future years) and probabilistic Monte Carlo returns.
- Persistent API usage limits, authentication and container deployment.
