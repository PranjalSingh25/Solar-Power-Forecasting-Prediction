# Product Requirements Document — Solar ROI Predictor

**Status:** Implemented (v2.1.0)
**Last updated:** 2027-01-02
**Scope:** Indian residential rooftop solar (PM Surya Ghar, net metering, domestic DISCOM tariffs)

## 1. Problem

Homeowners in India receive solar quotes with confidently stated payback periods that are rarely reproducible. A useful answer must be specific to the site (irradiance, temperature, monsoon, latitude), the hardware (module, inverter, losses, shading), the household's consumption pattern, and the applicable DISCOM tariff, export and subsidy rules. Off-the-shelf calculators hide assumptions, use a single national yield, freeze tariffs, credit exports at the retail tariff, ignore degradation or inverter replacement, or accept nonsense inputs.

This product provides a transparent, reproducible, locally runnable calculator and API that answers: **given a city, system size, installed cost, monthly electricity use and load pattern, what are the monthly cash flows over the system's life, when does the investment pay back, and how much do export-rate and other assumptions move the answer?**

## 2. Goals

- Generate site-specific hourly PV output for the 12 configured Indian cities from real weather data (NASA POWER, 2016–2025 UTC).
- Make a city selection change the physical generation profile, not only the tariff.
- Apply physics-based losses and identify the exact weather file and coordinates behind every number.
- Use real, dated DISCOM slab/tier tariff schedules rather than a flat national tariff.
- Value exported surplus at each site's configured Rs/kWh export rate (with low/base/high bands), not a percentage of the retail tariff, and apply explicit settlement modes (hourly/monthly/annual net metering, monthly net billing) and surplus treatments (export rate, lapse, carry-forward).
- Model PM Surya Ghar subsidy, configurable state top-ups, panel degradation, escalating O&M, inverter replacement, hourly self-consumption against a load profile and optional seasonal usage profile.
- Model tariff components (per-unit add-on, surcharge, FAC, electricity duty, free units) and load-shape-weighted ToU deltas only where a sourced schedule is configured, with validated provenance, non-overlapping slots and optional seasonal month filters.
- Provide optional, disabled-by-default financing/EMI and business tax-depreciation views without changing the unlevered project result, and generic annual-net-metering bank/carry-forward caps and expiry for sourced rules.
- Attach source URL, verification date and confidence flags to tariff, export-credit, settlement and state-subsidy assumptions; surface them in responses, CLI and dashboard.
- Quantify uncertainty with low/base/high export-rate scenarios, a one-at-a-time NPV tornado and a historical-weather-year outcome distribution (P90 cautious / P50 / P10 upside per year) while keeping multi-year climatology as the base case.
- Expose a strict, well-documented JSON API and a usable browser dashboard that share one financial engine with the CLI, with side-by-side system comparison (including warnings and distribution percentiles) and CSV/Excel export for both single projections and comparisons.
- Support exact per-system pvlib re-simulation (auto-sized inverter, cached) as an opt-in alternative to linear kWp scaling, plus an auto mode that falls back with a visible warning when raw weather is unavailable.
- Support batch all-cities CLI runs with shared inputs and CSV/XLSX comparison output.
- Keep the test suite reliable offline using synthetic profiles, and validate real generated artifacts when present.

## 3. Non-goals

- Weather forecasting (the 10-year profile is a climatology, not a forecast).
- Site surveying, LiDAR horizon measurement, or CAD/roof layout design.
- Commercial/industrial, agricultural, or utility-scale solar economics.
- Prescriptive tax/financing advice or sourced loan/tax rates: optional EMI and depreciation tax-shield inputs are user assumptions, disabled by default; residential self-use systems generally cannot claim business accelerated depreciation.
- ToU schedules beyond sourced ones: only Pune/MSEDCL has a sourced daytime rebate encoded (9am-5pm, -Rs 0.85/kWh, source URL and date in config); rates are never fabricated for other cities.
- Unverified state top-ups or settlement rules: every block carries a source, verification date and confidence flag; low/medium confidence values remain clearly flagged and are not independently official-verified.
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
7. As an installer, I download a projection as CSV or a multi-sheet Excel workbook from the dashboard or `POST /api/v1/roi-export`, and download a comparison CSV/XLSX from the dashboard or `POST /api/v1/compare-export`.
8. As an installer, I double the system size and see generation and subsidy scale as expected; when I need inverter clipping accounted for, I opt into exact re-simulation, or use auto exact sizing which warns and falls back when raw weather is unavailable.
9. As an API consumer, I receive a structured `422` listing every invalid/missing/unknown field instead of a stack trace or a silent fallback, and non-fatal assumptions (e.g. exact-sizing fallback) appear in `warnings`.
10. As an operator, I can fetch/simulate/build profiles for one city or all cities, run the CLI across all cities in one command, and the API reports `503` if a profile or explicitly required raw weather is missing.
11. As an analyst, I see the site's settlement mode/surplus treatment and source provenance/confidence, and the historical-year P90 cautious / P50 / P10 upside distribution alongside the base-case result.
12. As a maintainer, I can run `pytest` offline and know the old bugs (wrong-location data, kWp ignored, free-form inputs, exploding IRR, generic city, static dashboard, export credited at retail tariff) cannot return.

## 6. Functional Requirements

### 6.1 Configuration (`config/config.json`)

- Single source of truth for API port, default city/system size, weather range/parameters/completeness threshold, system design (module, strings, modules per string, inverter selection mode, DC/AC target, tilt rule, azimuth, temperature model, horizon ring, loss percentages), forecast horizon/degradation, finance defaults, load profiles and per-site export/state-subsidy data.
- 12 sites only: `delhi`, `mumbai`, `bangalore`, `hyderabad`, `chennai`, `kolkata`, `pune`, `ahmedabad`, `jaipur`, `lucknow`, `chandigarh`, `bhopal`. No `generic` site.
- Each site defines name, latitude, longitude, altitude, timezone, tilt, azimuth, DISCOM, a tariff object with `effective_from`, `source`, `source_url`, `verified_on`, `confidence`, `note`, slab or usage-tier table, `per_unit_addon`, `surcharge_pct`, `fac_rs_per_kwh`, `duty_pct`, `free_units_kwh`, fixed charge and an optional sourced `tou` block; a `settlement` block (`mode`, `settlement_month`, `surplus_treatment`, `source`, `source_url`, `verified_on`, `confidence`, `note`); an `export_credit` block (`rate_rs_per_kwh`, `low_rs_per_kwh`, `high_rs_per_kwh`, `basis`, `source`, `note`, `source_url`, `verified_on`, `confidence`); and a `state_subsidy` block (`fixed_rs`, `rs_per_kwp`, `cap_rs`, `source`, `note`, `source_url`, `verified_on`, `confidence`, defaulting to zero).
- Settlement modes: `hourly_net_metering`, `monthly_net_metering`, `annual_net_metering`, `monthly_net_billing`; surplus treatments: `export_rate`, `lapse`, `carry_forward`. `lapse`/`carry_forward` and a non-null `settlement_month` apply only to `annual_net_metering`; other modes require `surplus_treatment: "export_rate"` and `settlement_month: null`. Invalid modes, treatments or mode/treatment combinations are rejected.
- ToU is enabled only where a sourced schedule exists (currently `pune`: 09:00-17:00, -Rs 0.85/kWh in FY 2026-27 from primary MERC Order Case 75 of 2025 dated 25 Mar 2026, Table 8, `https://merc.gov.in/wp-content/uploads/2026/03/MSEDCL-Order_75-of-2025_25032026.pdf`, high confidence); its delta is applied to energy charges weighted by the load shape.
- Tariff tables must be progressive, end in an open-ended slab (`upto_kwh: null`), and have strictly increasing finite breakpoints.
- Finance has `net_metering_pct: 1.0` (export eligibility multiplier), named 24-hour `load_profiles` (normalised to sum to 1), `default_load_profile: residential`, the legacy `load_shape_hourly` kept in sync, an optional `financing` block (`loan_fraction: 0`, `loan_interest_rate: 0`, `loan_tenure_years: 5`, disabled by default) and an optional `tax` block (`enabled: false`, `tax_rate`, `depreciation_rate`, `depreciation_basis`, provenance/confidence, disabled by default).
- Settlement blocks may optionally define annual-net-metering `bank_cap_kwh`, `carry_forward_expiry_months` and `annual_credited_export_cap_kwh`; these are generic framework fields, populated only when sourced (currently none per-state) and rejected on non-annual modes.
- Enabled ToU blocks require non-empty `source`, `source_url`, `verified_on`, `confidence` (low/medium/high) and a non-empty slot list with integer hours (0-23/1-24, start != end, midnight wrap supported), finite delta in Rs/kWh and no overlapping hours (optionally filtered by calendar `months` 1-12).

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
- Produce per-site `data/processed/sites/<city>.json` containing: coordinates and provenance, 12 monthly rows (`month`, `kwh_per_kwp`, `p50_kwh_per_kwp`, `p90_kwh_per_kwp`), annual mean/P50/P90 kWh/kWp, years used, representative year, representative-year hourly filename and checksum/provenance fields. P90 follows the solar exceedance convention: the cautious yield exceeded in 90% of historical years, i.e. the 10th percentile of the historical distribution (below P50).
- Produce `<city>_hourly_1kwp.csv.gz` for the representative year (closest to median annual yield), reindexed to a full calendar year on the same minute offset as the local timestamps (8,760 rows; 8,784 in a leap year), with missing boundary night hours zero-filled.
- Persist per-year hourly 1 kWp profiles to `<city>_hourly_1kwp_by_year.csv.gz` and record `yearly_hourly_file` plus `by_year_monthly_kwh_per_kwp` in site metadata so the financial engine can compute historical-weather-year outcomes.
- Save `plots/<city>_forecast.png` showing the 10-year monthly profile with spread.
- Monthly profile values must be positive, months 1–12 in order, P90 ≤ P50 (cautious exceedance P90), and monthly sums consistent with annual yield.
- Export a shared `profile_from_processed(...)` helper so exact re-simulation reuses identical profile-building logic without overwriting the reference profile by default.

### 6.5 Financial engine (`solar_common.py`, CLI `stage56_financial_roi.py`)

- Validate all inputs and raise `ValueError` on non-finite, wrong-type, out-of-range values (the API maps these to `422`).
- PM Surya Ghar subsidy: ₹30k ≤1 kWp, ₹60k ≤2 kWp, ₹78k ≤3 kWp, +₹9k per additional kWp up to 10 kWp (cap ₹1,41,000). State subsidy: configured per site (`fixed_rs + rs_per_kwp × kWp`, optional cap) or overridden with `state_subsidy_rs`; default zero. Total subsidy is PM Surya Ghar + state subsidy and net cost is clamped at 0.
- Energy charge: progressive slabs or usage-tier table selected by total monthly units; apply `per_unit_addon` per unit, `fac_rs_per_kwh` per unit, `free_units_kwh` waiver, then `surcharge_pct` and `duty_pct`; an optional sourced ToU delta is weighted by the 24-hour load shape and applied to the energy charge, with month-filtered slots applied only in their configured calendar months. Fixed charges are excluded from savings.
- Blended tariff: average effective rate at a given usage, used for self-consumed bill savings, not for exports.
- Settlement: exported units are handled by the site's settlement mode. Annual net metering banks exports as FIFO lots and draws them against later imports within the financial year, with leftover surplus at `settlement_month` credited at the export rate, lapsed or carried forward according to `surplus_treatment`. Optional annual-only caps/expiry are supported: `bank_cap_kwh` lapses oldest lots above the cap, `carry_forward_expiry_months` expires lots after the configured months, and `annual_credited_export_cap_kwh` caps credited export units per year (excess lapses). Monthly net metering settles each month and credits leftover monthly surplus at the export rate; hourly net metering credits every exported unit at the export rate; monthly net billing pays all generation at the export rate with no retail offset. Invalid settlement mode/treatment/cap combinations raise `ValueError`.
- Export credit core formula for credited surplus remains `exported_kwh × site_export_rate × tariff_multiplier × net_metering_pct`, where the eligible credited export units depend on settlement mode/treatment; retail-offset exports are valued at the avoided bill, and lapsed units earn zero.
- Self-consumption: representative-year hourly generation scaled by system kWp vs a 24-value normalised load shape × monthly usage (or a 12-value Jan–Dec usage profile), aggregated per calendar month; optional generation factor for sensitivity runs. Fallback to monthly energy balance if no hourly profile.
- Projection over `horizon_years` (default 25): monthly generation = monthly kWh/kWp × kWp × generation factor × (1 − degradation)^(year−1); grid savings = bill(usage) − bill(max(usage − self-consumed, 0)); O&M = annual O&M × (1 + escalation)^(year−1) / 12 (default O&M = ₹750/kWp/yr); one-off inverter replacement in the configured year (default 12, ₹8,000/kWp; `null` disables). NPV handles zero/lumpy cashflows without dividing by zero.
- Outputs: payback month/readable/discounted years, net profit over horizon, NPV at the discount rate (monthly compounding equivalent), annual IRR from monthly IRR via bisection (or `null` when no sign change, never overflow), total/self-consumed/exported kWh, retail-offset/credited/lapsed kWh, specific yield, CO₂ offset (0.82 kg/kWh) and financing/tax blocks and tariff/export/settlement basis with provenance and confidence.
- Optional financing: `loan_fraction` (0-1, default 0), `loan_interest_rate` (0-0.40, default 0), `loan_tenure_years` (integer 1-30, default 5) produce a reducing-balance monthly EMI (monthly rate = annual/12) on the post-subsidy net investment. Project `result` metrics remain unlevered for backward compatibility; a `financing` block reports principal, EMI, total interest/payment, horizon outstanding balance, upfront equity and `equity_result` (payback/NPV/IRR/net profit on upfront equity and monthly net savings minus EMI at the same discount rate). Monthly rows add `emi_rs`, `principal_rs`, `interest_rs`, `net_monthly_after_financing_rs` and `equity_cumulative_rs`.
- Optional tax/depreciation: `tax_enabled` (default false), `tax_rate` (0-0.60) and `depreciation_rate` (0-1) with configurable `finance.tax.depreciation_basis` (`net_investment` default or `install_cost`). Enabled requires positive rate and depreciation rate; annual WDV depreciation times tax rate is recognised as `tax_shield_rs` in month 12 of each year and in `result.tax_shield_total_rs`, with caveats that residential self-use systems generally cannot claim business depreciation and rates/eligibility are user assumptions.
- Sensitivity (returned on the default report): low/base/high export-rate scenarios using each site's configured band (or override ± band) and a ranked one-at-a-time NPV tornado varying export rate, tariff escalation, discount rate, installed cost, degradation, monthly usage (±20%), generation (±10%) and O&M. Recursive scenario runs omit the sensitivity block.
- Historical-year distribution: when per-year hourly profiles exist, the engine replays each historical weather year through the same projection and reports per-year outcomes plus P90 cautious / P50 median / P10 upside for NPV, payback, IRR, net profit, total kWh and specific yield, while the multi-year climatology remains the base case. Using the solar exceedance convention, P90 is the downside case for higher-is-better metrics (lower NPV/IRR/yield) and the longer payback for `payback_month`; P10 is the upside. Missing per-year profiles simply omit `yield_distribution`.
- Exact sizing: optional `exact_sizing`/`--exact-sizing` loads or re-simulates a per-kWp profile via `sizing.py` (cached under `data/processed/sites/_resimulated/<city>_<kwp>kwp/`) and reports generation-basis metadata; default scales the reference profile linearly. Missing raw weather raises `ResimulationUnavailable` (API `503`, CLI exit code 2). `auto_exact_sizing`/`--auto-exact-sizing` tries exact sizing and otherwise falls back to linear scaling with a visible warning; combining both flags is rejected.
- CLI accepts `--city`, `--kwp`, `--install-cost`, `--monthly-usage`, `--monthly-profile`, `--load-profile`, `--export-rate`, `--state-subsidy`, `--net-metering-pct`, `--tariff-escalation`, `--discount-rate`, `--horizon-years`, `--degradation-rate`, `--annual-om`, `--om-escalation`, `--loan-fraction`, `--loan-interest-rate`, `--loan-tenure-years`, `--tax-enabled`, `--tax-rate`, `--depreciation-rate`, `--inverter-replacement-year`, `--inverter-replacement-cost`, `--no-inverter-replacement`, `--exact-sizing`, `--auto-exact-sizing`, `--all-cities`, `--all-cities-csv [path]`, `--all-cities-xlsx [path]`, `--export-csv [path]`, `--export-xlsx [path]` and `--no-plot`; writes `data/processed/roi_analysis.csv` and `plots/roi_analysis.png` (2×4 panel plot with export scenarios, tornado, historical-year NPV distribution and settlement/provenance summary). `--all-cities` runs every configured city with shared inputs and writes `data/processed/roi_all_cities.csv`/`.xlsx`.
- Reporting (`reporting.py`): CSV monthly cash-flow export, comparison CSV/XLSX helpers, multi-sheet Excel workbook (Summary, Annual, Monthly, Export scenarios, Sensitivity tornado, Yield distribution, Yield percentiles) with filenames `solar_roi_<city>_<kwp>kwp_<horizon>yr.<ext>`; comparison filenames `solar_comparison_<city|Nsystems>.<ext>`.

### 6.6 API (`app.py`)

| Method | Path | Behaviour |
|---|---|---|
| GET | `/api/v1/health` | `200` with `status: ok` if the default city profile exists, else `503` with `degraded`; lists ready/missing profiles |
| GET | `/api/v1/sites` | `200` with sites, coordinates, profile readiness, tariff basis, export credit bands, state subsidy blocks, subsidy slabs, load profiles and finance defaults, disclaimer |
| POST | `/api/v1/roi-report` | `200` projection JSON including sensitivity; errors as below |
| POST | `/api/v1/compare` | `200` comparison rows + best NPV/IRR/payback/net profit for 2–6 complete ROI payloads under `systems`; rows include settlement mode, distribution percentiles and warnings |
| POST | `/api/v1/compare-export?format=csv\|xlsx` | `200` comparison attachment for 1–12 complete ROI payloads; `format` defaults to `csv`, `excel` aliases `xlsx`; filename in `X-Export-Filename` |
| POST | `/api/v1/roi-export?format=csv\|xlsx` | `200` attachment: monthly CSV or multi-sheet XLSX; `format` defaults to `csv`, `excel` aliases `xlsx`; filename in `X-Export-Filename` |
| GET | `/` | JSON index for API clients; HTML dashboard when `Accept` prefers `text/html` |

- Legacy aliases: `/health` → `/api/v1/health`, `/tariffs` → `/api/v1/sites`, `/roi-report` → `/api/v1/roi-report`.
- Request handling: non-JSON content type → `415`; malformed JSON → `400`; unknown/missing/invalid fields → `422` with `{error, fields:[{field,message}]}`; missing city profile or unavailable exact re-simulation → `503`; unexpected error → `500` generic message, traceback only in `logs/api.log`.
- Required: `system_kwp` (>0, ≤100), `install_cost_rs` (>0, ≤1e9), `monthly_usage_kwh` (0–1e6), `city` (configured key, trimmed/case-insensitive). Optional: `net_metering_pct` 0–1, `export_rate_rs_per_kwh` 0–20, `state_subsidy_rs` 0–1e6, `load_profile` (configured preset), `monthly_usage_profile_kwh` (12 non-negative values), `load_shape_hourly` (24 non-negative weights with positive sum), `tariff_escalation` 0–0.25, `discount_rate` 0–0.30, `horizon_years` integer 1–30, `degradation_rate` 0–0.05, `annual_om_rs` 0–1e7, `om_escalation` 0–0.25, `inverter_replacement_year` integer 1-30 or `null`, `inverter_replacement_cost_rs` 0-1e8, `loan_fraction` 0-1, `loan_interest_rate` 0-0.40, `loan_tenure_years` integer 1-30, `tax_enabled` boolean, `tax_rate` 0-0.60, `depreciation_rate` 0-1, `exact_sizing` boolean, `auto_exact_sizing` boolean (mutually exclusive with `exact_sizing`). `tax_enabled: true` requires positive effective `tax_rate` and `depreciation_rate`. Unknown fields rejected.
- Responses include `warnings` (non-fatal assumption/fallback notices), `yield_distribution` when per-year profiles exist, and settlement/provenance details in `result.tariff_basis` and `input.settlement_mode`. `/api/v1/sites` exposes settlement, tariff components/ToU and provenance/confidence per site.
- Dashboard: form with city select (live export-rate/settlement/confidence hint), system size, install cost (auto-filled at ₹45,000/kWp until edited), monthly usage, load profile, optional monthly usage profile, export-rate/state-subsidy overrides, exact-sizing and auto-exact-sizing checkboxes, advanced assumptions, submit button, error display, warnings box, KPI cards, inline SVG charts (cumulative cash flow with payback marker, monthly generation, export-rate sensitivity, NPV tornado, historical-year yield distribution), export-scenario, historical distribution and annual cash-flow tables, single report and comparison CSV/Excel download buttons (comparison export API accepts 1–12 systems) and a 2–6 system comparison builder/table. Inline SVG favicon, no external JS/CSS dependencies.

### 6.7 Documentation and operations

- `README.md` documents current pipeline, numbers, API, CLI flags, Python 3.11+ requirement and limitations.
- `docs/openapi.yaml` is the OpenAPI 3.0 contract (v2.1.0) for canonical routes, aliases and schemas.
- `docs/solar_roi.postman_collection.json` provides ready requests (v2.1.0) including compare, comparison export and validation error examples.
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
| Zero `monthly_usage_kwh` | Valid: no self-consumption savings; settlement still determines whether exports are credited, lapsed or carried |
| Annual net metering settlement month | Export credits appear only in the settlement month for leftover banked surplus |
| Surplus treatment `lapse` / `carry_forward` | Valid only with annual net metering: lapsed units earn zero; carry-forward leaves a bank balance with no cash credit. Other modes reject these treatments and any `settlement_month`. |
| Invalid settlement mode/treatment | `ValueError` at engine/config boundary (API `422`/`500` per validation path) |
| `net_metering_pct = 0` | Valid: no export credit; generation unchanged |
| `load_profile` unknown / wrong type | `422` |
| `monthly_usage_profile_kwh` not 12 values or negative | `422`; valid 12 values override flat monthly usage |
| `load_shape_hourly` not 24 values, negative or all zero | `422`; valid weights are normalised and labelled `custom` |
| `export_rate_rs_per_kwh` override | Accepted 0-20; response marks `overridden: true`, source as request override, confidence `override`, and bands centred on the override while using the site low/high band |
| `system_kwp` > 10 | Valid up to 100 kWp; subsidy capped at ₹1,41,000 |
| Install cost below subsidy | Net cost clamped to 0; discounted payback starts at 0 and other metrics are computed normally |
| Extreme but valid assumptions with no payback | `payback_*` and `irr_annual_pct` are `null`, never a crash/overflow |
| Default system sizes | Generation scales linearly with kWp |
| `exact_sizing = true` without raw weather | `503` with actionable guidance on report/compare/export; explicit `false` uses reference profile |
| `auto_exact_sizing = true` without raw weather | Success using reference profile plus `warnings` entry `exact_sizing_fallback`; CLI exit code 0 |
| Both `exact_sizing` and `auto_exact_sizing` true | `422` (API/CLI argument error) |
| `compare` with fewer than 2 or more than 6 systems | `422` on `systems`; nested validation errors prefixed `systems[i].<field>` |
| `compare-export` with fewer than 1 or more than 12 systems | `422` on `systems`; nested validation errors prefixed `systems[i].<field>` |
| `roi-export` / `compare-export` bad format | `422` on `format` |
| Missing per-year hourly profile | Base projection succeeds; `yield_distribution` is omitted rather than fabricated |
| Historical distribution percentiles | Base case remains multi-year climatology; solar exceedance P90 (cautious/downside), P50 and P10 (upside) computed across available historical weather years; cautious payback is the longer value |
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
- Tariffs and export rates change frequently; several config notes flag indicative/secondary-source rates and add-ons that require re-verification. Settlement is modelled through the configured hourly/monthly/annual net-metering or net-billing mode plus surplus treatment, but individual DISCOM caps and detailed banking/time-slot rules may differ; check the settlement source and confidence in responses/config.
- The load shape is a generic 24-hour profile (or user-supplied shape), not metered smart-meter data.
- By default inverter selection is based on the reference 6.0 kWp design and other sizes scale monthly energy linearly; exact per-system sizing is opt-in and requires raw weather; `auto_exact_sizing` degrades gracefully with a warning.
- State subsidies default to zero unless a verified top-up is configured; central PM Surya Ghar slabs are encoded.
- Provenance is only as good as the checked sources: several tariff/export/settlement blocks carry `low`/`medium` confidence and secondary-source URLs; they are not all independently official-verified and should be re-checked against current DISCOM orders. Only Pune has a sourced ToU block. Primary/official checks now cover Pune ToD (MERC Case 75 of 2025), the Maharashtra FY 2026-27 rooftop surplus tariff (MERC Case 1/SM/2026) and 2026 rooftop banking rules, Tamil Nadu domestic net-metering lapse/net-feed-in structure (TNERC Order No. 8 of 2021 and TANGEDCO instructions), Rajasthan net-metering/net-billing formulas and settlement period (JVVNL JPR-5-1219 dated 30/12/2025), and Madhya Pradesh settlement/buy-out mechanics (MPERC RG-39(II) of 2024). Remaining caveats: Tamil Nadu's 2021 order control period ended 31.03.2023; Rajasthan/Madhya Pradesh numeric buy-out rates are secondary estimates; MERC's size-dependent 2026 settlement rules are approximated by the single site-level annual baseline.
- Settlement rules are simplified structural models (e.g. annual bank draws monthly residual imports, settlement month credit/lapse/carry) with generic annual cap/FIFO expiry support, but per-state cap/expiry values are not populated unless sourced, monthly-credit mechanics may differ from annual netting, and size-dependent or time-slot banking nuances are not fully modelled.
- Financing/EMI and tax-shield results are user assumptions (disabled by default). The 40% WDV solar depreciation and business/profession-use condition are checked against Income-tax Rules, 2026 Rule 25(1) and Appendix I on incometaxindia.gov.in, but tax rate, cost basis, eligibility and business-use conditions remain user assumptions; residential self-use systems generally cannot claim it — verify with a tax adviser.
- Historical-weather-year distribution reuses the 2016–2025 weather years and does not model future climate or policy changes; these are scenario outcomes, not forecasts.

## 11. Out of Scope / Future Work

- Additional ToU schedules beyond the sourced Pune/MSEDCL block; no rates are fabricated for other cities.
- Sourced/prescriptive loan or tax rates: financing and tax-shield models exist as optional user assumptions, disabled by default, and are not financial/tax advice.
- Measured horizon profiles and partial-shading simulation.
- Verified state top-up schedules and independent official verification of all low/medium confidence tariff/export/settlement sources.
- Per-state DISCOM settlement caps/expiry values, size-dependent settlement tiers (e.g. MERC 2026 below/above 3 kW) and time-slot banking beyond the generic framework: fields exist but values are populated only when sourced.
- Synthetic future-weather scenarios and probabilistic Monte Carlo returns.
- Persistent API usage limits, authentication and container deployment.
