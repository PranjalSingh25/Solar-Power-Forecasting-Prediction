# PRD — Solar ROI Predictor

| Field | Value |
|---|---|
| Product | Solar ROI Predictor — a solar investment calculator for the Indian residential market |
| Repository | `Solar-Power-Forecasting-Prediction` |
| Author | Pranjal Singh |
| Status | Portfolio PRD, written retrospectively on 21 December 2026 from the repository's verified outputs |
| Evidence base | `README.md`, the pipeline stages, `app.py`, `tests/` in this repository |

**Note on timing.** This document states the problem, users, requirements, edge cases and success metrics in a product-spec format. The build predates the document and every figure below comes from the repository. All results quoted are for the canonical run: New Delhi (28.61 N, 77.20 E), 6 kWp, Rs 2,70,000 installed cost.

---

## 1. Problem

A homeowner in India is told solar is a long-term investment that will pay back in "X years". X is usually a guess. Four things move payback by years and none of them appears in a brochure:

1. **Shading.** A water tank or a neighbouring building can cut output by 30–50% during peak hours; most calculators assume a clear roof.
2. **Weather is seasonal.** Delhi in January generates roughly 40% less than Delhi in June. An annual average hides the months where generation barely covers consumption.
3. **Tariff escalation.** DISCOMs have raised tariffs by 5–7% a year for a decade. A calculator that freezes today's tariff underestimates lifetime savings by lakhs.
4. **Degradation and subsidy.** Panels lose about 0.5% a year, and PM Surya Ghar pays Rs 30,000 to Rs 1,05,000 depending on system size; generic tools ignore both.

The homeowner's real question is: *is this worth it for my roof, and exactly when do I get my money back?*

## 2. Goals and non-goals

**Goals**
- Replace a rule-of-thumb payback with a location-specific number built from hourly weather and panel physics.
- Treat the rooftop as an investment: payback, ten-year net profit, IRR and a monthly cash-flow schedule.
- Apply the scheme rules a homeowner actually faces: subsidy slabs, tariff escalation, net-metering credit, O&M.
- Serve two audiences from one engine: a visual report for a homeowner and a JSON API for a B2B partner.

**Non-goals**
- A site survey or engineering design. This is a pre-survey estimate, not a proposal.
- Global financial rules. The physics works anywhere; tariffs, subsidies and net metering are India-specific.
- Finance advisory or tax advice.

## 3. Users and jobs

| User | Job to be done |
|---|---|
| **Homeowner** (primary) | Decide whether to buy rooftop solar and compare its return against a fixed deposit or SIP |
| **Installer or partner** (secondary) | Quote a location-specific number through an API instead of a national average |
| **Analyst or reviewer** (tertiary) | Reproduce the model and see its assumptions |

## 4. User stories

| # | Story | Acceptance |
|---|---|---|
| U1 | As a homeowner, I want payback, ten-year profit and IRR for my city and system size, so I can compare solar with any other investment | 6 kWp Delhi, Rs 2,70,000 installed: payback 2 years 5 months, 10-year net profit Rs 6,83,732, IRR 53.0% |
| U2 | As a homeowner, I want the PM Surya Ghar subsidy and my net cost applied automatically, so I see the real cash outlay | Rs 1,05,000 subsidy; Rs 1,65,000 net investment |
| U3 | As a homeowner, I want generation to follow my local weather and roof, not a national average | 5+ years of hourly NASA POWER data; pvlib ModelChain with tilt, orientation and horizon shading |
| U4 | As a homeowner, I want to see winter against summer, so I am not surprised by a weak month | Monthly output profile; 8,838 kWh in year 1 falling to 8,448 kWh in year 10 with 0.5%/yr degradation |
| U5 | As a partner, I want a JSON API with the same numbers and the monthly cash flows, so I can embed it in my own tool | `POST /roi-report` returns inputs, subsidy, result and 120 monthly rows |
| U6 | As a homeowner, I want a readable report in the browser rather than raw JSON | Browser visits get an HTML report; API calls still get JSON |
| U7 | As a reviewer, I want to check the assumptions and known limits | Assumption table in the README; 29 pytest cases |

## 5. Requirements

**Functional**
- **Weather (stage 1):** fetch hourly NASA POWER data (GHI, DNI, DHI, temperature, wind speed) for a latitude, longitude and year range; 5+ years used.
- **Physics (stage 2):** pvlib ModelChain with panel model, inverter, roof tilt, orientation and horizon-based shading; hourly AC power.
- **Forecast (stage 4):** average hourly output by month across all years into a 12-month climatology; tile it across 10 years with 0.5%/yr degradation; 120 months of projected generation.
- **Finance (stage 56):** DISCOM tariff by city; 6%/yr escalation; PM Surya Ghar subsidy slabs; net-metering credit; O&M; month-by-month crossover scan for payback; 10-year profit; IRR; CO2 offset.
- **Cities:** 13 supported (Delhi, Mumbai, Bangalore, Hyderabad, Chennai, Kolkata, Pune, Ahmedabad, Jaipur, Lucknow, Chandigarh, Bhopal, generic).
- **API (Flask):** `GET /health`, `GET /tariffs`, `POST /roi-report`; result includes `payback_readable`, `net_profit_10yr_rs`, `irr_annual_pct`, `total_10yr_kwh`, `co2_saved_tonnes` and `monthly_cashflow`.
- **Report:** rendered HTML for browsers; JSON for API clients.
- **Assumption table** published in the README: panel degradation 0.5%/yr; tariff escalation 6%/yr; system cost Rs 45,000/kWp; O&M Rs 750/kWp/yr; net-metering credit 80% of retail tariff; subsidy slabs; CO2 factor 0.82 kg/kWh.

**Non-functional**
- 29 pytest cases; CI badge in the repo.
- No secrets in the repo; weather data cached under `data/`; API returns JSON for non-browser clients.

## 6. Edge cases and how the product handles them

| Edge case | Handling |
|---|---|
| Shading from a water tank or adjacent building | Horizon-based shading in the physics step; a uniform 5-degree obstruction angle is the documented approximation |
| Roof not facing the ideal azimuth or at a non-standard tilt | Tilt and orientation are simulation inputs, not fixed constants |
| Winter vs summer generation | Monthly climatology tiled over 10 years, so the weak months are visible |
| Rising DISCOM tariffs | 6%/yr escalation applied to the base tariff; assumption stated and sourced |
| Subsidy depends on system size | Slab table: ≤1 kWp Rs 30,000; ≤2 kWp Rs 60,000; ≤3 kWp Rs 78,000; 3–10 kWp Rs 78,000 + Rs 9,000/kWp |
| Generation exceeds consumption | Net-metering credit applied at 80% of retail tariff |
| City not in the list | `generic` profile; `GET /tariffs` lists what is supported |
| Results are modelled, not metered | README states real-world output may be 5–15% below projections (soiling, partial shading, inverter faults); payback is a simulation |
| Market outside India | Physics works globally; financial model would need local rules |

## 7. Wireframe — browser report and API

```
BROWSER REPORT (GET /)                         API (POST /roi-report)
+--------------------------------------+       +------------------------------------+
| Solar ROI — [city], [system] kWp     |       | { input: {...}, subsidy: {...},    |
+--------------------------------------+       |   result: { payback_readable,      |
| Payback   2 yr 5 mo | IRR   53.0%    |       |     net_profit_10yr_rs,            |
| Net cost  Rs 1.65L  | Profit Rs 6.84L|       |     irr_annual_pct,                |
+--------------------------------------+       |     total_10yr_kwh,                |
| 10-year generation chart (kWh / yr)  |       |     co2_saved_tonnes },            |
+--------------------------------------+       |   monthly_cashflow: [120 rows] }   |
| Monthly cash-flow table / chart      |       +------------------------------------+
+--------------------------------------+
```

## 8. Success metrics

| Metric | Target | Outcome (6 kWp, Delhi) |
|---|---|---|
| Payback | Month-accurate crossover, not rounded years | 2 years 5 months |
| 10-year net profit | In rupees, after subsidy | Rs 6,83,732 |
| IRR | Annual, after subsidy | 53.0% |
| Generation | Hourly physics, degraded annually | 8,838 kWh in year 1 → 8,448 in year 10; 86,421 kWh over 10 years |
| CO2 offset | Reported | 70.9 tonnes over 10 years |
| Tests | Pipeline covered | 29 passed |

## 9. Risks and limitations (stated, not hidden)

- **Simulated, not measured.** Output comes from pvlib, not a metered installation; real generation may be 5–15% lower.
- **Approximate horizon.** A uniform 5-degree obstruction angle; real urban horizons are irregular and need a survey or LiDAR.
- **India-specific finance.** Tariffs, subsidy and net metering would need adaptation elsewhere.
- **Assumption sensitivity.** Payback depends heavily on tariff escalation and subsidy eligibility; both are displayed.
- **The pipeline was built with GenAI coding tools**; the owner drove the build, set the assumptions and the acceptance bar (29 tests).

## 10. What would come next

- Site-level shading from a roof photo or a LiDAR profile.
- Degradation and soiling by dust class rather than a flat 0.5%/yr.
- A second state of the model: compare financing a system through a loan against paying upfront.
- A single results file as the source of truth so the README's illustrated figure can never drift from the API output.
