"""Stage 5+6 — Financial Model & ROI (CLI wrapper around solar_common.project_system).

All money math lives in ``solar_common.project_system`` so the CLI and the
Flask API return identical numbers. This script loads a site profile built by
Stage 4, runs the projection, writes ``data/processed/roi_analysis.csv`` and
the plot, prints the summary, and can optionally export CSV or Excel reports.
Pass ``--exact-sizing`` to re-run pvlib for the requested kWp with auto-sized
inverter clipping instead of linearly scaling the reference profile.

Usage:
    python stage56_financial_roi.py --city delhi --kwp 6 --install-cost 270000 --monthly-usage 450
    python stage56_financial_roi.py --help
    python stage56_financial_roi.py            # interactive prompts
"""
from __future__ import annotations

import argparse
import logging
import os
import sys
from dataclasses import dataclass
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from reporting import write_comparison_export, write_export
from solar_common import (
    BASE_DIR,
    city_key,
    comparison_row,
    get_site,
    load_config,
    project_system,
)
from sizing import ResimulationUnavailable, resolve_profile

DATA_DIR = BASE_DIR / "data"
PROCESSED_DIR = Path(os.environ.get("SOLAR_PROCESSED_DIR", DATA_DIR / "processed"))
PLOT_DIR = BASE_DIR / "plots"
LOG_DIR = BASE_DIR / "logs"
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
PLOT_DIR.mkdir(exist_ok=True)
LOG_DIR.mkdir(exist_ok=True)

ROI_CSV = PROCESSED_DIR / "roi_analysis.csv"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler(LOG_DIR / "stage56_roi.log", mode="a", encoding="utf-8"),
        logging.StreamHandler(sys.stdout),
    ],
)
log = logging.getLogger("stage56")

_OPTIONAL_FIELDS = (
    "net_metering_pct", "annual_om_rs", "tariff_escalation", "discount_rate",
    "horizon_years", "degradation_rate", "om_escalation",
    "inverter_replacement_year", "inverter_replacement_cost_rs",
    "export_rate_rs_per_kwh", "state_subsidy_rs", "load_profile",
    "monthly_usage_profile_kwh",
    "loan_fraction", "loan_interest_rate", "loan_tenure_years",
    "tax_enabled", "tax_rate", "depreciation_rate",
)


@dataclass
class SystemSpec:
    system_kwp: float
    install_cost_rs: float
    city: str = "delhi"
    monthly_usage_kwh: float = 300.0
    # None means "use the default from config/config.json"
    net_metering_pct: float | None = None
    annual_om_rs: float | None = None
    tariff_escalation: float | None = None
    discount_rate: float | None = None
    horizon_years: int | None = None
    degradation_rate: float | None = None
    om_escalation: float | None = None
    inverter_replacement_year: int | None = None
    inverter_replacement_cost_rs: float | None = None
    disable_inverter_replacement: bool = False
    export_rate_rs_per_kwh: float | None = None
    state_subsidy_rs: float | None = None
    load_profile: str | None = None
    monthly_usage_profile_kwh: list[float] | None = None
    loan_fraction: float | None = None
    loan_interest_rate: float | None = None
    loan_tenure_years: int | None = None
    tax_enabled: bool | None = None
    tax_rate: float | None = None
    depreciation_rate: float | None = None
    exact_sizing: bool = False
    auto_exact_sizing: bool = False


def compute_roi(spec: SystemSpec, config: dict | None = None,
                sites_dir: str | Path | None = None, write_csv: bool = True) -> dict:
    """Run the shared projection for ``spec`` using the site's generated profile."""
    config = config or load_config()
    city = city_key(spec.city)
    profile, sizing_warnings = resolve_profile(
        city, spec.system_kwp, config, sites_dir,
        exact_sizing=spec.exact_sizing,
        auto_exact_sizing=spec.auto_exact_sizing,
    )

    kwargs = {
        "config": config,
        "city": city,
        "system_kwp": spec.system_kwp,
        "install_cost_rs": spec.install_cost_rs,
        "monthly_usage_kwh": spec.monthly_usage_kwh,
        "monthly_profile": profile["monthly"],
        "hourly_kwh_per_kwp": profile["hourly"],
        "yearly_hourly_profiles": profile.get("yearly_hourly"),
        "site_meta": profile["meta"],
    }
    for field in _OPTIONAL_FIELDS:
        value = getattr(spec, field)
        if value is not None:
            kwargs[field] = value
    if spec.disable_inverter_replacement:
        kwargs["inverter_replacement_year"] = None

    projection = project_system(**kwargs)
    if sizing_warnings:
        projection["warnings"] = list(projection.get("warnings", [])) + sizing_warnings
    df = pd.DataFrame(projection["monthly_cashflow"])
    if write_csv:
        df.to_csv(ROI_CSV, index=False)
        log.info("ROI analysis saved -> %s", ROI_CSV)
    projection["monthly_df"] = df

    s = projection["result"]
    log.info("ROI summary: city=%s kwp=%s net_cost=%.0f payback_months=%s irr=%s npv=%.0f",
             city, spec.system_kwp, projection["subsidy"]["net_investment_rs"],
             s["payback_month"], s["irr_annual_pct"], s["npv_rs"])
    return projection


def plot_roi(result: dict) -> Path:
    df = result["monthly_df"]
    inp = result["input"]
    res = result["result"]

    fig, axes = plt.subplots(2, 4, figsize=(25, 10))
    fig.suptitle(
        f"Solar ROI Analysis - {inp['system_kwp']:.2f} kWp in {inp['site']['name']} "
        f"({res['horizon_years']}-year horizon)",
        fontsize=14, fontweight="bold",
    )
    axes = axes.ravel()

    # 1. Year-1 monthly generation
    ax = axes[0]
    first = df[df["year"] == 1].set_index("month").reindex(range(1, 13))
    ax.bar(range(1, 13), first["kwh_generated"].to_numpy(), color="steelblue", alpha=0.85)
    ax.set_xticks(range(1, 13))
    ax.set_xticklabels(["Jan", "Feb", "Mar", "Apr", "May", "Jun",
                        "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"], fontsize=9)
    ax.set_title(f"Year-1 Monthly Generation (kWh) - {res['specific_yield_kwh_per_kwp']:.0f} kWh/kWp/yr")
    ax.set_ylabel("kWh")
    ax.grid(True, axis="y", alpha=0.3)

    # 2. Cumulative cash flow
    ax = axes[1]
    net_cost = result["subsidy"]["net_investment_rs"]
    profit = df["cumulative_rs"] - net_cost
    ax.axhline(0, color="black", linewidth=0.8, linestyle="--")
    ax.plot(df["month_idx"], profit, color="#2980b9", linewidth=2, label="Cumulative net cash flow")
    ax.fill_between(df["month_idx"], profit, 0, where=(profit >= 0), alpha=0.25, color="green", label="Profit zone")
    ax.fill_between(df["month_idx"], profit, 0, where=(profit < 0), alpha=0.2, color="red", label="Loss zone")
    if res["payback_month"]:
        ax.axvline(res["payback_month"], color="orange", linewidth=2,
                   label=f"Breakeven: month {res['payback_month']} ({res['payback_readable']})")
    ax.set_title(f"Cumulative Cash Flow (Rs) | NPV @ {inp['discount_rate'] * 100:.1f}% = Rs {res['npv_rs']:,.0f}")
    ax.set_xlabel("Month")
    ax.set_ylabel("Rs")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    # 3. Export-rate low/base/high scenarios
    ax = axes[2]
    scenarios = result.get("sensitivity", {}).get("export_compensation", {}).get("scenarios", [])
    if scenarios:
        labels = [f"{s['case'].title()}\nRs {s['export_rate_rs_per_kwh']:.2f}" for s in scenarios]
        values = [s["npv_rs"] for s in scenarios]
        colors = ["#e67e22", "#2e86c1", "#27ae60"][:len(values)]
        ax.bar(labels, values, color=colors, alpha=0.88)
        ax.set_title(f"Export Rate Sensitivity ({res['horizon_years']}-yr NPV, Rs)")
        for i, v in enumerate(values):
            ax.text(i, v, f"{v / 1e5:.1f}L", ha="center", va="bottom", fontsize=9)
    else:
        ax.text(0.5, 0.5, "Sensitivity not available", ha="center", va="center")
        ax.set_title("Export Rate Sensitivity")
    ax.set_ylabel("NPV (Rs)")
    ax.grid(True, axis="y", alpha=0.3)

    # 4. Monthly net savings for the first 24 months
    ax = axes[3]
    first24 = df[df["month_idx"] <= 24]
    colors = ["#2ecc71" if v > 0 else "#e74c3c" for v in first24["net_monthly_rs"]]
    ax.bar(first24["month_idx"], first24["net_monthly_rs"], color=colors, alpha=0.85)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_title("Monthly Net Savings - First 24 Months (Rs)")
    ax.set_xlabel("Month")
    ax.set_ylabel("Rs")
    ax.grid(True, axis="y", alpha=0.3)

    # 5. Annual gross savings vs O&M and replacement costs
    ax = axes[4]
    annual = df.groupby("year").agg(
        savings=("grid_savings_rs", "sum"),
        export=("export_credit_rs", "sum"),
        om=("om_cost_rs", "sum"),
        replacement=("replacement_cost_rs", "sum"),
    )
    x = annual.index.to_numpy()
    ax.bar(x, annual["savings"] + annual["export"], color="steelblue", alpha=0.85, label="Bill savings + export credit")
    ax.bar(x, annual["om"] + annual["replacement"], bottom=annual["savings"] + annual["export"],
           color="salmon", alpha=0.9, label="O&M + inverter replacement")
    ax.set_title("Annual Savings vs Costs (Rs)")
    ax.set_xlabel("Year")
    ax.set_ylabel("Rs")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(fontsize=8)

    # 6. NPV tornado chart
    ax = axes[5]
    tornado = result.get("sensitivity", {}).get("tornado", [])
    base_npv = result.get("sensitivity", {}).get("base_npv_rs", res["npv_rs"])
    if tornado:
        rows = list(reversed(tornado[:8]))
        y = np.arange(len(rows))
        lows = [r["npv_low_rs"] for r in rows]
        highs = [r["npv_high_rs"] for r in rows]
        lefts = [min(a, b) for a, b in zip(lows, highs)]
        widths = [abs(b - a) for a, b in zip(lows, highs)]
        ax.barh(y, widths, left=lefts, color="#5dade2", alpha=0.88, height=0.6)
        ax.axvline(base_npv, color="#c0392b", linewidth=1.5, linestyle="--", label="Base NPV")
        ax.set_yticks(y)
        ax.set_yticklabels([r["label"] for r in rows], fontsize=8)
        ax.set_title("NPV Sensitivity Tornado (Rs)")
        ax.set_xlabel("NPV (Rs)")
        ax.tick_params(axis="x", labelsize=8)
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v / 1e5:.1f}L"))
        ax.legend(fontsize=8, loc="lower right")
    else:
        ax.text(0.5, 0.5, "Sensitivity not available", ha="center", va="center")
        ax.set_title("NPV Sensitivity Tornado")
    ax.grid(True, axis="x", alpha=0.3)

    # 7. Historical weather-year outcome distribution (NPV by year + P10/P50/P90)
    ax = axes[6]
    dist = result.get("yield_distribution") or {}
    outcomes = dist.get("outcomes") or []
    if outcomes:
        labels = [str(o["year"]) for o in outcomes]
        npvs = [float(o["npv_rs"]) / 1e5 for o in outcomes]
        ax.bar(labels, npvs, color="#8e6bbf", alpha=0.85)
        pct = (dist.get("percentiles") or {}).get("npv_rs") or {}
        colors = {"p10": "#c0392b", "p50": "#2980b9", "p90": "#27ae60"}
        labels = {"p10": "P10 (upside)", "p50": "P50", "p90": "P90 (cautious)"}
        for key in ("p10", "p50", "p90"):
            if pct.get(key) is not None:
                ax.axhline(float(pct[key]) / 1e5, color=colors[key], linestyle="--",
                           linewidth=1.2, label=labels[key])
        ax.set_title("Historical-year NPV by Weather Year (Rs lakh)")
        ax.set_ylabel("NPV (Rs lakh)")
        ax.tick_params(axis="x", labelsize=8)
        ax.legend(fontsize=7)
    else:
        ax.text(0.5, 0.5, "Historical distribution not available", ha="center", va="center")
        ax.set_title("Historical-year NPV distribution")
    ax.grid(True, axis="y", alpha=0.3)

    # 8. Settlement / provenance summary
    ax = axes[7]
    ax.axis("off")
    basis = res.get("tariff_basis", {})
    settlement = basis.get("settlement") or {}
    dist_pct = (result.get("yield_distribution") or {}).get("percentiles") or {}
    npv_pct = dist_pct.get("npv_rs") or {}
    tou = basis.get("tou")
    lines = [
        f"Settlement: {settlement.get('mode', inp.get('settlement_mode', 'n/a'))}",
        f"Surplus: {settlement.get('surplus_treatment', 'n/a')}",
        f"Confidence: {settlement.get('confidence', 'unverified')}",
        f"Tariff confidence: {basis.get('confidence', 'unverified')}",
        f"ToU: {'configured' if tou else 'not applied'}",
        f"NPV P90(cautious)/P50/P10(upside) (Rs): {npv_pct.get('p90', 'n/a')} / "
        f"{npv_pct.get('p50', 'n/a')} / {npv_pct.get('p10', 'n/a')}",
    ]
    for warning in result.get("warnings", []):
        lines.append("WARNING: " + warning.get("message", ""))
    ax.text(0.0, 1.0, "\n".join(lines), va="top", ha="left", fontsize=8, wrap=True)

    fig.tight_layout()
    out_path = PLOT_DIR / "roi_analysis.png"
    fig.savefig(out_path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    log.info("ROI plot saved -> %s", out_path)
    return out_path


def print_summary(result: dict) -> None:
    inp = result["input"]
    sub = result["subsidy"]
    r = result["result"]
    site = inp["site"]
    export_info = r["tariff_basis"].get("export_credit", {})
    settlement = r["tariff_basis"].get("settlement", {})
    dist = result.get("yield_distribution") or {}
    dist_pct = (dist.get("percentiles") or {})

    print("\n" + "=" * 68)
    print("  SOLAR ROI ANALYSIS REPORT")
    print("=" * 68)
    print(f"  Site:                  {site['name']} ({site['lat']:.4f}, {site['lon']:.4f})")
    print(f"  System size:           {inp['system_kwp']:.2f} kWp")
    print(f"  Generation basis:      {site.get('generation_basis', 'reference_profile')} "
          f"(reference {site.get('system_kwp_ref', 'n/a')} kWp)")
    if site.get("generation_basis") == "resimulated":
        print(f"  Inverter / DC-AC:      {site.get('inverter')} (paco {site.get('inverter_paco_w')} W, "
              f"ratio {site.get('dc_ac_ratio')})")
    print(f"  Install cost:          Rs {inp['install_cost_rs']:,.0f}")
    print(f"  PM Surya Ghar subsidy: Rs {sub['pm_surya_ghar_rs']:,.0f}")
    subsidy_basis = sub.get("state_subsidy_basis") or {}
    print(f"  State subsidy:         Rs {sub['state_subsidy_rs']:,.0f} "
          f"(confidence: {subsidy_basis.get('confidence', 'unverified')})")
    print(f"  Net investment:        Rs {sub['net_investment_rs']:,.0f}")
    financing = result.get("financing") or {}
    tax = result.get("tax") or {}
    if financing.get("enabled"):
        print(f"  Loan/EMI:              Rs {financing['loan_principal_rs']:,.0f} at "
              f"{financing['loan_interest_rate'] * 100:.1f}% for {financing['loan_tenure_years']} yr | "
              f"EMI Rs {financing['monthly_emi_rs']:,.0f}/month | upfront equity "
              f"Rs {financing['upfront_equity_rs']:,.0f}")
        eq = financing.get("equity_result") or {}
        print(f"  Equity payback/NPV:    {eq.get('payback_readable', 'n/a')} | "
              f"NPV Rs {eq.get('npv_rs', 0):,.0f} | IRR "
              f"{eq.get('irr_annual_pct') if eq.get('irr_annual_pct') is not None else 'n/a'}%")
    else:
        print("  Loan/EMI:              not modelled (loan_fraction 0)")
    if tax.get("enabled"):
        print(f"  Tax shield:            Rs {tax.get('total_tax_shield_rs', 0):,.0f} over horizon "
              f"({tax.get('depreciation_rate', 0) * 100:.0f}% WDV x {tax.get('tax_rate', 0) * 100:.0f}% tax)")
    else:
        print("  Tax shield:            not modelled (disabled; residential self-use generally ineligible)")
    print(f"  Monthly usage:         {inp['monthly_usage_kwh']:,.0f} kWh "
          f"(annual {inp['annual_usage_kwh']:,.0f} kWh; load profile {inp['load_profile']})")
    print(f"  Export credit:         Rs {inp['export_rate_rs_per_kwh']:.2f}/kWh effective "
          f"(site Rs {export_info.get('rate_rs_per_kwh', 'n/a')}/kWh, eligibility {inp['net_metering_pct'] * 100:.0f}%)")
    print(f"  Settlement:            {settlement.get('mode', inp.get('settlement_mode', 'n/a'))} "
          f"(surplus: {settlement.get('surplus_treatment', 'n/a')}, confidence: "
          f"{settlement.get('confidence', 'unverified')})")
    if any(settlement.get(k) is not None for k in
           ("bank_cap_kwh", "carry_forward_expiry_months", "annual_credited_export_cap_kwh")):
        print(f"  Settlement caps:       bank cap {settlement.get('bank_cap_kwh')} kWh | "
              f"expiry {settlement.get('carry_forward_expiry_months')} months | "
              f"annual credit cap {settlement.get('annual_credited_export_cap_kwh')} kWh")
    print(f"  Tariff basis:          confidence {r['tariff_basis'].get('confidence', 'unverified')}, "
          f"ToU {'configured' if r['tariff_basis'].get('tou') else 'not applied'}")
    print(f"  Tariff escalation:     {inp['tariff_escalation'] * 100:.1f}%/yr | discount {inp['discount_rate'] * 100:.1f}%/yr")
    print("-" * 68)
    print(f"  PAYBACK PERIOD:        {r['payback_readable']}  (discounted: "
          f"{r['payback_discounted_years'] if r['payback_discounted_years'] is not None else 'not within horizon'})")
    print(f"  Net profit ({r['horizon_years']} yr):     Rs {r['net_profit_horizon_rs']:,.0f}")
    print(f"  NPV:                   Rs {r['npv_rs']:,.0f}")
    print(f"  Annual IRR:            {r['irr_annual_pct'] if r['irr_annual_pct'] is not None else 'n/a'}%")
    print("-" * 68)
    print(f"  Total generation:      {r['total_kwh']:,.0f} kWh  ({r['specific_yield_kwh_per_kwp']:,.0f} kWh/kWp/yr)")
    print(f"  Self-consumed:         {r['self_consumed_kwh']:,.0f} kWh | exported: {r['exported_kwh']:,.0f} kWh")
    print(f"  Retail-offset exports: {r.get('retail_offset_kwh', 0):,.0f} kWh | "
          f"credited: {r.get('credited_export_kwh', 0):,.0f} kWh | lapsed: {r.get('lapsed_kwh', 0):,.0f} kWh")
    npv_pct = dist_pct.get("npv_rs") or {}
    if dist:
        print(f"  Historical-year NPV:   P90 (cautious) Rs {npv_pct.get('p90', 'n/a')} | "
              f"P50 Rs {npv_pct.get('p50', 'n/a')} | P10 (upside) Rs {npv_pct.get('p10', 'n/a')} "
              f"({len(dist.get('years', []))} weather years)")
    for warning in result.get("warnings", []):
        print(f"  WARNING:               {warning.get('message', warning)}")
    print(f"  CO2 offset:            {r['co2_saved_tonnes']:,.1f} tonnes")
    print(f"  Discom / tariff basis: {site.get('discom')} (from {r['tariff_basis']['effective_from']})")
    scenarios = result.get("sensitivity", {}).get("export_compensation", {}).get("scenarios", [])
    if scenarios:
        print("-" * 68)
        print("  Export-rate scenarios (low / base / high):")
        for s in scenarios:
            print(f"    {s['case'].title():5s} Rs {s['export_rate_rs_per_kwh']:.2f}/kWh -> payback "
                  f"{s['payback_readable']}, NPV Rs {s['npv_rs']:,.0f}, IRR "
                  f"{s['irr_annual_pct'] if s['irr_annual_pct'] is not None else 'n/a'}%")
    print("  Estimates only - verify tariff slabs, export rules and site conditions before investing.")
    print("=" * 68)


def _ask(prompt: str, default, cast=float):
    val = input(f"  {prompt} [{default}]: ").strip()
    if not val:
        return default
    return cast(val)


def _parse_monthly_profile(value: str) -> list[float]:
    parts = [p.strip() for p in value.replace(";", ",").split(",") if p.strip()]
    if len(parts) != 12:
        raise argparse.ArgumentTypeError("--monthly-profile needs 12 comma-separated kWh values (Jan..Dec)")
    try:
        nums = [float(p) for p in parts]
    except ValueError as exc:
        raise argparse.ArgumentTypeError("--monthly-profile values must be numbers") from exc
    if any((not np.isfinite(n)) or n < 0 for n in nums):
        raise argparse.ArgumentTypeError("--monthly-profile values must be non-negative finite numbers")
    return nums


def main(argv=None) -> int:
    config = load_config()
    default_city = config.get("default_city", "delhi")
    parser = argparse.ArgumentParser(
        description="Stage 5+6: financial model & ROI",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--city", default=None, help="configured city key")
    parser.add_argument("--kwp", type=float, default=None, help="system size in kWp")
    parser.add_argument("--install-cost", type=float, default=None, dest="install_cost",
                        help="installed cost in Rs (default: 45000 per kWp)")
    parser.add_argument("--monthly-usage", type=float, default=None, dest="monthly_usage",
                        help="average monthly usage in kWh (default: 450)")
    parser.add_argument("--monthly-profile", type=_parse_monthly_profile, default=None,
                        dest="monthly_profile",
                        help="12 comma-separated monthly kWh values Jan..Dec (overrides --monthly-usage)")
    parser.add_argument("--load-profile", default=None, dest="load_profile",
                        help="named load shape preset from config (residential, evening_heavy, daytime_heavy, flat)")
    parser.add_argument("--export-rate", type=float, default=None, dest="export_rate",
                        help="override site export rate in Rs/kWh")
    parser.add_argument("--state-subsidy", type=float, default=None, dest="state_subsidy",
                        help="override state top-up subsidy in Rs")
    parser.add_argument("--net-metering-pct", type=float, default=None, dest="net_metering_pct",
                        help="export eligibility multiplier 0-1 (1 = full configured site rate)")
    parser.add_argument("--tariff-escalation", type=float, default=None, dest="tariff_escalation",
                        help="annual tariff escalation fraction, e.g. 0.05")
    parser.add_argument("--discount-rate", type=float, default=None, dest="discount_rate",
                        help="annual discount rate fraction, e.g. 0.07")
    parser.add_argument("--horizon-years", type=int, default=None, dest="horizon_years")
    parser.add_argument("--degradation-rate", type=float, default=None, dest="degradation_rate",
                        help="annual degradation fraction, e.g. 0.005")
    parser.add_argument("--annual-om", type=float, default=None, dest="annual_om",
                        help="annual O&M in Rs (default: 750 per kWp per year)")
    parser.add_argument("--om-escalation", type=float, default=None, dest="om_escalation")
    parser.add_argument("--inverter-replacement-year", type=int, default=None,
                        dest="inverter_replacement_year")
    parser.add_argument("--inverter-replacement-cost", type=float, default=None,
                        dest="inverter_replacement_cost")
    parser.add_argument("--no-inverter-replacement", action="store_true", dest="no_inverter_replacement")
    parser.add_argument("--loan-fraction", type=float, default=None, dest="loan_fraction",
                        help="fraction (0-1) of post-subsidy net investment financed by a loan; 0 disables financing")
    parser.add_argument("--loan-interest-rate", type=float, default=None, dest="loan_interest_rate",
                        help="annual loan interest rate fraction, e.g. 0.09")
    parser.add_argument("--loan-tenure-years", type=int, default=None, dest="loan_tenure_years",
                        help="loan tenure in years (1-30)")
    parser.add_argument("--tax-enabled", action="store_true", default=None, dest="tax_enabled",
                        help="enable optional accelerated-depreciation tax shield (business-owned systems)")
    parser.add_argument("--tax-rate", type=float, default=None, dest="tax_rate",
                        help="applicable income-tax rate fraction for the tax shield, e.g. 0.30")
    parser.add_argument("--depreciation-rate", type=float, default=None, dest="depreciation_rate",
                        help="annual WDV depreciation rate fraction, e.g. 0.40")
    parser.add_argument("--exact-sizing", action="store_true", dest="exact_sizing",
                        help="re-run pvlib for this kWp with auto-sized inverter (needs Stage 1 raw weather)")
    parser.add_argument("--auto-exact-sizing", action="store_true", dest="auto_exact_sizing",
                        help="re-run pvlib when raw weather is cached, else fall back to linear scaling with a warning")
    parser.add_argument("--all-cities", action="store_true", dest="all_cities",
                        help="run every configured city with the same inputs and write batch CSV/XLSX output")
    parser.add_argument("--all-cities-csv", nargs="?", const="", default=None, dest="all_cities_csv",
                        help="write all-cities comparison CSV (optional path)")
    parser.add_argument("--all-cities-xlsx", nargs="?", const="", default=None, dest="all_cities_xlsx",
                        help="write all-cities comparison Excel file (optional path)")
    parser.add_argument("--export-csv", nargs="?", const="", default=None, dest="export_csv",
                        help="write monthly cash flows to CSV (optional path)")
    parser.add_argument("--export-xlsx", nargs="?", const="", default=None, dest="export_xlsx",
                        help="write multi-sheet Excel report (optional path)")
    parser.add_argument("--no-plot", action="store_true", dest="no_plot")
    args = parser.parse_args(argv)
    if args.exact_sizing and args.auto_exact_sizing:
        parser.error("--exact-sizing and --auto-exact-sizing cannot be combined")
    if (args.all_cities_csv is not None or args.all_cities_xlsx is not None) and not args.all_cities:
        args.all_cities = True

    print("=== Stage 5+6: Financial Model & ROI Engine ===")
    interactive = args.kwp is None and not args.all_cities
    if args.all_cities:
        city = None
        kwp = args.kwp if args.kwp is not None else float(config.get("default_system_kwp", 6.0))
        install_cost = args.install_cost if args.install_cost is not None else kwp * 45_000
        usage = args.monthly_usage if args.monthly_usage is not None else 450.0
    elif interactive:
        print("System details (press Enter for defaults):\n")
        city = _ask("City", default_city, str)
        kwp = _ask("System size (kWp)", float(config.get("default_system_kwp", 6.0)))
        install_cost = _ask("Installation cost (Rs)", kwp * 45_000)
        usage = _ask("Monthly electricity use (kWh)", 450.0)
    else:
        city = city_key(args.city or default_city)
        kwp = args.kwp if args.kwp is not None else float(config.get("default_system_kwp", 6.0))
        install_cost = args.install_cost if args.install_cost is not None else kwp * 45_000
        usage = args.monthly_usage if args.monthly_usage is not None else 450.0

    if args.all_cities:
        rows = []
        for key in config["sites"]:
            spec = SystemSpec(
                system_kwp=kwp,
                install_cost_rs=install_cost,
                city=key,
                monthly_usage_kwh=usage,
                net_metering_pct=args.net_metering_pct,
                annual_om_rs=args.annual_om,
                tariff_escalation=args.tariff_escalation,
                discount_rate=args.discount_rate,
                horizon_years=args.horizon_years,
                degradation_rate=args.degradation_rate,
                om_escalation=args.om_escalation,
                inverter_replacement_year=args.inverter_replacement_year,
                inverter_replacement_cost_rs=args.inverter_replacement_cost,
                disable_inverter_replacement=args.no_inverter_replacement,
                export_rate_rs_per_kwh=args.export_rate,
                state_subsidy_rs=args.state_subsidy,
                load_profile=args.load_profile,
                monthly_usage_profile_kwh=args.monthly_profile,
                loan_fraction=args.loan_fraction,
                loan_interest_rate=args.loan_interest_rate,
                loan_tenure_years=args.loan_tenure_years,
                tax_enabled=args.tax_enabled,
                tax_rate=args.tax_rate,
                depreciation_rate=args.depreciation_rate,
                exact_sizing=args.exact_sizing,
                auto_exact_sizing=args.auto_exact_sizing,
            )
            try:
                projection = compute_roi(spec, config, write_csv=False)
            except ResimulationUnavailable as exc:
                print(f"ERROR [{key}]: {exc}", file=sys.stderr)
                return 2
            except (FileNotFoundError, KeyError, ValueError) as exc:
                print(f"ERROR [{key}]: {exc}", file=sys.stderr)
                return 1
            for warning in projection.get("warnings", []):
                print(f"  WARNING [{key}]: {warning.get('message', warning)}")
            rows.append(comparison_row(projection))
            row = rows[-1]
            print(f"  {key:12s} {row['system_kwp']:5.2f} kWp | payback {str(row['payback_readable']):>12s} | "
                  f"NPV Rs {row['npv_rs']:>10,.0f} | IRR {str(row['irr_annual_pct']):>6s}% | "
                  f"settlement {row['settlement_mode']}")
        csv_path = (Path(args.all_cities_csv) if args.all_cities_csv
                    else PROCESSED_DIR / "roi_all_cities.csv")
        xlsx_path = (Path(args.all_cities_xlsx) if args.all_cities_xlsx
                     else PROCESSED_DIR / "roi_all_cities.xlsx")
        write_comparison_export(rows, csv_path)
        write_comparison_export(rows, xlsx_path)
        print(f"  Batch CSV export  -> {csv_path}")
        print(f"  Batch XLSX export -> {xlsx_path}")
        print("  Estimates only - verify tariff slabs, settlement rules and site conditions before investing.")
        return 0

    key = city_key(city)
    get_site(key, config)  # raises KeyError with the supported list
    spec = SystemSpec(
        system_kwp=kwp,
        install_cost_rs=install_cost,
        city=key,
        monthly_usage_kwh=usage,
        net_metering_pct=args.net_metering_pct,
        annual_om_rs=args.annual_om,
        tariff_escalation=args.tariff_escalation,
        discount_rate=args.discount_rate,
        horizon_years=args.horizon_years,
        degradation_rate=args.degradation_rate,
        om_escalation=args.om_escalation,
        inverter_replacement_year=args.inverter_replacement_year,
        inverter_replacement_cost_rs=args.inverter_replacement_cost,
        disable_inverter_replacement=args.no_inverter_replacement,
        export_rate_rs_per_kwh=args.export_rate,
        state_subsidy_rs=args.state_subsidy,
        load_profile=args.load_profile,
        monthly_usage_profile_kwh=args.monthly_profile,
        loan_fraction=args.loan_fraction,
        loan_interest_rate=args.loan_interest_rate,
        loan_tenure_years=args.loan_tenure_years,
        tax_enabled=args.tax_enabled,
        tax_rate=args.tax_rate,
        depreciation_rate=args.depreciation_rate,
        exact_sizing=args.exact_sizing,
        auto_exact_sizing=args.auto_exact_sizing,
    )
    try:
        result = compute_roi(spec, config)
    except ResimulationUnavailable as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    except (FileNotFoundError, KeyError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    print_summary(result)
    if not args.no_plot:
        path = plot_roi(result)
        print(f"\n  Chart saved -> {path}")
    print(f"  Data saved  -> {ROI_CSV}")
    for fmt, dest in (("csv", args.export_csv), ("xlsx", args.export_xlsx)):
        if dest is not None:
            out_path = Path(dest) if dest else PROCESSED_DIR / (
                f"solar_roi_{key}_{kwp:g}kwp_{result['result']['horizon_years']}yr.{fmt}"
            )
            written = write_export(result, out_path)
            print(f"  {fmt.upper()} export -> {written}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
