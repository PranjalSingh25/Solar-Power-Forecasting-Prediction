"""Stage 5+6 — Financial Model & ROI (CLI wrapper around solar_common.project_system).

All money math lives in ``solar_common.project_system`` so the CLI and the
Flask API return identical numbers. This script loads a site profile built by
Stage 4, runs the projection, writes ``data/processed/roi_analysis.csv`` and
the plot, and prints the summary.

Usage:
    python stage56_financial_roi.py --city delhi --kwp 6 --install-cost 270000 --monthly-usage 450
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

from solar_common import (
    BASE_DIR,
    _UNSET,
    city_key,
    format_payback,
    get_site,
    load_config,
    load_site_profile,
    project_system,
)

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


def compute_roi(spec: SystemSpec, config: dict | None = None,
                sites_dir: str | Path | None = None, write_csv: bool = True) -> dict:
    """Run the shared projection for ``spec`` using the site's generated profile."""
    config = config or load_config()
    city = city_key(spec.city)
    profile = load_site_profile(city, sites_dir)

    kwargs = {
        "config": config,
        "city": city,
        "system_kwp": spec.system_kwp,
        "install_cost_rs": spec.install_cost_rs,
        "monthly_usage_kwh": spec.monthly_usage_kwh,
        "monthly_profile": profile["monthly"],
        "hourly_kwh_per_kwp": profile["hourly"],
        "site_meta": profile["meta"],
    }
    for field in _OPTIONAL_FIELDS:
        value = getattr(spec, field)
        if value is not None:
            kwargs[field] = value

    projection = project_system(**kwargs)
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

    fig, axes = plt.subplots(2, 2, figsize=(16, 10))
    fig.suptitle(
        f"Solar ROI Analysis - {inp['system_kwp']:.2f} kWp in {inp['site']['name']} "
        f"({res['horizon_years']}-year horizon)",
        fontsize=14, fontweight="bold",
    )

    # 1. Year-1 monthly generation
    ax = axes[0, 0]
    first = df[df["year"] == 1].set_index("month").reindex(range(1, 13))
    ax.bar(range(1, 13), first["kwh_generated"].to_numpy(), color="steelblue", alpha=0.85)
    ax.set_xticks(range(1, 13))
    ax.set_xticklabels(["Jan", "Feb", "Mar", "Apr", "May", "Jun",
                        "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"], fontsize=9)
    ax.set_title(f"Year-1 Monthly Generation (kWh) - {res['specific_yield_kwh_per_kwp']:.0f} kWh/kWp/yr")
    ax.set_ylabel("kWh")
    ax.grid(True, axis="y", alpha=0.3)

    # 2. Cumulative cash flow
    ax = axes[0, 1]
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

    # 3. Monthly net savings for the first 24 months
    ax = axes[1, 0]
    first24 = df[df["month_idx"] <= 24]
    colors = ["#2ecc71" if v > 0 else "#e74c3c" for v in first24["net_monthly_rs"]]
    ax.bar(first24["month_idx"], first24["net_monthly_rs"], color=colors, alpha=0.85)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_title("Monthly Net Savings - First 24 Months (Rs)")
    ax.set_xlabel("Month")
    ax.set_ylabel("Rs")
    ax.grid(True, axis="y", alpha=0.3)

    # 4. Annual gross savings vs O&M and replacement costs
    ax = axes[1, 1]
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
    ax.legend(fontsize=9)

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

    print("\n" + "=" * 62)
    print("  SOLAR ROI ANALYSIS REPORT")
    print("=" * 62)
    print(f"  Site:                  {site['name']} ({site['lat']:.4f}, {site['lon']:.4f})")
    print(f"  System size:           {inp['system_kwp']:.2f} kWp")
    print(f"  Install cost:          Rs {inp['install_cost_rs']:,.0f}")
    print(f"  PM Surya Ghar subsidy: Rs {sub['pm_surya_ghar_rs']:,.0f}")
    print(f"  Net investment:        Rs {sub['net_investment_rs']:,.0f}")
    print(f"  Monthly usage:         {inp['monthly_usage_kwh']:,.0f} kWh")
    print(f"  Tariff escalation:     {inp['tariff_escalation'] * 100:.1f}%/yr | discount {inp['discount_rate'] * 100:.1f}%/yr")
    print("-" * 62)
    print(f"  PAYBACK PERIOD:        {r['payback_readable']}  (discounted: "
          f"{r['payback_discounted_years'] if r['payback_discounted_years'] is not None else 'not within horizon'})")
    print(f"  Net profit ({r['horizon_years']} yr):     Rs {r['net_profit_horizon_rs']:,.0f}")
    print(f"  NPV:                   Rs {r['npv_rs']:,.0f}")
    print(f"  Annual IRR:            {r['irr_annual_pct'] if r['irr_annual_pct'] is not None else 'n/a'}%")
    print("-" * 62)
    print(f"  Total generation:      {r['total_kwh']:,.0f} kWh  ({r['specific_yield_kwh_per_kwp']:,.0f} kWh/kWp/yr)")
    print(f"  Self-consumed:         {r['self_consumed_kwh']:,.0f} kWh | exported: {r['exported_kwh']:,.0f} kWh")
    print(f"  CO2 offset:            {r['co2_saved_tonnes']:,.1f} tonnes")
    print(f"  Discom / tariff basis: {site.get('discom')} (from {r['tariff_basis']['effective_from']})")
    print("  Estimates only - verify tariff slabs and site conditions before investing.")
    print("=" * 62)


def _ask(prompt: str, default, cast=float):
    val = input(f"  {prompt} [{default}]: ").strip()
    if not val:
        return default
    return cast(val)


def main(argv=None) -> int:
    config = load_config()
    default_city = config.get("default_city", "delhi")
    parser = argparse.ArgumentParser(description="Stage 5+6: financial model & ROI")
    parser.add_argument("--city", default=None)
    parser.add_argument("--kwp", type=float, default=None)
    parser.add_argument("--install-cost", type=float, default=None, dest="install_cost")
    parser.add_argument("--monthly-usage", type=float, default=None, dest="monthly_usage")
    parser.add_argument("--no-plot", action="store_true", dest="no_plot")
    args = parser.parse_args(argv)

    print("=== Stage 5+6: Financial Model & ROI Engine ===")
    interactive = args.kwp is None
    if interactive:
        print("System details (press Enter for defaults):\n")
        city = _ask("City", default_city, str)
        kwp = _ask("System size (kWp)", float(config.get("default_system_kwp", 6.0)))
        install_cost = _ask("Installation cost (Rs)", kwp * 45_000)
        usage = _ask("Monthly electricity use (kWh)", 450.0)
    else:
        city = city_key(args.city or default_city)
        kwp = args.kwp
        install_cost = args.install_cost if args.install_cost is not None else kwp * 45_000
        usage = args.monthly_usage if args.monthly_usage is not None else 450.0

    key = city_key(city)
    get_site(key, config)  # raises KeyError with the supported list
    spec = SystemSpec(system_kwp=kwp, install_cost_rs=install_cost,
                      city=key, monthly_usage_kwh=usage)
    result = compute_roi(spec, config)
    print_summary(result)
    if not args.no_plot:
        path = plot_roi(result)
        print(f"\n  Chart saved -> {path}")
    print(f"  Data saved  -> {ROI_CSV}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
