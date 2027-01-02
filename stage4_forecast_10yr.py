"""Stage 4 — Site generation profile (monthly climatology, per kWp).

Builds, for one configured site, from the Stage 2 hourly simulation:

- ``data/processed/sites/<city>.json``  monthly generation climatology per kWp
  (mean, P50, P90 across years; solar exceedance P90 = cautious 10th percentile)
  + annual yield + provenance metadata.
- ``data/processed/sites/<city>_hourly_1kwp.csv.gz``  one representative year
  (median-yield year) of hourly generation per kWp, used by the finance engine
  to split self-consumed vs exported units.
- ``plots/<city>_forecast.png``

This is a climatology, not a weather forecast: the monthly profile is the
multi-year average for each calendar month. Financial projections apply the
degradation curve over time in ``solar_common.project_system``.

Usage:
    python stage4_forecast_10yr.py --city delhi
    python stage4_forecast_10yr.py --city all
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from solar_common import city_key, load_config

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
PROCESSED_DIR = Path(os.environ.get("SOLAR_PROCESSED_DIR", DATA_DIR / "processed"))
SITES_DIR = Path(os.environ.get("SOLAR_SITES_DIR", PROCESSED_DIR / "sites"))
PLOT_DIR = BASE_DIR / "plots"
LOG_DIR = BASE_DIR / "logs"
for d in (SITES_DIR, PLOT_DIR, LOG_DIR):
    d.mkdir(parents=True, exist_ok=True)

MONTH_LABELS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler(LOG_DIR / "stage4_forecast.log", mode="a", encoding="utf-8"),
        logging.StreamHandler(sys.stdout),
    ],
)
log = logging.getLogger("stage4")


def _plot_profile(key: str, meta: dict, by_year: pd.Series, forecast_years: int,
                  degradation_rate: float) -> Path:
    months = np.arange(1, 13)
    prof = pd.DataFrame(meta["monthly_profile"]).set_index("month").reindex(range(1, 13))
    kwh_ref = float(meta["system_kwp_ref"])

    fig, axes = plt.subplots(2, 1, figsize=(13, 8), gridspec_kw={"height_ratios": [1.2, 1]})
    ax = axes[0]
    ax.bar(months, prof["kwh_per_kwp"] * kwh_ref, color="steelblue", alpha=0.85,
           label=f"Mean ({kwh_ref:.2f} kWp reference)")
    ax.errorbar(months, prof["p50_kwh_per_kwp"] * kwh_ref,
                yerr=[(prof["p50_kwh_per_kwp"] - prof["p90_kwh_per_kwp"]).clip(lower=0) * kwh_ref,
                      np.zeros(len(months))],
                fmt="none", ecolor="#c0392b", capsize=3,
                label="P50 down to P90 (cautious, 90% exceedance)")
    ax.set_xticks(months)
    ax.set_xticklabels(MONTH_LABELS)
    ax.set_ylabel("kWh per month")
    ax.set_title(f"{meta['name']}: Monthly Generation Climatology "
                 f"({meta['n_years']} years, {meta['lat']:.2f}N {meta['lon']:.2f}E, "
                 f"{meta['tilt_deg']:.0f} deg tilt, {meta['losses_pct_total']:.1f}% losses)")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(fontsize=9)

    ax = axes[1]
    yrs = by_year.index.astype(int)
    ax.bar(yrs, by_year.values, color="#7f8c8d", alpha=0.6, label="Historical annual yield")
    ax.axhline(meta["annual_kwh_per_kwp"], color="#2980b9", linewidth=2,
               label=f"Mean {meta['annual_kwh_per_kwp']:.0f} kWh/kWp/yr")
    proj_years = np.arange(1, max(int(forecast_years), 1) + 1)
    baseline = df_year = meta["annual_kwh_per_kwp"]
    proj = baseline * (1 - degradation_rate) ** (proj_years - 1)
    ax.plot(proj_years + max(yrs) + 0.5, proj, color="#e67e22", linewidth=2, marker="o", markersize=3,
            label=f"Projected (degradation {degradation_rate * 100:.1f}%/yr)")
    ax.set_xlabel("Year")
    ax.set_ylabel("kWh per kWp per year")
    ax.set_title("Annual Specific Yield: Historical and Projected")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(fontsize=9)

    fig.tight_layout()
    out_path = PLOT_DIR / f"{key}_forecast.png"
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    return out_path


def profile_from_processed(city: str, config: dict, processed_csv: Path, sim_meta: dict, *,
                           sites_dir: Path | None = None, write_plot: bool = False,
                           plot_dir: Path | None = None) -> dict:
    """Build a monthly + hourly per-kWp profile from a Stage 2 hourly output.

    ``sim_meta`` is the matching simulation metadata. The helper is shared by
    the reference Stage 4 flow and the optional per-system re-simulation cache.
    """
    key = city_key(city)
    site = config["sites"][key]
    sdir = Path(sites_dir) if sites_dir else SITES_DIR
    sdir.mkdir(parents=True, exist_ok=True)

    if abs(float(sim_meta["lat"]) - float(site["lat"])) > 1e-4 or \
            abs(float(sim_meta["lon"]) - float(site["lon"])) > 1e-4:
        raise ValueError(f"Simulation metadata for '{key}' does not match configured site coordinates.")

    df = pd.read_csv(processed_csv, index_col="Timestamp", parse_dates=True)
    df = df.sort_index()
    power_col = "ac_power_shaded_W" if "ac_power_shaded_W" in df.columns else "simulated_ac_power_W"
    kwp_ref = float(sim_meta["system"]["system_kwp"])
    hourly_raw = df[power_col].clip(lower=0.0).astype(float) / 1000.0 / kwp_ref

    # Drop partial local-time calendar years at the edges of the UTC fetch
    # (e.g. a handful of hours on 2026-01-01 IST).
    counts = hourly_raw.index.year.value_counts()
    full_years = sorted(int(y) for y, n in counts.items() if n >= 8000)
    if not full_years:
        full_years = sorted(int(y) for y in counts.index)
    hourly_kwh_per_kwp = hourly_raw[hourly_raw.index.year.isin(full_years)]

    # Group by (year, month) directly so this works on any supported pandas
    # version (no reliance on the "ME" resample alias from pandas >= 2.2).
    by_year_month = hourly_kwh_per_kwp.groupby(
        [hourly_kwh_per_kwp.index.year, hourly_kwh_per_kwp.index.month]
    ).sum()
    pivot = by_year_month.unstack(level=1).reindex(columns=range(1, 13))

    annual = hourly_kwh_per_kwp.groupby(hourly_kwh_per_kwp.index.year).sum()

    profile_rows = []
    for mo in range(1, 13):
        vals = pivot[mo].dropna().to_numpy(dtype=float)
        profile_rows.append({
            "month": mo,
            "kwh_per_kwp": round(float(vals.mean()), 2),
            "p50_kwh_per_kwp": round(float(np.percentile(vals, 50)), 2),
            # Solar exceedance convention: P90 is the cautious yield exceeded in 90% of years,
            # i.e. the 10th percentile of the historical distribution (below P50).
            "p90_kwh_per_kwp": round(float(np.percentile(vals, 10)), 2),
            "n_years": int(len(vals)),
        })

    # Representative year: the year whose annual yield is closest to the median.
    median_annual = float(np.median(annual.values))
    rep_year = int((annual - median_annual).abs().idxmin())
    rep = hourly_kwh_per_kwp[hourly_kwh_per_kwp.index.year == rep_year].copy()
    rep.index = rep.index.tz_localize(None) if rep.index.tz is not None else rep.index
    # The first UTC->IST conversion drops the first few night-time hours of
    # 2016-01-01; reindex to the full calendar year and fill those with zero
    # generation so the file always has 8760 (or 8784, leap year) hourly rows.
    # UTC->IST conversion lands hourly stamps at :30, so build the full-year
    # index on the same minute offset (00:30..23:30) rather than on whole hours.
    minute = int(rep.index[0].minute) if len(rep) else 0
    full_year = pd.date_range(
        pd.Timestamp(f"{rep_year}-01-01 00:{minute:02d}"),
        pd.Timestamp(f"{rep_year}-12-31 23:{minute:02d}"),
        freq="h",
    )
    rep = rep.reindex(full_year).fillna(0.0)
    rep.index.name = "timestamp"
    hourly_file = f"{key}_hourly_1kwp.csv.gz"
    pd.DataFrame({"timestamp": rep.index.strftime("%Y-%m-%d %H:%M:%S"),
                  "kwh_per_kwp": np.round(rep.to_numpy(dtype=float), 6)}).to_csv(
        sdir / hourly_file, index=False, compression="gzip"
    )

    # Persist every complete historical year's hourly per-kWp profile so the
    # finance engine can compute per-weather-year outcome distributions.
    yearly_file = f"{key}_hourly_1kwp_by_year.csv.gz"
    pd.DataFrame({
        "timestamp": hourly_kwh_per_kwp.index.strftime("%Y-%m-%d %H:%M:%S"),
        "kwh_per_kwp": np.round(hourly_kwh_per_kwp.to_numpy(dtype=float), 6),
    }).to_csv(sdir / yearly_file, index=False, compression="gzip")
    by_year_monthly = {
        str(int(year)): {
            str(int(mo)): round(float(pivot.loc[year, mo]), 2)
            for mo in range(1, 13)
            if mo in pivot.columns and pd.notna(pivot.loc[year, mo])
        }
        for year in pivot.index
    }

    fc_cfg = config.get("forecast", {})
    layout_mode = sim_meta["system"].get("layout_mode", "configured")
    meta = {
        "city": key,
        "name": site.get("name", key.title()),
        "lat": float(site["lat"]),
        "lon": float(site["lon"]),
        "altitude_m": site.get("altitude_m"),
        "tz": site.get("tz"),
        "tilt_deg": float(sim_meta["tilt_deg"]),
        "azimuth_deg": float(sim_meta["azimuth_deg"]),
        "discom": site.get("discom"),
        "system_kwp_ref": round(kwp_ref, 4),
        "requested_kwp": sim_meta["system"].get("requested_kwp"),
        "layout_mode": layout_mode,
        "generation_basis": "resimulated" if layout_mode == "resimulated" else "reference_profile",
        "module": sim_meta["system"]["module"],
        "inverter": sim_meta["system"]["inverter"],
        "inverter_paco_w": sim_meta["system"].get("inverter_paco_w"),
        "dc_ac_ratio": sim_meta["system"]["dc_ac_ratio"],
        "modules_total": sim_meta["system"].get("modules_total"),
        "losses_pct_total": sim_meta["system"]["losses_pct_total"],
        "horizon_shading_loss_pct": sim_meta["results"]["horizon_shading_loss_pct"],
        "weather_source": sim_meta["weather"].get("weather_source"),
        "data_start": sim_meta["weather"]["start"],
        "data_end": sim_meta["weather"]["end"],
        "n_years": int(len(annual)),
        "years_used": [int(y) for y in annual.index],
        "annual_kwh_per_kwp": round(float(annual.mean()), 1),
        "p50_annual_kwh_per_kwp": round(median_annual, 1),
        "p90_annual_kwh_per_kwp": round(float(np.percentile(annual.values, 10)), 1),
        "by_year_kwh_per_kwp": {str(int(y)): round(float(v), 1) for y, v in annual.items()},
        "by_year_monthly_kwh_per_kwp": by_year_monthly,
        "monthly_profile": profile_rows,
        "representative_year": rep_year,
        "hourly_profile_file": hourly_file,
        "yearly_hourly_file": yearly_file,
        "degradation_rate_per_year": float(fc_cfg.get("degradation_rate_per_year", 0.005)),
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    (sdir / f"{key}.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    plot_path = None
    if write_plot:
        plot_path = _plot_profile(key, meta, annual, int(fc_cfg.get("years", 25)),
                                  float(fc_cfg.get("degradation_rate_per_year", 0.005)))

    log.info("[%s] Mean annual yield %.0f kWh/kWp (P50 %.0f, P90 %.0f) | %d months profile | rep year %d",
             key, meta["annual_kwh_per_kwp"], meta["p50_annual_kwh_per_kwp"],
             meta["p90_annual_kwh_per_kwp"], len(profile_rows), rep_year)
    if plot_path:
        log.info("[%s] Saved %s and %s; plot %s", key, sdir / f"{key}.json", hourly_file, plot_path.name)
    else:
        log.info("[%s] Saved %s and %s", key, sdir / f"{key}.json", hourly_file)
    return meta


def build_forecast(city: str, config: dict | None = None) -> dict:
    """Build and save the monthly + hourly per-kWp profile for ``city``."""
    config = config or load_config()
    key = city_key(city)
    processed_csv = PROCESSED_DIR / f"{key}_hourly.csv"
    sim_meta_path = PROCESSED_DIR / f"{key}_sim_meta.json"
    if not processed_csv.exists() or not sim_meta_path.exists():
        raise FileNotFoundError(
            f"Processed hourly data for '{key}' not found in {PROCESSED_DIR}. "
            f"Run stage2_simulate_pv.py --city {key} first."
        )
    sim_meta = json.loads(sim_meta_path.read_text(encoding="utf-8"))
    return profile_from_processed(key, config, processed_csv, sim_meta,
                                  sites_dir=SITES_DIR, write_plot=True)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Stage 4: build per-site generation profiles")
    parser.add_argument("--city", default=None, help="configured city key or 'all'")
    args = parser.parse_args(argv)

    config = load_config()
    city_arg = args.city or config.get("default_city", "delhi")
    cities = list(config["sites"].keys()) if city_arg == "all" else [city_key(city_arg)]

    failures = []
    for c in cities:
        try:
            meta = build_forecast(c, config)
            print(f"  [OK] {c:12s} {meta['annual_kwh_per_kwp']:>7,.0f} kWh/kWp/yr  "
                  f"P50 {meta['p50_annual_kwh_per_kwp']:>7,.0f}  P90(cautious) {meta['p90_annual_kwh_per_kwp']:>7,.0f}  "
                  f"({meta['n_years']} yrs)")
        except Exception as exc:
            log.error("[%s] FAILED: %s", c, exc)
            print(f"  [FAIL] {c:12s} {exc}")
            failures.append(c)
    if failures:
        print(f"\nFailed: {', '.join(failures)}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
