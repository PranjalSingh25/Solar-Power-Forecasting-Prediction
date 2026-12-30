"""Shared configuration, tariff, subsidy and financial-model utilities.

Single source of truth for:
- loading ``config/config.json`` (sites, system, forecast and finance defaults)
- PM Surya Ghar subsidy slabs
- state-specific slabbed energy charges (with usage-tier tables where the
  tariff schedule changes with total consumption, e.g. Telangana / Tamil Nadu)
- robust monthly IRR (bisection with bracketing; never overflows)
- hourly self-consumption split from a generation profile and a load shape
- the monthly cash-flow projection shared by the CLI and the Flask API
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path

import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
CONFIG_PATH = BASE_DIR / "config" / "config.json"

MONTHS_PER_YEAR = 12
CO2_KG_PER_KWH = 0.82  # CEA India grid emission factor (indicative)
_UNSET = object()


# ─────────────────────────────────────────────────────────────────────────────
# Configuration
# ─────────────────────────────────────────────────────────────────────────────

def load_config(path: str | Path | None = None) -> dict:
    """Load the project configuration (default: config/config.json)."""
    cfg_path = Path(path) if path else Path(os.environ.get("SOLAR_CONFIG", CONFIG_PATH))
    with open(cfg_path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def city_key(city) -> str:
    return str(city).strip().lower()


def get_site(city: str, config: dict) -> dict:
    key = city_key(city)
    sites = config["sites"]
    if key not in sites:
        raise KeyError(f"Unknown city '{city}'. Supported: {', '.join(sorted(sites))}")
    return sites[key]


def sites_dir_default() -> Path:
    env = os.environ.get("SOLAR_SITES_DIR")
    return Path(env) if env else BASE_DIR / "data" / "processed" / "sites"


def load_site_profile(city: str, sites_dir: str | Path | None = None) -> dict:
    """Load the generated site profile (monthly climatology + hourly 1 kWp shape)."""
    key = city_key(city)
    sdir = Path(sites_dir) if sites_dir else sites_dir_default()
    meta_path = sdir / f"{key}.json"
    if not meta_path.exists():
        raise FileNotFoundError(
            f"Site profile '{meta_path}' not found. Run stage1 -> stage2 -> stage4 for '{key}' first."
        )
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    monthly = pd.DataFrame(meta["monthly_profile"])
    hourly = None
    hfile = meta.get("hourly_profile_file")
    if hfile and (sdir / hfile).exists():
        h = pd.read_csv(sdir / hfile)
        idx = pd.DatetimeIndex(pd.to_datetime(h["timestamp"]), name="timestamp")
        hourly = pd.Series(h["kwh_per_kwp"].to_numpy(dtype=float), index=idx, name="kwh_per_kwp")
    return {"meta": meta, "monthly": monthly, "hourly": hourly, "dir": sdir}


# ─────────────────────────────────────────────────────────────────────────────
# Subsidy
# ─────────────────────────────────────────────────────────────────────────────

def pm_surya_ghar_subsidy(kwp: float) -> int:
    """PM Surya Ghar Muft Bijli Yojana central subsidy for residential rooftop solar.

    Slabs (MNRE, Feb 2024): Rs 30,000 up to 1 kWp, Rs 60,000 up to 2 kWp,
    Rs 78,000 up to 3 kWp; beyond 3 kWp: Rs 78,000 + Rs 9,000 per additional
    kWp, capped at 10 kWp (Rs 1,41,000). Systems above 10 kWp receive no
    subsidy for the excess capacity.
    """
    if isinstance(kwp, bool) or not isinstance(kwp, (int, float, np.integer, np.floating)):
        raise ValueError("system size (kWp) must be a number")
    kwp = float(kwp)
    if not math.isfinite(kwp) or kwp <= 0:
        raise ValueError("system size (kWp) must be greater than 0")
    if kwp <= 1.0:
        return 30_000
    if kwp <= 2.0:
        return 60_000
    if kwp <= 3.0:
        return 78_000
    extra_kwp = min(kwp - 3.0, 7.0)
    return int(round(78_000 + extra_kwp * 9_000))


# ─────────────────────────────────────────────────────────────────────────────
# IRR (robust bisection)
# ─────────────────────────────────────────────────────────────────────────────

def _npv(rate: float, cashflows) -> float:
    total = 0.0
    for t, cf in enumerate(cashflows):
        try:
            total += cf / (1.0 + rate) ** t
        except OverflowError:
            return math.copysign(math.inf, cf)
    return total


def _compute_irr(cashflows, tol: float = 1e-10, max_iter: int = 300):
    """Periodic IRR of a cash-flow series via bisection.

    ``cashflows[0]`` is the initial outflow (negative). Returns ``None`` when
    there is no sign change to bracket (e.g. nothing invested, or the project
    never recovers its cost) or when inputs are not finite. Cannot diverge or
    overflow, unlike the previous Newton iteration.
    """
    cfs = [float(c) for c in cashflows]
    if len(cfs) < 2 or not all(math.isfinite(c) for c in cfs):
        return None
    if cfs[0] >= 0 or not any(c > 0 for c in cfs[1:]):
        return None

    lo, hi = -0.9, 1.0
    flo, fhi = _npv(lo, cfs), _npv(hi, cfs)

    # Push the lower bound toward -1 while NPV is still negative.
    for _ in range(60):
        if flo >= 0 or lo <= -0.999999:
            break
        lo = -1.0 + (1.0 + lo) / 2.0
        flo = _npv(lo, cfs)
    # Push the upper bound up while NPV is still positive.
    for _ in range(60):
        if fhi <= 0 or hi >= 1e6:
            break
        hi *= 2.0
        fhi = _npv(hi, cfs)

    if flo < 0 or fhi > 0:
        return None  # no bracket -> no real IRR

    scale = max(1.0, abs(cfs[0]))
    for _ in range(max_iter):
        mid = 0.5 * (lo + hi)
        fmid = _npv(mid, cfs)
        if abs(fmid) <= 1e-9 * scale or (hi - lo) <= tol * max(1.0, abs(mid)):
            return mid
        if fmid > 0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


# ─────────────────────────────────────────────────────────────────────────────
# Tariffs
# ─────────────────────────────────────────────────────────────────────────────

def _select_slabs(units: float, tariff: dict) -> list:
    """Pick the slab table that applies to a consumer with ``units`` kWh/month.

    Some schedules (Telangana, Tamil Nadu) switch the whole slab table when
    total monthly consumption crosses a threshold (``usage_tiers``).
    """
    tiers = tariff.get("usage_tiers")
    if tiers:
        for tier in tiers:
            max_usage = tier.get("max_usage")
            if max_usage is None or units <= float(max_usage):
                return tier["slabs"]
        return tiers[-1]["slabs"]
    return tariff["slabs"]


def energy_charge(units: float, tariff: dict, multiplier: float = 1.0) -> float:
    """Progressive slab energy charge for ``units`` kWh in one month.

    ``multiplier`` scales all tariff rates (used for tariff escalation).
    Applies the state's ``per_unit_addon`` (wheeling / FPPAS / duty) and
    ``surcharge_pct`` (regulatory surcharge + tax) on energy charges.
    """
    if units <= 0:
        return 0.0
    slabs = _select_slabs(units, tariff)
    addon = float(tariff.get("per_unit_addon", 0.0)) * multiplier
    surcharge = float(tariff.get("surcharge_pct", 0.0))

    total = 0.0
    prev = 0.0
    for slab in slabs:
        upto = slab.get("upto_kwh")
        hi = units if upto is None else min(units, float(upto))
        if hi > prev:
            rate = float(slab["rate"]) * multiplier + addon
            total += (hi - prev) * rate
        prev = max(prev, hi)
        if upto is not None and units <= float(upto):
            break
    return total * (1.0 + surcharge)


def blended_tariff(units: float, tariff: dict, multiplier: float = 1.0) -> float:
    """Average effective Rs/kWh for a consumer using ``units`` kWh in a month.

    Used to value exported units, so exports are credited at the consumer's
    own average rate rather than an arbitrary flat number. For zero usage the
    top-slab marginal rate is used.
    """
    if units > 0:
        return energy_charge(units, tariff, multiplier) / units
    slabs = _select_slabs(0.0, tariff)
    top = float(slabs[-1]["rate"]) * multiplier + float(tariff.get("per_unit_addon", 0.0)) * multiplier
    return top * (1.0 + float(tariff.get("surcharge_pct", 0.0)))


# ─────────────────────────────────────────────────────────────────────────────
# Self-consumption from hourly generation + load shape
# ─────────────────────────────────────────────────────────────────────────────

def _normalise_load_shape(load_shape) -> np.ndarray:
    shape = np.asarray(load_shape, dtype=float)
    if shape.shape != (24,) or not np.all(np.isfinite(shape)) or np.any(shape < 0):
        raise ValueError("load_shape_hourly must be 24 non-negative finite numbers")
    total = shape.sum()
    if total <= 0:
        raise ValueError("load_shape_hourly must sum to a positive number")
    return shape / total


def self_consumption_split(hourly_kwh_per_kwp: pd.Series,
                           system_kwp: float,
                           monthly_usage_kwh: float,
                           load_shape) -> pd.DataFrame:
    """Split hourly generation into self-consumed vs exported, per calendar month.

    ``hourly_kwh_per_kwp`` is a representative year of hourly generation per
    kWp (kWh). Household load is ``monthly_usage_kwh`` spread over the days of
    each month using the normalised 24-hour ``load_shape``. Returns one row
    per calendar month with generation, self-consumption, export and the
    self-consumption ratio (0-1).
    """
    shape = _normalise_load_shape(load_shape)
    s = pd.Series(hourly_kwh_per_kwp).astype(float).sort_index()
    if not isinstance(s.index, pd.DatetimeIndex):
        raise ValueError("hourly generation profile must have a DatetimeIndex")

    idx = s.index
    gen = s.to_numpy(dtype=float) * float(system_kwp)
    gen = np.clip(gen, 0.0, None)
    if monthly_usage_kwh and monthly_usage_kwh > 0:
        days = idx.days_in_month.to_numpy(dtype=float)
        load = (float(monthly_usage_kwh) / days) * shape[idx.hour.to_numpy()]
    else:
        load = np.zeros_like(gen)

    self_cons = np.minimum(gen, load)
    export = np.maximum(gen - load, 0.0)

    df = pd.DataFrame({
        "month": idx.month.to_numpy(),
        "generation_kwh": gen,
        "self_consumption_kwh": self_cons,
        "export_kwh": export,
    })
    out = df.groupby("month").sum()
    out["self_consumption_ratio"] = np.where(
        out["generation_kwh"] > 0,
        out["self_consumption_kwh"] / out["generation_kwh"].replace(0, np.nan),
        0.0,
    )
    out["self_consumption_ratio"] = out["self_consumption_ratio"].fillna(0.0).clip(0.0, 1.0)
    out = out.reindex(range(1, MONTHS_PER_YEAR + 1))
    out["month"] = out.index
    out[["generation_kwh", "self_consumption_kwh", "export_kwh"]] = out[
        ["generation_kwh", "self_consumption_kwh", "export_kwh"]
    ].fillna(0.0)
    out["self_consumption_ratio"] = out["self_consumption_ratio"].fillna(0.0)
    return out.reset_index(drop=True)


# ─────────────────────────────────────────────────────────────────────────────
# Formatting
# ─────────────────────────────────────────────────────────────────────────────

def format_payback(months) -> str:
    if months is None:
        return "Not recovered within the horizon"
    months = int(months)
    yrs, mos = divmod(months, 12)
    parts = []
    if yrs:
        parts.append(f"{yrs} year" + ("" if yrs == 1 else "s"))
    if mos or not yrs:
        parts.append(f"{mos} month" + ("" if mos == 1 else "s"))
    return " ".join(parts)


# ─────────────────────────────────────────────────────────────────────────────
# Core cash-flow projection (shared by CLI and API)
# ─────────────────────────────────────────────────────────────────────────────

def _require_finite_number(name: str, value, *, minimum: float | None = None,
                           strict_min: bool = False, maximum: float | None = None) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise ValueError(f"{name} must be a number")
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite")
    if minimum is not None:
        if strict_min and value <= minimum:
            raise ValueError(f"{name} must be greater than {minimum}")
        if not strict_min and value < minimum:
            raise ValueError(f"{name} must be at least {minimum}")
    if maximum is not None and value > maximum:
        raise ValueError(f"{name} must be at most {maximum}")
    return value


def project_system(*, config: dict, city: str, system_kwp: float, install_cost_rs: float,
                   monthly_usage_kwh: float,
                   monthly_profile=None, hourly_kwh_per_kwp: pd.Series | None = None,
                   site_meta: dict | None = None,
                   net_metering_pct=_UNSET, tariff_escalation=_UNSET, discount_rate=_UNSET,
                   horizon_years=_UNSET, degradation_rate=_UNSET, annual_om_rs=_UNSET,
                   om_escalation=_UNSET, inverter_replacement_year=_UNSET,
                   inverter_replacement_cost_rs=_UNSET) -> dict:
    """Project monthly cash flows and returns for a rooftop PV system.

    All money values are nominal INR. ``monthly_profile`` is the site's
    monthly generation climatology per kWp (rows with ``month`` and
    ``kwh_per_kwp``); ``hourly_kwh_per_kwp`` is an optional representative
    year used to split generation into self-consumed vs exported units.
    """
    fin = config["finance"]
    site = get_site(city, config)
    city = city_key(city)

    system_kwp = _require_finite_number("system_kwp", system_kwp, minimum=0, strict_min=True, maximum=100.0)
    install_cost_rs = _require_finite_number("install_cost_rs", install_cost_rs, minimum=0, strict_min=True, maximum=1e9)
    monthly_usage_kwh = _require_finite_number("monthly_usage_kwh", monthly_usage_kwh, minimum=0, maximum=1e6)

    net_metering_pct = _require_finite_number(
        "net_metering_pct", fin["net_metering_pct"] if net_metering_pct is _UNSET else net_metering_pct,
        minimum=0, maximum=1)
    tariff_escalation = _require_finite_number(
        "tariff_escalation", fin["tariff_escalation"] if tariff_escalation is _UNSET else tariff_escalation,
        minimum=0, maximum=0.25)
    discount_rate = _require_finite_number(
        "discount_rate", fin["discount_rate"] if discount_rate is _UNSET else discount_rate,
        minimum=0, maximum=0.30)
    horizon_years = fin["horizon_years"] if horizon_years is _UNSET else horizon_years
    if isinstance(horizon_years, bool) or not isinstance(horizon_years, (int, float, np.integer, np.floating)) \
            or float(horizon_years) != int(horizon_years):
        raise ValueError("horizon_years must be an integer")
    horizon_years = int(horizon_years)
    if not 1 <= horizon_years <= 30:
        raise ValueError("horizon_years must be between 1 and 30")
    degradation_rate = _require_finite_number(
        "degradation_rate", fin["degradation_rate_per_year"] if degradation_rate is _UNSET else degradation_rate,
        minimum=0, maximum=0.05)
    annual_om_rs = fin["om_rs_per_kwp_year"] * system_kwp if annual_om_rs is _UNSET else annual_om_rs
    annual_om_rs = _require_finite_number("annual_om_rs", annual_om_rs, minimum=0, maximum=1e7)
    om_escalation = _require_finite_number(
        "om_escalation", fin["om_escalation"] if om_escalation is _UNSET else om_escalation,
        minimum=0, maximum=0.25)

    repl_default_year = fin.get("inverter_replacement_year")
    repl_default_cost = float(fin.get("inverter_replacement_rs_per_kwp", 0.0)) * system_kwp
    if inverter_replacement_year is _UNSET:
        inverter_replacement_year = repl_default_year
    if inverter_replacement_cost_rs is _UNSET:
        inverter_replacement_cost_rs = repl_default_cost
    if inverter_replacement_year is not None:
        if isinstance(inverter_replacement_year, bool) or not isinstance(inverter_replacement_year, (int, float, np.integer, np.floating)) \
                or float(inverter_replacement_year) != int(inverter_replacement_year):
            raise ValueError("inverter_replacement_year must be an integer or null")
        inverter_replacement_year = int(inverter_replacement_year)
        if not 1 <= inverter_replacement_year <= 30:
            raise ValueError("inverter_replacement_year must be between 1 and 30 (or null to disable)")
        inverter_replacement_cost_rs = _require_finite_number(
            "inverter_replacement_cost_rs", inverter_replacement_cost_rs, minimum=0, maximum=1e8)
    else:
        inverter_replacement_cost_rs = 0.0

    # Monthly generation climatology per kWp, indexed 1..12.
    if monthly_profile is None:
        raise ValueError("monthly_profile is required")
    prof_df = pd.DataFrame(monthly_profile)
    prof_df = prof_df.copy()
    prof_df["month"] = prof_df["month"].astype(int)
    prof_df = prof_df.set_index("month")
    missing = [m for m in range(1, 13) if m not in prof_df.index or "kwh_per_kwp" not in prof_df.columns]
    if missing:
        raise ValueError(f"monthly_profile missing months: {missing}")
    kwh_per_kwp = prof_df["kwh_per_kwp"].astype(float).reindex(range(1, 13))
    if (kwh_per_kwp < 0).any() or not np.all(np.isfinite(kwh_per_kwp)):
        raise ValueError("monthly_profile contains invalid kwh_per_kwp values")

    tariff = site["tariff"]
    load_shape = fin["load_shape_hourly"]

    # Self-consumption ratio per calendar month.
    if monthly_usage_kwh <= 0:
        sc_ratio = {m: 0.0 for m in range(1, 13)}
    elif hourly_kwh_per_kwp is not None and len(hourly_kwh_per_kwp) > 0:
        split = self_consumption_split(hourly_kwh_per_kwp, system_kwp, monthly_usage_kwh, load_shape)
        sc_ratio = {int(r.month): float(r.self_consumption_ratio) for r in split.itertuples()}
    else:
        # Fallback when no hourly profile is available: monthly energy balance.
        sc_ratio = {}
        for m in range(1, 13):
            gen_m = float(kwh_per_kwp.loc[m]) * system_kwp
            sc_ratio[m] = 0.0 if gen_m <= 0 else min(1.0, monthly_usage_kwh / gen_m)

    subsidy = pm_surya_ghar_subsidy(system_kwp)
    net_cost = max(0.0, install_cost_rs - subsidy)

    rows: list[dict] = []
    cumulative = 0.0
    payback_month = None
    monthly_disc_rate = (1.0 + discount_rate) ** (1.0 / 12.0) - 1.0
    cumulative_discounted = -net_cost
    payback_month_discounted = None
    if cumulative_discounted >= 0 and net_cost == 0:
        payback_month_discounted = 0

    for yr in range(1, horizon_years + 1):
        mult = (1.0 + tariff_escalation) ** (yr - 1)
        degrade = (1.0 - degradation_rate) ** (yr - 1)
        om_year = annual_om_rs * ((1.0 + om_escalation) ** (yr - 1))
        om_month = om_year / 12.0
        replacement = inverter_replacement_cost_rs if (inverter_replacement_year == yr) else 0.0

        bill_without = energy_charge(monthly_usage_kwh, tariff, mult)
        blended = blended_tariff(monthly_usage_kwh, tariff, mult)

        for mo in range(1, 13):
            month_idx = (yr - 1) * 12 + mo
            gen = float(kwh_per_kwp.loc[mo]) * system_kwp * degrade
            self_kwh = gen * sc_ratio.get(mo, 0.0)
            export_kwh = gen - self_kwh
            grid_savings = max(0.0, bill_without - energy_charge(max(monthly_usage_kwh - self_kwh, 0.0), tariff, mult))
            export_credit = export_kwh * blended * net_metering_pct
            repl_this = replacement if mo == 1 else 0.0
            net_monthly = grid_savings + export_credit - om_month - repl_this

            cumulative += net_monthly
            cumulative_discounted += net_monthly / ((1.0 + monthly_disc_rate) ** month_idx)
            if payback_month is None and cumulative >= net_cost:
                payback_month = month_idx
            if payback_month_discounted is None and cumulative_discounted >= 0 and month_idx > 0:
                payback_month_discounted = month_idx

            rows.append({
                "month_idx": month_idx,
                "year": yr,
                "month": mo,
                "kwh_generated": round(gen, 2),
                "self_consumed_kwh": round(self_kwh, 2),
                "exported_kwh": round(export_kwh, 2),
                "tariff_multiplier": round(mult, 4),
                "grid_savings_rs": round(grid_savings, 2),
                "export_credit_rs": round(export_credit, 2),
                "om_cost_rs": round(om_month, 2),
                "replacement_cost_rs": round(repl_this, 2),
                "net_monthly_rs": round(net_monthly, 2),
                "cumulative_rs": round(cumulative, 2),
            })

    cashflows = [-net_cost] + [r["net_monthly_rs"] for r in rows]
    irr_monthly = _compute_irr(cashflows)
    irr_annual = ((1.0 + irr_monthly) ** 12 - 1.0) if irr_monthly is not None else None
    npv = _npv(monthly_disc_rate, cashflows)

    total_kwh = sum(r["kwh_generated"] for r in rows)
    total_self = sum(r["self_consumed_kwh"] for r in rows)
    total_export = sum(r["exported_kwh"] for r in rows)
    net_profit = cumulative - net_cost
    payback_years = round(payback_month / 12.0, 2) if payback_month is not None else None
    payback_discounted_years = round(payback_month_discounted / 12.0, 2) if payback_month_discounted is not None else None
    specific_yield = float(kwh_per_kwp.sum())

    site_summary = {
        "city": city,
        "name": site.get("name", city.title()),
        "lat": site["lat"],
        "lon": site["lon"],
        "altitude_m": site.get("altitude_m"),
        "tz": site.get("tz"),
        "tilt_deg": site.get("tilt_deg"),
        "azimuth_deg": site.get("azimuth_deg"),
        "discom": site.get("discom"),
    }
    if site_meta:
        for key in ("n_years", "data_start", "data_end", "annual_kwh_per_kwp", "p50_annual_kwh_per_kwp",
                    "p90_annual_kwh_per_kwp", "generated_at", "weather_source", "losses_pct_total"):
            if key in site_meta:
                site_summary[key] = site_meta[key]

    return {
        "input": {
            "system_kwp": system_kwp,
            "install_cost_rs": install_cost_rs,
            "city": city,
            "site": site_summary,
            "monthly_usage_kwh": monthly_usage_kwh,
            "net_metering_pct": net_metering_pct,
            "tariff_escalation": tariff_escalation,
            "discount_rate": discount_rate,
            "horizon_years": horizon_years,
            "degradation_rate": degradation_rate,
            "annual_om_rs": round(annual_om_rs, 2),
            "om_escalation": om_escalation,
            "inverter_replacement_year": inverter_replacement_year,
            "inverter_replacement_cost_rs": round(inverter_replacement_cost_rs, 2),
        },
        "subsidy": {
            "pm_surya_ghar_rs": subsidy,
            "net_investment_rs": round(net_cost, 2),
        },
        "result": {
            "payback_month": payback_month,
            "payback_years": payback_years,
            "payback_readable": format_payback(payback_month),
            "payback_discounted_years": payback_discounted_years,
            "net_profit_horizon_rs": round(net_profit, 0),
            "npv_rs": round(npv, 0),
            "irr_annual_pct": round(irr_annual * 100.0, 2) if irr_annual is not None else None,
            "horizon_years": horizon_years,
            "total_kwh": round(total_kwh, 1),
            "self_consumed_kwh": round(total_self, 1),
            "exported_kwh": round(total_export, 1),
            "co2_saved_tonnes": round(total_kwh * CO2_KG_PER_KWH / 1000.0, 2),
            "specific_yield_kwh_per_kwp": round(specific_yield, 1),
            "tariff_basis": {
                "discom": site.get("discom"),
                "effective_from": tariff.get("effective_from"),
                "source": tariff.get("source"),
                "note": tariff.get("note"),
                "net_metering_note": f"Exports credited at {net_metering_pct * 100:.0f}% of the consumer's blended effective tariff; "
                                     "fixed charges are not counted as savings.",
            },
        },
        "monthly_cashflow": rows,
    }
