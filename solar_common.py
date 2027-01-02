"""Shared configuration, tariff, subsidy and financial-model utilities.

Single source of truth for:
- loading ``config/config.json`` (sites, system, forecast and finance defaults)
- PM Surya Ghar subsidy slabs
- state-specific slabbed energy charges (with usage-tier tables where the
  tariff schedule changes with total consumption, e.g. Telangana / Tamil Nadu)
- per-site export credit rates (Rs/kWh) with low/base/high bands, provenance and sensitivity
- settlement modes (hourly/monthly/annual net metering, monthly net billing) and surplus
  treatments (export rate, lapse, carry-forward)
- tariff components (per-unit add-on, surcharge, FAC, duty, free units) and sourced ToU deltas
- state top-up subsidies (configurable, zero unless verified) with provenance
- robust monthly IRR (bisection with bracketing; never overflows)
- hourly self-consumption split from a generation profile, monthly usage profile
  and named/custom 24-hour load shapes
- historical weather-year outcome distribution (P10/P50/P90)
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

SETTLEMENT_MODES = {
    "hourly_net_metering",
    "monthly_net_metering",
    "annual_net_metering",
    "monthly_net_billing",
}
SETTLEMENT_TREATMENTS = {"export_rate", "lapse", "carry_forward"}
SETTLEMENT_DESCRIPTIONS = {
    "hourly_net_metering": (
        "Instantaneous self-consumption offsets retail imports; all exported kWh are credited "
        "at the site export rate."
    ),
    "monthly_net_metering": (
        "Exports first offset remaining usage within the calendar month at retail slabs; only "
        "surplus after monthly netting is credited at the site export rate."
    ),
    "annual_net_metering": (
        "Exports are banked and drawn against later imports within the financial year; leftover "
        "surplus at the settlement month is settled according to surplus_treatment."
    ),
    "monthly_net_billing": (
        "All generation is treated as exported and credited at the site export rate; household "
        "consumption is billed separately at retail (no behind-the-meter offset)."
    ),
}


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
    yearly_hourly = None
    yfile = meta.get("yearly_hourly_file")
    if yfile and (sdir / yfile).exists():
        y = pd.read_csv(sdir / yfile)
        if {"timestamp", "kwh_per_kwp"} <= set(y.columns):
            idx = pd.DatetimeIndex(pd.to_datetime(y["timestamp"]), name="timestamp")
            series = pd.Series(y["kwh_per_kwp"].to_numpy(dtype=float), index=idx, name="kwh_per_kwp")
            yearly_hourly = {
                int(year): grp.sort_index()
                for year, grp in series.groupby(series.index.year)
            }
    return {
        "meta": meta,
        "monthly": monthly,
        "hourly": hourly,
        "yearly_hourly": yearly_hourly,
        "dir": sdir,
    }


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
        if cf == 0:
            continue
        try:
            total += cf / (1.0 + rate) ** t
        except ZeroDivisionError:
            return math.copysign(math.inf, cf)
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


def _tou_slot_hours(slot: dict) -> set[int]:
    start = int(slot["start_hour"])
    end = int(slot["end_hour"])
    if start < end:
        return set(range(start, end))
    return set(range(start, 24)) | set(range(0, end))


def _resolve_tou(tariff: dict) -> dict | None:
    """Validate and resolve an enabled ToU/ToD schedule.

    Disabled or absent schedules return ``None``. An enabled schedule must
    carry full provenance (source, source_url, verified_on, confidence) and a
    non-empty slot list; overlapping slots are rejected so load-shape deltas
    can never be double-counted. Slots may optionally restrict themselves to
    specific calendar ``months`` (1-12) and may wrap past midnight.
    """
    tou = tariff.get("tou")
    if tou is None:
        return None
    if not isinstance(tou, dict):
        raise ValueError("tariff.tou must be an object or null")
    if not tou.get("enabled"):
        return None
    for field in ("source", "source_url", "verified_on", "confidence"):
        value = tou.get(field)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"enabled tariff.tou requires a non-empty '{field}'")
    confidence = tou["confidence"].strip().lower()
    if confidence not in {"low", "medium", "high"}:
        raise ValueError("enabled tariff.tou confidence must be low, medium or high")
    raw_slots = tou.get("slots")
    if not isinstance(raw_slots, list) or not raw_slots:
        raise ValueError("enabled tariff.tou requires a non-empty slots list")

    slots: list[dict] = []
    for idx, slot in enumerate(raw_slots, start=1):
        if not isinstance(slot, dict):
            raise ValueError(f"tariff.tou.slots[{idx}] must be an object")
        start = slot.get("start_hour")
        end = slot.get("end_hour")
        for name, value in (("start_hour", start), ("end_hour", end)):
            if isinstance(value, bool) or not isinstance(value, int):
                raise ValueError(f"tariff.tou.slots[{idx}].{name} must be an integer hour")
        if not 0 <= start <= 23:
            raise ValueError(f"tariff.tou.slots[{idx}].start_hour must be between 0 and 23")
        if not 1 <= end <= 24:
            raise ValueError(f"tariff.tou.slots[{idx}].end_hour must be between 1 and 24")
        if start == end:
            raise ValueError(f"tariff.tou.slots[{idx}] start_hour and end_hour must differ")
        delta = _require_finite_number(
            f"tariff.tou.slots[{idx}].delta_rs_per_kwh",
            slot.get("delta_rs_per_kwh"), minimum=-20.0, maximum=20.0,
        )
        months = slot.get("months")
        clean_months = None
        if months is not None:
            if not isinstance(months, list) or not months:
                raise ValueError(f"tariff.tou.slots[{idx}].months must be a non-empty list of months (1-12)")
            clean = []
            for m in months:
                if isinstance(m, bool) or not isinstance(m, int) or not 1 <= m <= 12:
                    raise ValueError(f"tariff.tou.slots[{idx}].months values must be integers 1-12")
                clean.append(m)
            clean_months = sorted(set(clean))
        resolved = {
            "start_hour": start,
            "end_hour": end,
            "delta_rs_per_kwh": float(delta),
        }
        if clean_months is not None:
            resolved["months"] = clean_months
        if slot.get("label") is not None:
            resolved["label"] = str(slot["label"])
        slots.append(resolved)

    for i in range(len(slots)):
        hours_i = _tou_slot_hours(slots[i])
        months_i = slots[i].get("months")
        for j in range(i + 1, len(slots)):
            if not (hours_i & _tou_slot_hours(slots[j])):
                continue
            months_j = slots[j].get("months")
            if months_i is None or months_j is None or (set(months_i) & set(months_j)):
                raise ValueError(
                    f"tariff.tou.slots[{i + 1}] and slots[{j + 1}] overlap; split schedules must not double-count hours"
                )

    resolved = {
        "enabled": True,
        "slots": slots,
        "source": tou["source"],
        "source_url": tou["source_url"],
        "verified_on": tou["verified_on"],
        "confidence": confidence,
    }
    if tou.get("note") is not None:
        resolved["note"] = tou["note"]
    return resolved


def _tou_weighted_delta(tariff: dict, load_shape=None, month: int | None = None) -> float:
    """Load-shape-weighted ToU delta in Rs/kWh (raw, before multiplier/duty).

    Returns 0 when the tariff has no enabled ``tou`` schedule. Only schedules
    with a sourced/verified block are enabled in config; unsourced ToU rates
    are never inferred. When ``month`` is supplied, slots with a ``months``
    filter apply only in those calendar months.
    """
    tou = _resolve_tou(tariff)
    if not tou:
        return 0.0
    shape = (_normalise_load_shape(load_shape) if load_shape is not None
             else np.full(24, 1.0 / 24.0))
    total = 0.0
    for hour in range(24):
        delta = 0.0
        for slot in tou["slots"]:
            slot_months = slot.get("months")
            if month is not None and slot_months and int(month) not in slot_months:
                continue
            if hour in _tou_slot_hours(slot):
                delta += float(slot["delta_rs_per_kwh"])
        total += float(shape[hour]) * delta
    return total


def energy_charge(units: float, tariff: dict, multiplier: float = 1.0,
                  load_shape=None, month: int | None = None) -> float:
    """Progressive slab energy charge for ``units`` kWh in one month.

    ``multiplier`` scales all tariff rates (used for tariff escalation).
    Applies the state's ``per_unit_addon`` (wheeling / FPPAS / duty),
    ``fac_rs_per_kwh`` (fuel adjustment), optional ``free_units_kwh`` (first
    units waived), ``surcharge_pct`` (regulatory surcharge + tax) and
    ``duty_pct`` (electricity duty on the energy charge). When the tariff has
    an enabled, sourced ``tou`` block, the load-shape-weighted ToU delta is
    included in the energy charge (seasonal slots filtered by ``month``).
    """
    units = float(units)
    if units <= 0:
        return 0.0
    slabs = _select_slabs(units, tariff)
    addon = float(tariff.get("per_unit_addon", 0.0)) * multiplier
    fac = float(tariff.get("fac_rs_per_kwh", 0.0)) * multiplier
    tou_delta = _tou_weighted_delta(tariff, load_shape, month=month) * multiplier
    surcharge = float(tariff.get("surcharge_pct", 0.0))
    duty = float(tariff.get("duty_pct", 0.0))
    free_units = max(0.0, float(tariff.get("free_units_kwh", 0.0)))

    total = 0.0
    waived = 0.0
    prev = 0.0
    for slab in slabs:
        upto = slab.get("upto_kwh")
        hi = units if upto is None else min(units, float(upto))
        if hi > prev:
            rate = float(slab["rate"]) * multiplier + addon
            total += (hi - prev) * rate
            if free_units > 0:
                free_hi = min(hi, free_units)
                if free_hi > prev:
                    waived += (free_hi - prev) * rate
        prev = max(prev, hi)
        if upto is not None and units <= float(upto):
            break
    total = total - waived + units * (fac + tou_delta)
    return total * (1.0 + surcharge) * (1.0 + duty)


def blended_tariff(units: float, tariff: dict, multiplier: float = 1.0,
                   load_shape=None, month: int | None = None) -> float:
    """Average effective Rs/kWh for a consumer using ``units`` kWh in a month.

    Used to value exported units, so exports are credited at the consumer's
    own average rate rather than an arbitrary flat number. For zero usage the
    top-slab marginal rate is used.
    """
    if units > 0:
        return energy_charge(units, tariff, multiplier, load_shape=load_shape, month=month) / units
    slabs = _select_slabs(0.0, tariff)
    top = float(slabs[-1]["rate"]) * multiplier + float(tariff.get("per_unit_addon", 0.0)) * multiplier
    top += (float(tariff.get("fac_rs_per_kwh", 0.0))
            + _tou_weighted_delta(tariff, load_shape, month=month)) * multiplier
    return top * (1.0 + float(tariff.get("surcharge_pct", 0.0))) * (
        1.0 + float(tariff.get("duty_pct", 0.0))
    )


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
                           load_shape,
                           monthly_usage_profile_kwh=None,
                           generation_factor: float = 1.0) -> pd.DataFrame:
    """Split hourly generation into self-consumed vs exported, per calendar month.

    ``hourly_kwh_per_kwp`` is a representative year of hourly generation per
    kWp (kWh). Household load is spread over the days of each month using the
    normalised 24-hour ``load_shape``. By default every month uses
    ``monthly_usage_kwh``; pass a 12-value ``monthly_usage_profile_kwh`` to
    vary usage month by month. ``generation_factor`` scales the hourly
    generation (used by the generation-yield sensitivity case). Returns one
    row per calendar month with generation, self-consumption, export and the
    self-consumption ratio (0-1).
    """
    shape = _normalise_load_shape(load_shape)
    s = pd.Series(hourly_kwh_per_kwp).astype(float).sort_index()
    if not isinstance(s.index, pd.DatetimeIndex):
        raise ValueError("hourly generation profile must have a DatetimeIndex")

    if monthly_usage_profile_kwh is None:
        profile = _validate_usage_profile(_UNSET, monthly_usage_kwh)
    else:
        profile = _validate_usage_profile(monthly_usage_profile_kwh, monthly_usage_kwh)

    idx = s.index
    gen = s.to_numpy(dtype=float) * float(system_kwp) * float(generation_factor)
    gen = np.clip(gen, 0.0, None)
    month_usage = np.asarray(profile, dtype=float)[idx.month.to_numpy(dtype=int) - 1]
    if np.any(month_usage > 0):
        days = idx.days_in_month.to_numpy(dtype=float)
        load = (month_usage / days) * shape[idx.hour.to_numpy(dtype=int)]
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


def _validate_usage_profile(monthly_usage_profile_kwh, default_value: float) -> list[float]:
    """Return 12 monthly usage values (kWh/month)."""
    if monthly_usage_profile_kwh is _UNSET or monthly_usage_profile_kwh is None:
        base = _require_finite_number("monthly_usage_kwh", default_value, minimum=0, maximum=1e6)
        return [base] * MONTHS_PER_YEAR
    if isinstance(monthly_usage_profile_kwh, (str, bytes)) or not hasattr(monthly_usage_profile_kwh, "__len__"):
        raise ValueError("monthly_usage_profile_kwh must be a list of 12 non-negative numbers")
    values = list(monthly_usage_profile_kwh)
    if len(values) != MONTHS_PER_YEAR:
        raise ValueError("monthly_usage_profile_kwh must contain exactly 12 values (Jan..Dec)")
    out = []
    for idx, value in enumerate(values, start=1):
        out.append(_require_finite_number(
            f"monthly_usage_profile_kwh[{idx}]", value, minimum=0, maximum=1e6,
        ))
    return out


def resolve_load_shape(config: dict, load_profile=_UNSET, load_shape_hourly=_UNSET) -> tuple[np.ndarray, str]:
    """Resolve the 24-hour load shape from a custom array, a named preset or config."""
    fin = config["finance"]
    profiles = fin.get("load_profiles") or {}
    if load_shape_hourly is not _UNSET and load_shape_hourly is not None:
        return _normalise_load_shape(load_shape_hourly), "custom"
    if load_profile is _UNSET or load_profile is None or (isinstance(load_profile, str) and not load_profile.strip()):
        name = fin.get("default_load_profile") or "residential"
        if profiles and name in profiles:
            return _normalise_load_shape(profiles[name]), name
        return _normalise_load_shape(fin["load_shape_hourly"]), "config"
    if not isinstance(load_profile, str):
        raise ValueError("load_profile must be a non-empty string")
    name = load_profile.strip().lower()
    if name in profiles:
        return _normalise_load_shape(profiles[name]), name
    if name == "config":
        return _normalise_load_shape(fin["load_shape_hourly"]), "config"
    available = ", ".join(sorted(profiles)) or "none"
    raise ValueError(f"Unknown load_profile '{load_profile}'. Available: {available}")


def _resolve_export_credit(site: dict, export_rate_rs_per_kwh=_UNSET,
                           net_metering_pct: float = 1.0) -> dict:
    """Resolve the per-site export credit rate and its low/base/high band.

    ``net_metering_pct`` is retained as a compatibility eligibility multiplier
    (1.0 = full site export rate, 0.0 = no export credit). It is NOT a fraction
    of the retail tariff any more.
    """
    cfg = site.get("export_credit")
    if not isinstance(cfg, dict):
        raise ValueError(
            "site config is missing export_credit.rate_rs_per_kwh; add a per-site export rate to config.json"
        )
    site_rate = _require_finite_number("export_credit.rate_rs_per_kwh", cfg.get("rate_rs_per_kwh"),
                                       minimum=0, maximum=20)
    site_low = _require_finite_number("export_credit.low_rs_per_kwh",
                                      cfg.get("low_rs_per_kwh", site_rate), minimum=0, maximum=20)
    site_high = _require_finite_number("export_credit.high_rs_per_kwh",
                                       cfg.get("high_rs_per_kwh", site_rate), minimum=0, maximum=20)
    if site_low > site_high:
        raise ValueError("export_credit.low_rs_per_kwh cannot exceed high_rs_per_kwh")
    pct = _require_finite_number("net_metering_pct", net_metering_pct, minimum=0, maximum=1)

    overridden = export_rate_rs_per_kwh is not _UNSET and export_rate_rs_per_kwh is not None
    if overridden:
        base_rate = _require_finite_number("export_rate_rs_per_kwh", export_rate_rs_per_kwh,
                                           minimum=0, maximum=20)
        effective = base_rate * pct
        effective_low = min(site_low * pct, effective)
        effective_high = max(site_high * pct, effective)
    else:
        base_rate = site_rate
        effective = base_rate * pct
        effective_low = min(site_low * pct, effective)
        effective_high = max(site_high * pct, effective)

    if overridden:
        basis = "Request override (export_rate_rs_per_kwh), band anchored to site export rate"
        source = "Request override (export_rate_rs_per_kwh)"
        source_url = None
        verified_on = None
        confidence = "override"
    else:
        basis = cfg.get("basis", "Site export credit rate (indicative)")
        source = cfg.get("source")
        source_url = cfg.get("source_url")
        verified_on = cfg.get("verified_on")
        confidence = cfg.get("confidence", "unverified")
    return {
        "rate_rs_per_kwh": round(base_rate, 4),
        "low_rs_per_kwh": round(min(site_low, base_rate if overridden else site_low), 4),
        "high_rs_per_kwh": round(max(site_high, base_rate if overridden else site_high), 4),
        "eligibility_pct": pct,
        "effective_rate_rs_per_kwh": round(effective, 4),
        "effective_low_rs_per_kwh": round(effective_low, 4),
        "effective_high_rs_per_kwh": round(effective_high, 4),
        "basis": basis,
        "source": source,
        "source_url": source_url,
        "verified_on": verified_on,
        "confidence": confidence,
        "note": cfg.get("note"),
        "overridden": bool(overridden),
    }


def _resolve_settlement(site: dict) -> dict:
    """Resolve and validate the site's net-metering/export settlement rules."""
    cfg = site.get("settlement")
    if cfg is None:
        cfg = {}
    if not isinstance(cfg, dict):
        raise ValueError("site settlement must be an object")
    mode = cfg.get("mode", "hourly_net_metering")
    if mode not in SETTLEMENT_MODES:
        raise ValueError(
            f"Unknown settlement mode '{mode}'. Supported: {', '.join(sorted(SETTLEMENT_MODES))}"
        )
    treatment = cfg.get("surplus_treatment", "export_rate")
    if treatment not in SETTLEMENT_TREATMENTS:
        raise ValueError(
            f"Unknown surplus_treatment '{treatment}'. Supported: {', '.join(sorted(SETTLEMENT_TREATMENTS))}"
        )
    settlement_month = cfg.get("settlement_month")
    bank_cap_kwh = cfg.get("bank_cap_kwh")
    expiry_months = cfg.get("carry_forward_expiry_months")
    credit_cap = cfg.get("annual_credited_export_cap_kwh")
    if mode == "annual_net_metering":
        if settlement_month is None:
            settlement_month = 3
        if isinstance(settlement_month, bool) or not isinstance(settlement_month, int) \
                or not 1 <= settlement_month <= 12:
            raise ValueError("settlement_month must be an integer between 1 and 12")
        if bank_cap_kwh is not None:
            bank_cap_kwh = _require_finite_number(
                "settlement.bank_cap_kwh", bank_cap_kwh, minimum=0, maximum=1e7)
        if expiry_months is not None:
            if isinstance(expiry_months, bool) or not isinstance(expiry_months, int) \
                    or not 1 <= expiry_months <= 60:
                raise ValueError("settlement.carry_forward_expiry_months must be an integer between 1 and 60 or null")
        if credit_cap is not None:
            credit_cap = _require_finite_number(
                "settlement.annual_credited_export_cap_kwh", credit_cap, minimum=0, maximum=1e7)
    else:
        if settlement_month is not None:
            raise ValueError(
                f"settlement_month is only supported for annual_net_metering, not '{mode}'"
            )
        if treatment != "export_rate":
            raise ValueError(
                f"surplus_treatment '{treatment}' is only supported for annual_net_metering; "
                f"mode '{mode}' requires surplus_treatment 'export_rate'"
            )
        for key, value in (
            ("bank_cap_kwh", bank_cap_kwh),
            ("carry_forward_expiry_months", expiry_months),
            ("annual_credited_export_cap_kwh", credit_cap),
        ):
            if value is not None:
                raise ValueError(f"settlement.{key} is only supported for annual_net_metering, not '{mode}'")
    return {
        "mode": mode,
        "settlement_month": settlement_month,
        "surplus_treatment": treatment,
        "description": SETTLEMENT_DESCRIPTIONS[mode],
        "bank_cap_kwh": None if bank_cap_kwh is None else round(float(bank_cap_kwh), 2),
        "carry_forward_expiry_months": expiry_months,
        "annual_credited_export_cap_kwh": None if credit_cap is None else round(float(credit_cap), 2),
        "source": cfg.get("source"),
        "source_url": cfg.get("source_url"),
        "verified_on": cfg.get("verified_on"),
        "confidence": cfg.get("confidence", "unverified"),
        "note": cfg.get("note"),
    }


def _resolve_state_subsidy(site: dict, system_kwp: float, state_subsidy_rs=_UNSET) -> float:
    """Additional state subsidy (fixed + per-kWp, capped); zero unless configured."""
    if state_subsidy_rs is not _UNSET and state_subsidy_rs is not None:
        return round(_require_finite_number("state_subsidy_rs", state_subsidy_rs,
                                            minimum=0, maximum=1e6), 2)
    cfg = site.get("state_subsidy") or {}
    if not isinstance(cfg, dict):
        raise ValueError("state_subsidy must be an object or null")
    fixed = _require_finite_number("state_subsidy.fixed_rs", cfg.get("fixed_rs", 0.0),
                                   minimum=0, maximum=1e6)
    per_kwp = _require_finite_number("state_subsidy.rs_per_kwp", cfg.get("rs_per_kwp", 0.0),
                                     minimum=0, maximum=1e6)
    total = fixed + per_kwp * float(system_kwp)
    cap = cfg.get("cap_rs")
    if cap is not None:
        total = min(total, _require_finite_number("state_subsidy.cap_rs", cap, minimum=0, maximum=1e6))
    return round(max(0.0, total), 2)


def _resolve_financing(fin: dict, net_cost: float, loan_fraction=_UNSET,
                       loan_interest_rate=_UNSET, loan_tenure_years=_UNSET) -> dict:
    """Resolve optional loan/EMI assumptions on the post-subsidy net cost.

    ``loan_fraction`` of the net investment is financed with a reducing-balance
    monthly EMI at nominal annual ``loan_interest_rate`` over
    ``loan_tenure_years``. A zero fraction disables financing.
    """
    cfg = fin.get("financing") if isinstance(fin.get("financing"), dict) else {}
    fraction = _require_finite_number(
        "loan_fraction",
        cfg.get("loan_fraction", 0.0) if loan_fraction is _UNSET else loan_fraction,
        minimum=0.0, maximum=1.0,
    )
    rate = _require_finite_number(
        "loan_interest_rate",
        cfg.get("loan_interest_rate", 0.0) if loan_interest_rate is _UNSET else loan_interest_rate,
        minimum=0.0, maximum=0.40,
    )
    tenure_raw = cfg.get("loan_tenure_years", 5) if loan_tenure_years is _UNSET else loan_tenure_years
    if isinstance(tenure_raw, bool) or not isinstance(tenure_raw, (int, float, np.integer, np.floating)) \
            or float(tenure_raw) != int(tenure_raw):
        raise ValueError("loan_tenure_years must be an integer")
    tenure = int(tenure_raw)
    if not 1 <= tenure <= 30:
        raise ValueError("loan_tenure_years must be between 1 and 30")

    principal = float(net_cost) * fraction
    months = tenure * 12
    if principal <= 1e-9:
        monthly_emi = 0.0
        principal = 0.0
    else:
        monthly_rate = rate / 12.0
        if monthly_rate == 0.0:
            monthly_emi = principal / months
        else:
            growth = (1.0 + monthly_rate) ** months
            monthly_emi = principal * monthly_rate * growth / (growth - 1.0)
    return {
        "loan_fraction": round(float(fraction), 6),
        "loan_interest_rate": round(float(rate), 6),
        "loan_tenure_years": tenure,
        "loan_tenure_months": months,
        "loan_principal_rs": round(principal, 2),
        "monthly_emi_rs": round(monthly_emi, 2),
        "upfront_equity_rs": round(max(0.0, float(net_cost) - principal), 2),
        "enabled": bool(principal > 0),
    }


def _resolve_tax(fin: dict, install_cost_rs: float, net_cost: float,
                 tax_enabled=_UNSET, tax_rate=_UNSET, depreciation_rate=_UNSET) -> dict:
    """Resolve optional accelerated-depreciation tax shield assumptions.

    Disabled by default. The tax shield is depreciation x tax_rate on a 40%
    written-down-value schedule when configured; residential self-use systems
    generally cannot claim business depreciation, so callers must opt in.
    """
    cfg = fin.get("tax") if isinstance(fin.get("tax"), dict) else {}
    enabled_raw = cfg.get("enabled", False) if tax_enabled is _UNSET else tax_enabled
    if not isinstance(enabled_raw, bool):
        raise ValueError("tax_enabled must be true or false")
    rate = _require_finite_number(
        "tax_rate",
        cfg.get("tax_rate", 0.0) if tax_rate is _UNSET else tax_rate,
        minimum=0.0, maximum=0.60,
    )
    dep_rate = _require_finite_number(
        "depreciation_rate",
        cfg.get("depreciation_rate", 0.0) if depreciation_rate is _UNSET else depreciation_rate,
        minimum=0.0, maximum=1.0,
    )
    basis_name = cfg.get("depreciation_basis", "net_investment")
    if basis_name not in {"net_investment", "install_cost"}:
        raise ValueError("finance.tax.depreciation_basis must be 'net_investment' or 'install_cost'")
    if enabled_raw and (rate <= 0.0 or dep_rate <= 0.0):
        raise ValueError("tax_enabled requires tax_rate > 0 and depreciation_rate > 0")
    basis_rs = float(net_cost) if basis_name == "net_investment" else float(install_cost_rs)
    return {
        "enabled": bool(enabled_raw),
        "tax_rate": round(float(rate), 6),
        "depreciation_rate": round(float(dep_rate), 6),
        "depreciation_basis": basis_name,
        "depreciation_basis_rs": round(basis_rs, 2),
        "source": cfg.get("source"),
        "source_url": cfg.get("source_url"),
        "verified_on": cfg.get("verified_on"),
        "confidence": cfg.get("confidence", "unverified"),
        "note": cfg.get("note"),
    }


def project_system(*, config: dict, city: str, system_kwp: float, install_cost_rs: float,
                   monthly_usage_kwh: float,
                   monthly_profile=None, hourly_kwh_per_kwp: pd.Series | None = None,
                   site_meta: dict | None = None,
                   net_metering_pct=_UNSET, tariff_escalation=_UNSET, discount_rate=_UNSET,
                   horizon_years=_UNSET, degradation_rate=_UNSET, annual_om_rs=_UNSET,
                   om_escalation=_UNSET, inverter_replacement_year=_UNSET,
                   inverter_replacement_cost_rs=_UNSET,
                   monthly_usage_profile_kwh=_UNSET, load_profile=_UNSET,
                   load_shape_hourly=_UNSET, export_rate_rs_per_kwh=_UNSET,
                   state_subsidy_rs=_UNSET, generation_factor=_UNSET,
                   loan_fraction=_UNSET, loan_interest_rate=_UNSET,
                   loan_tenure_years=_UNSET, tax_enabled=_UNSET,
                   tax_rate=_UNSET, depreciation_rate=_UNSET,
                   yearly_hourly_profiles: dict | None = None,
                   include_sensitivity: bool = True,
                   include_historical_distribution: bool = True) -> dict:
    """Project monthly cash flows and returns for a rooftop PV system.

    All money values are nominal INR. Generation comes from the site's monthly
    climatology per kWp (scaled by ``system_kwp``, degradation and an internal
    ``generation_factor`` used for sensitivity runs). Exports are credited at
    the site's configured Rs/kWh export rate (not a percentage of retail
    tariff), escalated with ``tariff_escalation``.
    """
    fin = config["finance"]
    site = get_site(city, config)
    city = city_key(city)

    system_kwp = _require_finite_number("system_kwp", system_kwp, minimum=0, strict_min=True, maximum=100.0)
    install_cost_rs = _require_finite_number("install_cost_rs", install_cost_rs, minimum=0, strict_min=True, maximum=1e9)
    monthly_usage_kwh = _require_finite_number("monthly_usage_kwh", monthly_usage_kwh, minimum=0, maximum=1e6)
    generation_factor = _require_finite_number(
        "generation_factor", 1.0 if generation_factor is _UNSET else generation_factor,
        minimum=0.1, maximum=3.0)

    usage_profile = _validate_usage_profile(monthly_usage_profile_kwh, monthly_usage_kwh)
    load_shape, load_profile_name = resolve_load_shape(config, load_profile, load_shape_hourly)

    net_metering_pct = _require_finite_number(
        "net_metering_pct", fin["net_metering_pct"] if net_metering_pct is _UNSET else net_metering_pct,
        minimum=0, maximum=1)
    export_info = _resolve_export_credit(
        site,
        export_rate_rs_per_kwh=_UNSET if export_rate_rs_per_kwh is _UNSET else export_rate_rs_per_kwh,
        net_metering_pct=net_metering_pct,
    )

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
    tou_resolved = _resolve_tou(tariff)
    settlement = _resolve_settlement(site)

    # Self-consumption ratio per calendar month.
    if sum(usage_profile) <= 0:
        sc_ratio = {m: 0.0 for m in range(1, 13)}
    elif hourly_kwh_per_kwp is not None and len(hourly_kwh_per_kwp) > 0:
        split = self_consumption_split(hourly_kwh_per_kwp, system_kwp, monthly_usage_kwh, load_shape,
                                       monthly_usage_profile_kwh=usage_profile,
                                       generation_factor=generation_factor)
        sc_ratio = {int(r.month): float(r.self_consumption_ratio) for r in split.itertuples()}
    else:
        # Fallback when no hourly profile is available: monthly energy balance.
        sc_ratio = {}
        for m in range(1, 13):
            gen_m = float(kwh_per_kwp.loc[m]) * system_kwp * generation_factor
            sc_ratio[m] = 0.0 if gen_m <= 0 else min(1.0, usage_profile[m - 1] / gen_m)

    pm_subsidy = pm_surya_ghar_subsidy(system_kwp)
    state_subsidy_overridden = state_subsidy_rs is not _UNSET and state_subsidy_rs is not None
    state_subsidy = _resolve_state_subsidy(site, system_kwp, state_subsidy_rs)
    state_cfg = site.get("state_subsidy") if isinstance(site.get("state_subsidy"), dict) else {}
    state_subsidy_basis = {
        "source": "Request override (state_subsidy_rs)" if state_subsidy_overridden
                  else state_cfg.get("source"),
        "source_url": None if state_subsidy_overridden else state_cfg.get("source_url"),
        "verified_on": None if state_subsidy_overridden else state_cfg.get("verified_on"),
        "confidence": "override" if state_subsidy_overridden
                      else state_cfg.get("confidence", "unverified"),
        "note": state_cfg.get("note"),
        "overridden": bool(state_subsidy_overridden),
    }
    total_subsidy = pm_subsidy + state_subsidy
    net_cost = max(0.0, install_cost_rs - total_subsidy)

    financing = _resolve_financing(
        fin, net_cost, loan_fraction=loan_fraction,
        loan_interest_rate=loan_interest_rate, loan_tenure_years=loan_tenure_years,
    )
    tax = _resolve_tax(
        fin, install_cost_rs, net_cost, tax_enabled=tax_enabled,
        tax_rate=tax_rate, depreciation_rate=depreciation_rate,
    )
    tax_schedule: dict[int, float] = {}
    if tax["enabled"]:
        opening = tax["depreciation_basis_rs"]
        for yr in range(1, horizon_years + 1):
            dep = opening * tax["depreciation_rate"]
            tax_schedule[yr] = dep * tax["tax_rate"]
            opening -= dep

    rows: list[dict] = []
    cumulative = 0.0
    payback_month = None
    monthly_disc_rate = (1.0 + discount_rate) ** (1.0 / 12.0) - 1.0
    cumulative_discounted = -net_cost
    payback_month_discounted = None
    if cumulative_discounted >= 0 and net_cost == 0:
        payback_month_discounted = 0

    loan_principal = financing["loan_principal_rs"]
    loan_balance = loan_principal
    loan_monthly_rate = financing["loan_interest_rate"] / 12.0
    loan_tenure_months = financing["loan_tenure_months"]
    monthly_emi = financing["monthly_emi_rs"]
    loan_months_paid = 0
    total_interest = 0.0
    total_emi_paid = 0.0
    upfront_equity = financing["upfront_equity_rs"]
    equity_cumulative = 0.0
    cumulative_equity_discounted = -upfront_equity
    payback_month_equity = None
    payback_month_equity_discounted = None
    if upfront_equity <= 1e-9:
        payback_month_equity = 0
        payback_month_equity_discounted = 0

    export_rate = export_info["effective_rate_rs_per_kwh"]
    mode = settlement["mode"]
    treatment = settlement["surplus_treatment"]
    settlement_month = settlement["settlement_month"]
    bank_cap = settlement["bank_cap_kwh"]
    expiry_months = settlement["carry_forward_expiry_months"]
    credit_cap = settlement["annual_credited_export_cap_kwh"]
    credit_cap_used = 0.0
    # Annual bank is tracked as FIFO lots: [kwh, expires_after_month_idx].
    bank_lots: list[list[float]] = []
    bank_kwh = 0.0

    def _expire_lots(month_idx: int) -> float:
        nonlocal bank_kwh, bank_lots
        expired = 0.0
        kept = []
        for qty, expires_at in bank_lots:
            if expires_at is not None and month_idx > expires_at:
                expired += qty
            else:
                kept.append([qty, expires_at])
        bank_lots = kept
        bank_kwh -= expired
        return expired

    def _draw_bank(units: float) -> float:
        nonlocal bank_kwh, bank_lots
        remaining = units
        drawn = 0.0
        new_lots = []
        for qty, expires_at in bank_lots:
            if remaining <= 1e-12:
                new_lots.append([qty, expires_at])
                continue
            take = min(qty, remaining)
            remaining -= take
            drawn += take
            if qty - take > 1e-9:
                new_lots.append([qty - take, expires_at])
        bank_lots = new_lots
        bank_kwh -= drawn
        return drawn

    def _enforce_bank_cap(month_idx: int) -> float:
        nonlocal bank_kwh, bank_lots
        removed = 0.0
        if bank_cap is not None and bank_kwh > bank_cap + 1e-9:
            excess = bank_kwh - bank_cap
            # Remove oldest lots first (FIFO) so bank balance never exceeds the cap.
            new_lots = []
            for qty, expires_at in bank_lots:
                if excess <= 1e-12:
                    new_lots.append([qty, expires_at])
                    continue
                take = min(qty, excess)
                excess -= take
                removed += take
                if qty - take > 1e-9:
                    new_lots.append([qty - take, expires_at])
            bank_lots = new_lots
            bank_kwh -= removed
        return removed

    for yr in range(1, horizon_years + 1):
        mult = (1.0 + tariff_escalation) ** (yr - 1)
        degrade = (1.0 - degradation_rate) ** (yr - 1)
        om_year = annual_om_rs * ((1.0 + om_escalation) ** (yr - 1))
        om_month = om_year / 12.0
        replacement = inverter_replacement_cost_rs if (inverter_replacement_year == yr) else 0.0

        for mo in range(1, 13):
            usage_m = usage_profile[mo - 1]
            month_idx = (yr - 1) * 12 + mo
            gen = float(kwh_per_kwp.loc[mo]) * system_kwp * degrade * generation_factor
            retail_offset = 0.0
            credited_export = 0.0
            lapsed = 0.0
            if mode == "annual_net_metering":
                lapsed += _expire_lots(month_idx)

            if mode == "monthly_net_billing":
                self_kwh = 0.0
                export_kwh = gen
                credited_export = export_kwh
                bill_without = 0.0
                grid_savings = 0.0
                export_credit = credited_export * export_rate * mult
            else:
                self_kwh = gen * sc_ratio.get(mo, 0.0)
                export_kwh = gen - self_kwh
                bill_without = energy_charge(usage_m, tariff, mult, load_shape=load_shape, month=mo)
                residual = max(usage_m - self_kwh, 0.0)

                if mode == "hourly_net_metering":
                    credited_export = export_kwh
                    charged_units = residual
                    grid_savings = max(
                        0.0,
                        bill_without - energy_charge(charged_units, tariff, mult,
                                                     load_shape=load_shape, month=mo),
                    )
                    export_credit = credited_export * export_rate * mult
                elif mode == "monthly_net_metering":
                    retail_offset = min(export_kwh, residual)
                    credited_export = export_kwh - retail_offset
                    charged_units = residual - retail_offset
                    grid_savings = max(
                        0.0,
                        bill_without - energy_charge(charged_units, tariff, mult,
                                                     load_shape=load_shape, month=mo),
                    )
                    export_credit = credited_export * export_rate * mult
                else:  # annual_net_metering
                    bank_lots.append([export_kwh, month_idx + expiry_months if expiry_months else None])
                    bank_kwh += export_kwh
                    draw = _draw_bank(min(residual, bank_kwh))
                    retail_offset = draw
                    charged_units = residual - draw
                    grid_savings = max(
                        0.0,
                        bill_without - energy_charge(charged_units, tariff, mult,
                                                     load_shape=load_shape, month=mo),
                    )
                    export_credit = 0.0
                    if settlement_month is not None and mo == settlement_month:
                        if treatment == "export_rate":
                            fresh = bank_kwh
                            if credit_cap is not None:
                                available = max(0.0, credit_cap - credit_cap_used)
                                credited_export = min(fresh, available)
                                lapsed += fresh - credited_export
                                credit_cap_used += credited_export
                            else:
                                credited_export = fresh
                            export_credit = credited_export * export_rate * mult
                            bank_lots = []
                            bank_kwh = 0.0
                        elif treatment == "lapse":
                            lapsed += bank_kwh
                            bank_lots = []
                            bank_kwh = 0.0
                        # carry_forward: bank persists across settlement months / years
                        credit_cap_used = 0.0
                    lapsed += _enforce_bank_cap(month_idx)

            repl_this = replacement if mo == 1 else 0.0
            tax_shield = tax_schedule.get(yr, 0.0) if (tax["enabled"] and mo == 12) else 0.0
            net_monthly = grid_savings + export_credit + tax_shield - om_month - repl_this

            # Loan amortisation: monthly reducing-balance EMI for the tenure.
            interest = 0.0
            principal_paid = 0.0
            emi_paid = 0.0
            if loan_balance > 1e-9 and loan_months_paid < loan_tenure_months:
                interest = loan_balance * loan_monthly_rate
                if loan_monthly_rate == 0.0:
                    principal_paid = loan_balance if loan_months_paid == loan_tenure_months - 1 \
                        else min(loan_balance, monthly_emi)
                else:
                    principal_paid = monthly_emi - interest
                    if loan_months_paid == loan_tenure_months - 1 or principal_paid > loan_balance:
                        principal_paid = loan_balance
                principal_paid = max(0.0, principal_paid)
                emi_paid = principal_paid + interest
                loan_balance = max(0.0, loan_balance - principal_paid)
                loan_months_paid += 1
                total_interest += interest
                total_emi_paid += emi_paid
            net_after_financing = net_monthly - emi_paid

            cumulative += net_monthly
            cumulative_discounted += net_monthly / ((1.0 + monthly_disc_rate) ** month_idx)
            if payback_month is None and cumulative >= net_cost:
                payback_month = month_idx
            if payback_month_discounted is None and cumulative_discounted >= 0 and month_idx > 0:
                payback_month_discounted = month_idx

            equity_cumulative += net_after_financing
            cumulative_equity_discounted += net_after_financing / ((1.0 + monthly_disc_rate) ** month_idx)
            if payback_month_equity is None and equity_cumulative >= upfront_equity:
                payback_month_equity = month_idx
            if payback_month_equity_discounted is None and cumulative_equity_discounted >= 0 and month_idx > 0:
                payback_month_equity_discounted = month_idx

            rows.append({
                "month_idx": month_idx,
                "year": yr,
                "month": mo,
                "kwh_generated": round(gen, 2),
                "self_consumed_kwh": round(self_kwh, 2),
                "exported_kwh": round(export_kwh, 2),
                "retail_offset_kwh": round(retail_offset, 2),
                "credited_export_kwh": round(credited_export, 2),
                "lapsed_kwh": round(lapsed, 2),
                "bank_close_kwh": round(bank_kwh, 2),
                "tariff_multiplier": round(mult, 4),
                "export_rate_rs_per_kwh": round(export_rate * mult, 4),
                "grid_savings_rs": round(grid_savings, 2),
                "export_credit_rs": round(export_credit, 2),
                "tax_shield_rs": round(tax_shield, 2),
                "om_cost_rs": round(om_month, 2),
                "replacement_cost_rs": round(repl_this, 2),
                "net_monthly_rs": round(net_monthly, 2),
                "cumulative_rs": round(cumulative, 2),
                "emi_rs": round(emi_paid, 2),
                "principal_rs": round(principal_paid, 2),
                "interest_rs": round(interest, 2),
                "net_monthly_after_financing_rs": round(net_after_financing, 2),
                "equity_cumulative_rs": round(equity_cumulative, 2),
            })

    cashflows = [-net_cost] + [r["net_monthly_rs"] for r in rows]
    irr_monthly = _compute_irr(cashflows)
    irr_annual = ((1.0 + irr_monthly) ** 12 - 1.0) if irr_monthly is not None else None
    npv = _npv(monthly_disc_rate, cashflows)

    equity_cashflows = [-upfront_equity] + [r["net_monthly_after_financing_rs"] for r in rows]
    equity_irr_monthly = _compute_irr(equity_cashflows)
    equity_irr_annual = ((1.0 + equity_irr_monthly) ** 12 - 1.0) if equity_irr_monthly is not None else None
    equity_npv = _npv(monthly_disc_rate, equity_cashflows)
    equity_net_profit = equity_cumulative - upfront_equity
    financing.update({
        "total_interest_rs": round(total_interest, 2),
        "total_payment_rs": round(total_emi_paid, 2),
        "loan_outstanding_at_horizon_rs": round(loan_balance, 2),
        "equity_result": {
            "payback_month": payback_month_equity,
            "payback_years": round(payback_month_equity / 12.0, 2)
                            if payback_month_equity is not None else None,
            "payback_readable": format_payback(payback_month_equity),
            "payback_discounted_years": round(payback_month_equity_discounted / 12.0, 2)
                                        if payback_month_equity_discounted is not None else None,
            "net_profit_horizon_rs": round(equity_net_profit, 0),
            "npv_rs": round(equity_npv, 0),
            "irr_annual_pct": round(equity_irr_annual * 100.0, 2)
                              if equity_irr_annual is not None else None,
        },
        "note": (
            "Project-level result remains unlevered (net investment at t=0). The equity_result "
            "discounts the upfront equity outflow and monthly savings net of EMI at the same discount rate. "
            "Interest rate and tenure are user assumptions, not sourced market quotes."
        ),
    })
    total_tax_shield = sum(tax_schedule.values())
    tax.update({
        "total_tax_shield_rs": round(total_tax_shield, 2),
        "note": tax.get("note") or (
            "Optional business-owner accelerated-depreciation tax shield on a written-down-value schedule; "
            "disabled by default. Residential self-use systems generally cannot claim business depreciation. "
            "Tax rate, depreciation rate and cost basis are user/config assumptions; verify with a tax adviser."
        ),
    })

    total_kwh = sum(r["kwh_generated"] for r in rows)
    total_self = sum(r["self_consumed_kwh"] for r in rows)
    total_export = sum(r["exported_kwh"] for r in rows)
    total_retail_offset = sum(r["retail_offset_kwh"] for r in rows)
    total_credited_export = sum(r["credited_export_kwh"] for r in rows)
    total_lapsed = sum(r["lapsed_kwh"] for r in rows)
    net_profit = cumulative - net_cost
    payback_years = round(payback_month / 12.0, 2) if payback_month is not None else None
    payback_discounted_years = round(payback_month_discounted / 12.0, 2) if payback_month_discounted is not None else None
    specific_yield = float(kwh_per_kwp.sum()) * generation_factor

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
                    "p90_annual_kwh_per_kwp", "generated_at", "weather_source", "losses_pct_total",
                    "generation_basis", "layout_mode", "requested_kwp", "system_kwp_ref",
                    "inverter", "inverter_paco_w", "dc_ac_ratio", "modules_total",
                    "horizon_shading_loss_pct"):
            if key in site_meta:
                site_summary[key] = site_meta[key]

    export_note = (
        f"Settlement: {settlement['mode']}. {settlement['description']} "
        f"Surplus credited at Rs {export_info['effective_rate_rs_per_kwh']:.2f}/kWh "
        f"(site rate Rs {export_info['rate_rs_per_kwh']:.2f} x eligibility {net_metering_pct * 100:.0f}%), "
        "escalated with tariff escalation. Fixed charges are not counted as savings. "
        "ToU adjustments (where configured) are applied to the energy charge using the load shape. "
        "Check the settlement source/confidence caveats in config/config.json."
    )

    tariff_basis = {
        "discom": site.get("discom"),
        "effective_from": tariff.get("effective_from"),
        "source": tariff.get("source"),
        "source_url": tariff.get("source_url"),
        "verified_on": tariff.get("verified_on"),
        "confidence": tariff.get("confidence", "unverified"),
        "note": tariff.get("note"),
        "per_unit_addon_rs": tariff.get("per_unit_addon", 0.0),
        "fac_rs_per_kwh": tariff.get("fac_rs_per_kwh", 0.0),
        "duty_pct": tariff.get("duty_pct", 0.0),
        "free_units_kwh": tariff.get("free_units_kwh", 0.0),
        "tou": tou_resolved,
        "settlement": settlement,
        "net_metering_note": export_note,
        "export_credit": export_info,
    }

    output = {
        "input": {
            "system_kwp": system_kwp,
            "install_cost_rs": install_cost_rs,
            "city": city,
            "site": site_summary,
            "monthly_usage_kwh": monthly_usage_kwh,
            "monthly_usage_profile_kwh": [round(v, 2) for v in usage_profile],
            "annual_usage_kwh": round(sum(usage_profile), 1),
            "load_profile": load_profile_name,
            "load_shape_hourly": [round(float(v), 6) for v in load_shape],
            "net_metering_pct": net_metering_pct,
            "export_rate_rs_per_kwh": export_info["effective_rate_rs_per_kwh"],
            "settlement_mode": mode,
            "state_subsidy_rs": state_subsidy,
            "tariff_escalation": tariff_escalation,
            "discount_rate": discount_rate,
            "horizon_years": horizon_years,
            "degradation_rate": degradation_rate,
            "annual_om_rs": round(annual_om_rs, 2),
            "om_escalation": om_escalation,
            "inverter_replacement_year": inverter_replacement_year,
            "inverter_replacement_cost_rs": round(inverter_replacement_cost_rs, 2),
            "loan_fraction": financing["loan_fraction"],
            "loan_interest_rate": financing["loan_interest_rate"],
            "loan_tenure_years": financing["loan_tenure_years"],
            "tax_enabled": tax["enabled"],
            "tax_rate": tax["tax_rate"],
            "depreciation_rate": tax["depreciation_rate"],
        },
        "subsidy": {
            "pm_surya_ghar_rs": pm_subsidy,
            "state_subsidy_rs": round(state_subsidy, 2),
            "state_subsidy_basis": state_subsidy_basis,
            "total_subsidy_rs": round(total_subsidy, 2),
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
            "retail_offset_kwh": round(total_retail_offset, 1),
            "credited_export_kwh": round(total_credited_export, 1),
            "lapsed_kwh": round(total_lapsed, 1),
            "tax_shield_total_rs": round(total_tax_shield, 2),
            "co2_saved_tonnes": round(total_kwh * CO2_KG_PER_KWH / 1000.0, 2),
            "specific_yield_kwh_per_kwp": round(specific_yield, 1),
            "tariff_basis": tariff_basis,
        },
        "financing": financing,
        "tax": tax,
        "warnings": [],
        "monthly_cashflow": rows,
    }

    variant_base = dict(
        config=config, city=city, system_kwp=system_kwp, install_cost_rs=install_cost_rs,
        monthly_usage_kwh=monthly_usage_kwh, monthly_profile=monthly_profile,
        hourly_kwh_per_kwp=hourly_kwh_per_kwp, site_meta=site_meta,
        net_metering_pct=net_metering_pct, tariff_escalation=tariff_escalation,
        discount_rate=discount_rate, horizon_years=horizon_years,
        degradation_rate=degradation_rate, annual_om_rs=annual_om_rs,
        om_escalation=om_escalation, inverter_replacement_year=inverter_replacement_year,
        inverter_replacement_cost_rs=inverter_replacement_cost_rs,
        monthly_usage_profile_kwh=usage_profile, load_shape_hourly=load_shape,
        state_subsidy_rs=state_subsidy if state_subsidy_overridden else _UNSET,
        export_rate_rs_per_kwh=export_info["rate_rs_per_kwh"],
        loan_fraction=financing["loan_fraction"],
        loan_interest_rate=financing["loan_interest_rate"],
        loan_tenure_years=financing["loan_tenure_years"],
        tax_enabled=tax["enabled"],
        tax_rate=tax["tax_rate"],
        depreciation_rate=tax["depreciation_rate"],
        yearly_hourly_profiles=None,
        include_sensitivity=False,
        include_historical_distribution=False,
    )

    def variant(**overrides) -> dict:
        kwargs = dict(variant_base)
        kwargs.update(overrides)
        return project_system(**kwargs)

    # ── Historical-year outcome distribution ────────────────────────────
    if include_historical_distribution and yearly_hourly_profiles:
        outcomes = []
        for year in sorted(yearly_hourly_profiles):
            yearly_series = yearly_hourly_profiles[year]
            if yearly_series is None or len(yearly_series) == 0:
                continue
            s = pd.Series(yearly_series).astype(float).sort_index()
            if not isinstance(s.index, pd.DatetimeIndex):
                continue
            by_month = s.groupby(s.index.month).sum().reindex(range(1, 13)).fillna(0.0)
            year_profile = [{"month": m, "kwh_per_kwp": float(by_month.loc[m])} for m in range(1, 13)]
            try:
                year_out = variant(monthly_profile=year_profile, hourly_kwh_per_kwp=s)
            except ValueError:
                continue
            yr = year_out["result"]
            outcomes.append({
                "year": int(year),
                "npv_rs": yr["npv_rs"],
                "payback_month": yr["payback_month"],
                "irr_annual_pct": yr["irr_annual_pct"],
                "net_profit_horizon_rs": yr["net_profit_horizon_rs"],
                "total_kwh": yr["total_kwh"],
                "specific_yield_kwh_per_kwp": yr["specific_yield_kwh_per_kwp"],
            })

        if outcomes:
            def _pct(metric: str) -> dict:
                vals = [float(r[metric]) for r in outcomes if r.get(metric) is not None]
                if not vals:
                    return {"p10": None, "p50": None, "p90": None}
                if metric == "payback_month":
                    # Higher is worse: the cautious P90 case is the longer payback
                    # (90th percentile of months), while P10 is the shorter upside.
                    p10, p50, p90 = np.percentile(vals, [10, 50, 90])
                else:
                    # Solar exceedance convention: P90 is the cautious/downside figure,
                    # i.e. the 10th percentile of higher-is-better outcomes, and P10 is
                    # the optimistic 90th percentile. Thus P90 <= P50 <= P10.
                    p10, p50, p90 = np.percentile(vals, [90, 50, 10])
                return {
                    "p10": round(float(p10), 2),
                    "p50": round(float(p50), 2),
                    "p90": round(float(p90), 2),
                }

            output["yield_distribution"] = {
                "method": "historical_weather_years",
                "years": [r["year"] for r in outcomes],
                "outcomes": outcomes,
                "percentiles": {
                    "npv_rs": _pct("npv_rs"),
                    "payback_month": _pct("payback_month"),
                    "irr_annual_pct": _pct("irr_annual_pct"),
                    "net_profit_horizon_rs": _pct("net_profit_horizon_rs"),
                    "total_kwh": _pct("total_kwh"),
                    "specific_yield_kwh_per_kwp": _pct("specific_yield_kwh_per_kwp"),
                },
                "base_case": {
                    "npv_rs": output["result"]["npv_rs"],
                    "payback_month": output["result"]["payback_month"],
                    "irr_annual_pct": output["result"]["irr_annual_pct"],
                    "net_profit_horizon_rs": output["result"]["net_profit_horizon_rs"],
                },
                "note": (
                    "Solar exceedance convention across each historical weather year's own hourly "
                    "profile: P90 is the cautious/downside case (lower NPV/IRR/yield, longer payback), "
                    "P50 the median and P10 the upside case; the headline result remains the "
                    "multi-year climatology base case."
                ),
            }

    if not include_sensitivity:
        return output

    # ── Sensitivity analysis (one driver at a time around the base case) ──
    def summary(out: dict) -> dict:
        r = out["result"]
        return {
            "payback_month": r["payback_month"],
            "payback_readable": r["payback_readable"],
            "npv_rs": r["npv_rs"],
            "irr_annual_pct": r["irr_annual_pct"],
            "net_profit_horizon_rs": r["net_profit_horizon_rs"],
        }

    export_scenarios = []
    for case, rate in (("low", export_info["effective_low_rs_per_kwh"]),
                       ("base", export_info["effective_rate_rs_per_kwh"]),
                       ("high", export_info["effective_high_rs_per_kwh"])):
        if case == "base" or abs(rate - export_info["effective_rate_rs_per_kwh"]) < 1e-12:
            stats = summary(output)
        else:
            stats = summary(variant(net_metering_pct=1.0, export_rate_rs_per_kwh=rate))
        export_scenarios.append({"case": case, "export_rate_rs_per_kwh": round(rate, 2), **stats})

    tornado_specs = [
        {
            "driver": "export_rate", "label": "Export credit rate",
            "low_label": f"Rs {export_info['effective_low_rs_per_kwh']:.2f}/kWh",
            "high_label": f"Rs {export_info['effective_high_rs_per_kwh']:.2f}/kWh",
            "low": dict(net_metering_pct=1.0, export_rate_rs_per_kwh=export_info["effective_low_rs_per_kwh"]),
            "high": dict(net_metering_pct=1.0, export_rate_rs_per_kwh=export_info["effective_high_rs_per_kwh"]),
        },
        {
            "driver": "tariff_escalation", "label": "Tariff escalation",
            "low_label": f"{max(0.0, tariff_escalation - 0.02) * 100:.1f}%/yr",
            "high_label": f"{min(0.25, tariff_escalation + 0.02) * 100:.1f}%/yr",
            "low": dict(tariff_escalation=max(0.0, tariff_escalation - 0.02)),
            "high": dict(tariff_escalation=min(0.25, tariff_escalation + 0.02)),
        },
        {
            "driver": "discount_rate", "label": "Discount rate",
            "low_label": f"{max(0.0, discount_rate - 0.02) * 100:.1f}%",
            "high_label": f"{min(0.30, discount_rate + 0.02) * 100:.1f}%",
            "low": dict(discount_rate=max(0.0, discount_rate - 0.02)),
            "high": dict(discount_rate=min(0.30, discount_rate + 0.02)),
        },
        {
            "driver": "install_cost_rs", "label": "Installed cost",
            "low_label": f"Rs {install_cost_rs * 0.8:,.0f}",
            "high_label": f"Rs {install_cost_rs * 1.2:,.0f}",
            "low": dict(install_cost_rs=install_cost_rs * 0.8),
            "high": dict(install_cost_rs=install_cost_rs * 1.2),
        },
        {
            "driver": "degradation_rate", "label": "Panel degradation",
            "low_label": f"{max(0.0, degradation_rate - 0.002) * 100:.1f}%/yr",
            "high_label": f"{min(0.05, degradation_rate + 0.002) * 100:.1f}%/yr",
            "low": dict(degradation_rate=max(0.0, degradation_rate - 0.002)),
            "high": dict(degradation_rate=min(0.05, degradation_rate + 0.002)),
        },
        {
            "driver": "monthly_usage_kwh", "label": "Electricity use",
            "low_label": "-20%",
            "high_label": "+20%",
            "low": dict(monthly_usage_profile_kwh=[v * 0.8 for v in usage_profile]),
            "high": dict(monthly_usage_profile_kwh=[v * 1.2 for v in usage_profile]),
        },
        {
            "driver": "generation", "label": "Generation yield",
            "low_label": "-10%",
            "high_label": "+10%",
            "low": dict(generation_factor=generation_factor * 0.9),
            "high": dict(generation_factor=generation_factor * 1.1),
        },
        {
            "driver": "annual_om_rs", "label": "Annual O&M",
            "low_label": f"Rs {annual_om_rs * 0.75:,.0f}",
            "high_label": f"Rs {annual_om_rs * 1.25:,.0f}",
            "low": dict(annual_om_rs=annual_om_rs * 0.75),
            "high": dict(annual_om_rs=annual_om_rs * 1.25),
        },
    ]

    tornado = []
    for spec in tornado_specs:
        lo_kw, hi_kw = spec["low"], spec["high"]
        if lo_kw == hi_kw:
            continue
        try:
            lo_stats = summary(variant(**lo_kw))
            hi_stats = summary(variant(**hi_kw))
        except ValueError:
            continue
        row = {
            "driver": spec["driver"],
            "label": spec["label"],
            "low_label": spec["low_label"],
            "high_label": spec["high_label"],
            "npv_low_rs": lo_stats["npv_rs"],
            "npv_high_rs": hi_stats["npv_rs"],
            "npv_swing_rs": abs(hi_stats["npv_rs"] - lo_stats["npv_rs"]),
            "payback_low_month": lo_stats["payback_month"],
            "payback_high_month": hi_stats["payback_month"],
            "irr_low_pct": lo_stats["irr_annual_pct"],
            "irr_high_pct": hi_stats["irr_annual_pct"],
        }
        tornado.append(row)
    tornado.sort(key=lambda r: r["npv_swing_rs"], reverse=True)

    output["sensitivity"] = {
        "export_compensation": {
            "scenarios": export_scenarios,
            "note": (
                "Low/base/high site export rates under this site's configured settlement mode. "
                "See tariff_basis.settlement for banking/lapse rules."
            ),
        },
        "tornado": tornado,
        "tornado_basis": (
            f"{horizon_years}-year NPV at a {discount_rate * 100:.1f}% discount rate; one driver varied at a time."
        ),
        "base_npv_rs": output["result"]["npv_rs"],
    }
    return output


def comparison_row(projection: dict) -> dict:
    """Flatten one projection into a comparison/batch export row."""
    inp = projection["input"]
    res = projection["result"]
    sub = projection["subsidy"]
    site = inp["site"]
    dist = (projection.get("yield_distribution") or {}).get("percentiles", {})
    financing = projection.get("financing") or {}
    equity = financing.get("equity_result") or {}
    tax = projection.get("tax") or {}
    settlement = res.get("tariff_basis", {}).get("settlement", {})
    row = {
        "label": f"{site.get('name', inp['city'].title())} {inp['system_kwp']:g} kWp",
        "city": inp["city"],
        "name": site.get("name"),
        "system_kwp": inp["system_kwp"],
        "install_cost_rs": inp["install_cost_rs"],
        "monthly_usage_kwh": inp["monthly_usage_kwh"],
        "settlement_mode": inp.get("settlement_mode"),
        "settlement_surplus_treatment": settlement.get("surplus_treatment"),
        "bank_cap_kwh": settlement.get("bank_cap_kwh"),
        "carry_forward_expiry_months": settlement.get("carry_forward_expiry_months"),
        "annual_credited_export_cap_kwh": settlement.get("annual_credited_export_cap_kwh"),
        "export_rate_rs_per_kwh": inp["export_rate_rs_per_kwh"],
        "total_subsidy_rs": sub["total_subsidy_rs"],
        "net_investment_rs": sub["net_investment_rs"],
        "loan_principal_rs": financing.get("loan_principal_rs", 0.0),
        "monthly_emi_rs": financing.get("monthly_emi_rs", 0.0),
        "upfront_equity_rs": financing.get("upfront_equity_rs", sub["net_investment_rs"]),
        "equity_payback_month": equity.get("payback_month"),
        "equity_npv_rs": equity.get("npv_rs"),
        "equity_irr_annual_pct": equity.get("irr_annual_pct"),
        "equity_net_profit_horizon_rs": equity.get("net_profit_horizon_rs"),
        "tax_shield_total_rs": tax.get("total_tax_shield_rs", res.get("tax_shield_total_rs", 0.0)),
        "payback_month": res["payback_month"],
        "payback_readable": res["payback_readable"],
        "payback_discounted_years": res["payback_discounted_years"],
        "npv_rs": res["npv_rs"],
        "npv_p10_rs": dist.get("npv_rs", {}).get("p10"),
        "npv_p50_rs": dist.get("npv_rs", {}).get("p50"),
        "npv_p90_rs": dist.get("npv_rs", {}).get("p90"),
        "irr_annual_pct": res["irr_annual_pct"],
        "net_profit_horizon_rs": res["net_profit_horizon_rs"],
        "total_kwh": res["total_kwh"],
        "self_consumed_kwh": res["self_consumed_kwh"],
        "exported_kwh": res["exported_kwh"],
        "retail_offset_kwh": res.get("retail_offset_kwh"),
        "credited_export_kwh": res.get("credited_export_kwh"),
        "lapsed_kwh": res.get("lapsed_kwh"),
        "specific_yield_kwh_per_kwp": res["specific_yield_kwh_per_kwp"],
        "co2_saved_tonnes": res["co2_saved_tonnes"],
        "warnings": " | ".join(w.get("message", "") for w in projection.get("warnings", [])),
    }
    return row
