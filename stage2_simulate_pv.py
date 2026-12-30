"""Stage 2 — PV Physics Simulation + Horizon Shading.

Runs pvlib ModelChain on the hourly weather fetched in Stage 1 for a site
defined in ``config/config.json``. Differences from the first version:

- Site coordinates, altitude, timezone, tilt and azimuth come from config.
- The raw weather file must match its Stage 1 metadata (coordinates + sha256),
  so weather from one location can never be simulated as another.
- System losses are actually applied (PLUS explicit PVWatts ``losses_model``).
- The inverter is sized to the configured DC/AC ratio (auto-selected from CEC).
- Horizon shading blocks beam irradiance only (diffuse light is retained)
  instead of zeroing AC output.

Usage:
    python stage2_simulate_pv.py --city delhi
    python stage2_simulate_pv.py --city all
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import sys
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import pvlib

from solar_common import city_key, load_config

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
RAW_DIR = Path(os.environ.get("SOLAR_RAW_DIR", DATA_DIR / "raw"))
PROCESSED_DIR = Path(os.environ.get("SOLAR_PROCESSED_DIR", DATA_DIR / "processed"))
LOG_DIR = BASE_DIR / "logs"
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
LOG_DIR.mkdir(exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler(LOG_DIR / "stage2_simulate.log", mode="a", encoding="utf-8"),
        logging.StreamHandler(sys.stdout),
    ],
)
log = logging.getLogger("stage2")

RENAME = {
    "ALLSKY_SFC_SW_DWN": "ghi",
    "ALLSKY_SFC_SW_DNI": "dni",
    "ALLSKY_SFC_SW_DIFF": "dhi",
    "T2M": "temp_air",
    "WS10M": "wind_speed",
}
REQUIRED = ["ghi", "dni", "dhi", "temp_air", "wind_speed"]


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


@lru_cache(maxsize=2)
def _sam_db(name: str) -> pd.DataFrame:
    return pvlib.pvsystem.retrieve_sam(name)


def select_inverter(dc_kw: float, target_ratio: float = 1.2, vac: float = 240.0) -> str:
    """Pick the CEC inverter whose AC rating is closest to ``dc_kw / target_ratio``."""
    db = _sam_db("CECInverter")
    db = db.loc[:, db.columns != "Metadata"].copy() if "Metadata" in db.columns else db
    vacs = pd.to_numeric(db.loc["Vac"], errors="coerce")
    paco = pd.to_numeric(db.loc["Paco"], errors="coerce")
    pdco = pd.to_numeric(db.loc["Pdco"], errors="coerce")
    ratio = dc_kw / (paco / 1000.0)
    base = (paco > 0) & (pdco > 0) & (ratio >= 1.0) & (ratio <= 1.35)
    mask = base & vacs.between(vac - 12.0, vac + 12.0)
    if not mask.any():
        mask = base & vacs.between(208.0, 277.0)
    if not mask.any():
        mask = base
    cand = pd.DataFrame({"name": db.columns[mask.to_numpy()],
                         "paco": paco[mask].to_numpy(),
                         "vac": vacs[mask].to_numpy()})
    target_w = dc_kw * 1000.0 / target_ratio
    cand["distance"] = (cand["paco"] - target_w).abs()
    cand = cand.sort_values(["distance", "name"])
    return str(cand.iloc[0]["name"])


def horizon_elevation(azimuth_deg: np.ndarray, horizon_cfg: dict) -> np.ndarray:
    """Horizon elevation (degrees) as a function of azimuth."""
    profile = horizon_cfg.get("profile")
    if profile:
        # Normalise azimuths, keep the highest obstruction per azimuth, then
        # interpolate cyclically over 0..360 degrees.
        by_az: dict[float, float] = {}
        for a, e in profile:
            az_key = round(float(a) % 360.0, 6)
            by_az[az_key] = max(float(e), by_az.get(az_key, -np.inf))
        pts = sorted(by_az.items())
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        left = (xs[-1] - 360.0, ys[-1])
        right = (xs[0] + 360.0, ys[0])
        if xs[0] > 0.0:
            xs.insert(0, left[0])
            ys.insert(0, left[1])
        xs.append(right[0])
        ys.append(right[1])
        az = np.mod(azimuth_deg, 360.0)
        return np.interp(az, xs, ys)
    return np.full_like(azimuth_deg, float(horizon_cfg.get("elevation_deg", 5.0)), dtype=float)


def simulate(city: str = "delhi", config: dict | None = None, *,
             target_kwp: float | None = None,
             output_dir: Path | None = None,
             output_stem: str | None = None) -> pd.DataFrame:
    """Simulate hourly AC power for ``city`` and write processed data + metadata.

    With ``target_kwp`` the DC array is rebuilt for that capacity (module count
    rounded to the nearest whole module), the inverter is auto-selected for the
    resulting DC/AC ratio, and the pvlib model is re-run. This is used by the
    optional per-system re-simulation cache. ``output_dir`` and ``output_stem``
    keep custom runs separate from the reference site artifacts.
    """
    config = config or load_config()
    key = city_key(city)
    sites = config["sites"]
    if key not in sites:
        raise KeyError(f"Unknown city '{city}'. Supported: {', '.join(sorted(sites))}")
    site = sites[key]
    scfg = config["system"]
    out_dir = Path(output_dir) if output_dir else PROCESSED_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = output_stem or key
    if target_kwp is not None:
        if isinstance(target_kwp, bool) or not isinstance(target_kwp, (int, float)) \
                or not np.isfinite(float(target_kwp)) or not 0.1 <= float(target_kwp) <= 100.0:
            raise ValueError("target_kwp must be a finite number between 0.1 and 100")

    raw_csv = RAW_DIR / f"{key}_hourly.csv"
    raw_meta_path = RAW_DIR / f"{key}_meta.json"
    out_csv = out_dir / f"{stem}_hourly.csv"
    out_meta_path = out_dir / f"{stem}_sim_meta.json"

    if not raw_csv.exists() or not raw_meta_path.exists():
        raise FileNotFoundError(
            f"Raw weather for '{key}' not found at {raw_csv}. Run stage1_fetch_weather.py --city {key} first."
        )
    raw_meta = json.loads(raw_meta_path.read_text(encoding="utf-8"))

    # --- Location consistency checks (this is what prevents the old 45N bug) ---
    if abs(float(raw_meta["lat"]) - float(site["lat"])) > 1e-4 or \
            abs(float(raw_meta["lon"]) - float(site["lon"])) > 1e-4:
        raise ValueError(
            f"Location mismatch: weather file {raw_csv.name} is for "
            f"({raw_meta['lat']}, {raw_meta['lon']}) but site '{key}' is configured at "
            f"({site['lat']}, {site['lon']}). Refusing to simulate."
        )
    if raw_meta.get("sha256") != _sha256(raw_csv):
        raise ValueError(
            f"Integrity check failed: {raw_csv.name} does not match the checksum in {raw_meta_path.name}. "
            "Re-run stage1_fetch_weather.py --force."
        )

    lat, lon, altitude = float(site["lat"]), float(site["lon"]), float(site.get("altitude_m", 0))
    tz = site["tz"]
    tilt = site.get("tilt_deg")
    if tilt is None:
        tilt = abs(lat)
    azimuth = float(site.get("azimuth_deg", scfg.get("surface_azimuth_deg", 180.0)))

    log.info("[%s] Loading %s (%s rows, UTC)", key, raw_csv.name, f"{raw_meta['rows']:,}")
    df = pd.read_csv(raw_csv, index_col="Timestamp", parse_dates=True)
    if df.index.tz is None:
        df.index = df.index.tz_localize("UTC")
    df.index = df.index.tz_convert(tz)
    df.index.name = "Timestamp"
    df = df.sort_index()
    df = df[~df.index.duplicated(keep="first")]

    pv_df = df.rename(columns=RENAME)
    missing_cols = [c for c in REQUIRED if c not in pv_df.columns]
    if missing_cols:
        raise ValueError(f"Missing weather columns after rename: {missing_cols}")
    pv_df = pv_df.dropna(subset=REQUIRED)
    log.info("[%s] %s local rows after NaN drop | tz=%s", key, f"{len(pv_df):,}", tz)

    # --- System definition from config ---
    module_name = scfg["module_name"]
    inverter_name = scfg.get("inverter_name", "auto")
    module_params = _sam_db("CECMod")[module_name]
    if target_kwp is None:
        modules_per_string = int(scfg["modules_per_string"])
        strings = int(scfg["strings_per_inverter"])
        n_modules = modules_per_string * strings
        layout_mode = "configured"
    else:
        # Round to the nearest whole module; keep all modules in one series
        # string so the DC nameplate matches the requested size. Electrical
        # string voltage is not validated by this financial simulation.
        module_stc_w = float(module_params["STC"])
        n_modules = max(1, int(round(float(target_kwp) * 1000.0 / module_stc_w)))
        modules_per_string = n_modules
        strings = 1
        layout_mode = "resimulated"
    kwp = n_modules * float(module_params["STC"]) / 1000.0
    if inverter_name in (None, "", "auto"):
        inverter_name = select_inverter(kwp, float(scfg.get("dc_ac_ratio_target", 1.2)),
                                        float(scfg.get("inverter_ac_voltage", 240.0)))
    inverter_params = _sam_db("CECInverter")[inverter_name]
    inverter_paco = float(inverter_params["Paco"])
    dc_ac_ratio = kwp * 1000.0 / inverter_paco

    tcfg = scfg.get("temperature_model", {"type": "sapm", "rack": "open_rack_glass_glass"})
    temp_params = pvlib.temperature.TEMPERATURE_MODEL_PARAMETERS[tcfg["type"]][tcfg["rack"]]

    losses_pct = {k: float(v) for k, v in scfg["losses_pct"].items()}
    losses_total_pct = float(sum(losses_pct.values()))

    location = pvlib.location.Location(latitude=lat, longitude=lon, tz=tz, altitude=altitude)
    system = pvlib.pvsystem.PVSystem(
        surface_tilt=float(tilt),
        surface_azimuth=float(azimuth),
        module_parameters=module_params,
        inverter_parameters=inverter_params,
        temperature_model_parameters=temp_params,
        modules_per_string=modules_per_string,
        strings_per_inverter=strings,
        losses_parameters=losses_pct,
    )
    mc = pvlib.modelchain.ModelChain(
        system, location, aoi_model="physical", spectral_model="no_loss", losses_model="pvwatts"
    )
    log.info("[%s] ModelChain: %.2f kWp DC, inverter=%s (%.0f W AC, DC/AC=%.2f), losses=%.1f%% (model=%s)",
             key, kwp, inverter_name, inverter_paco, dc_ac_ratio, losses_total_pct, mc.losses_model.__name__)
    mc.run_model(pv_df)
    ac_unshaded = mc.results.ac.fillna(0.0).clip(lower=0.0)
    ac_unshaded.name = "simulated_ac_power_W"

    # --- Horizon shading: block beam only, keep diffuse ---
    solpos = location.get_solarposition(pv_df.index)
    horizon = horizon_elevation(solpos["azimuth"].to_numpy(dtype=float), scfg.get("horizon_shading", {}))
    sun_up = solpos["elevation"].to_numpy(dtype=float) > 0.0
    blocked = sun_up & (solpos["elevation"].to_numpy(dtype=float) <= horizon)

    total_irrad = mc.results.total_irrad
    poa_global = total_irrad["poa_global"].to_numpy(dtype=float)
    poa_direct = total_irrad["poa_direct"].to_numpy(dtype=float)
    eff = mc.results.effective_irradiance.to_numpy(dtype=float)

    with np.errstate(divide="ignore", invalid="ignore"):
        retention = np.where(poa_global > 0, (poa_global - np.where(blocked, poa_direct, 0.0)) / poa_global, 0.0)
    retention = np.clip(retention, 0.0, 1.0)
    retention = np.where(sun_up, retention, 0.0)
    shading_factor = pd.Series(retention, index=pv_df.index, name="shading_factor")

    poa_shaded = np.where(sun_up, np.maximum(poa_global - np.where(blocked, poa_direct, 0.0), 0.0), 0.0)
    weather_eff = pv_df[["temp_air", "wind_speed"]].copy()
    weather_eff["effective_irradiance"] = eff * retention
    # Supply shaded POA so the cell-temperature model sees the same irradiance
    # as the DC model. Without it the second pass would heat cells with
    # unshaded POA and could report slightly more AC than the unshaded run.
    weather_eff["poa_global"] = poa_shaded
    mc_shaded = pvlib.modelchain.ModelChain(
        system, location, aoi_model="physical", spectral_model="no_loss", losses_model="pvwatts"
    )
    mc_shaded.run_model_from_effective_irradiance(weather_eff)
    ac_shaded = mc_shaded.results.ac.fillna(0.0).clip(lower=0.0)
    ac_shaded.name = "ac_power_shaded_W"

    # --- Combine and save ---
    out = pd.concat([df, ac_unshaded.round(2), shading_factor.round(4), ac_shaded.round(2)], axis=1)
    out["system_kwp"] = round(kwp, 4)
    out.index.name = "Timestamp"
    out.to_csv(out_csv, float_format="%.4f")

    # Local-time conversion leaves a few hours of the next calendar year at the
    # end (e.g. 2026-01-01 00:00-04:30 IST for a 2016-2025 UTC fetch). Only
    # calendar years with at least ~91% of hourly rows count as full years.
    year_counts = out.index.year.value_counts()
    years_used = sorted(int(y) for y, n in year_counts.items() if n >= 8000)
    if not years_used:
        years_used = sorted(int(y) for y in year_counts.index)
    n_years = max(1, len(years_used))
    annual_shaded_kwh = float(ac_shaded.sum()) / 1000.0 / n_years
    annual_unshaded_kwh = float(ac_unshaded.sum()) / 1000.0 / n_years
    shading_loss_pct = (1.0 - annual_shaded_kwh / annual_unshaded_kwh) * 100.0 if annual_unshaded_kwh > 0 else 0.0
    day_mask = sun_up
    mean_day_shading_factor = float(retention[day_mask].mean()) if day_mask.any() else 0.0

    sim_meta = {
        "city": key,
        "name": site.get("name", key.title()),
        "lat": lat,
        "lon": lon,
        "altitude_m": altitude,
        "tz": tz,
        "tilt_deg": float(tilt),
        "azimuth_deg": azimuth,
        "system": {
            "system_kwp": round(kwp, 4),
            "requested_kwp": None if target_kwp is None else round(float(target_kwp), 4),
            "layout_mode": layout_mode,
            "module": module_name,
            "inverter": inverter_name,
            "inverter_paco_w": inverter_paco,
            "dc_ac_ratio": round(dc_ac_ratio, 3),
            "modules_total": int(n_modules),
            "modules_per_string": modules_per_string,
            "strings_per_inverter": strings,
            "losses_pct": losses_pct,
            "losses_pct_total": round(losses_total_pct, 2),
            "horizon_shading": scfg.get("horizon_shading", {}),
        },
        "weather": {
            "source_file": raw_csv.name,
            "source_sha256": raw_meta["sha256"],
            "weather_source": raw_meta.get("source"),
            "rows": int(len(out)),
            "start": out.index.min().isoformat(),
            "end": out.index.max().isoformat(),
            "n_years": int(n_years),
            "years_used": years_used,
        },
        "results": {
            "annual_kwh_unshaded_mean": round(annual_unshaded_kwh, 1),
            "annual_kwh_shaded_mean": round(annual_shaded_kwh, 1),
            "specific_yield_kwh_per_kwp": round(annual_shaded_kwh / kwp, 1),
            "horizon_shading_loss_pct": round(shading_loss_pct, 2),
            "mean_daytime_shading_factor": round(mean_day_shading_factor, 4),
            "dataset_completeness": raw_meta.get("completeness"),
        },
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    out_meta_path.write_text(json.dumps(sim_meta, indent=2), encoding="utf-8")

    log.info("[%s] Unshaded %.0f kWh/yr | shaded %.0f kWh/yr | specific yield %.0f kWh/kWp/yr | "
             "horizon loss %.2f%% | %d years",
             key, annual_unshaded_kwh, annual_shaded_kwh, annual_shaded_kwh / kwp,
             shading_loss_pct, n_years)
    log.info("[%s] Saved %s rows -> %s", key, f"{len(out):,}", out_csv)
    return out


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Stage 2: pvlib simulation for configured sites")
    parser.add_argument("--city", default=None, help="configured city key or 'all'")
    args = parser.parse_args(argv)

    config = load_config()
    city_arg = args.city or config.get("default_city", "delhi")
    cities = list(config["sites"].keys()) if city_arg == "all" else [city_key(city_arg)]

    failures = []
    for c in cities:
        try:
            out = simulate(c, config)
            meta = json.loads((PROCESSED_DIR / f"{c}_sim_meta.json").read_text(encoding="utf-8"))
            r = meta["results"]
            print(f"  [OK] {c:12s} {r['annual_kwh_shaded_mean']:>8,.0f} kWh/yr  "
                  f"{r['specific_yield_kwh_per_kwp']:>6,.0f} kWh/kWp/yr  "
                  f"shading loss {r['horizon_shading_loss_pct']:.2f}%  "
                  f"({len(out):,} rows)")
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
