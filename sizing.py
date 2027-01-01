"""Optional per-system PV re-simulation with inverter auto-sizing.

The default finance path scales the 6 kWp reference hourly profile linearly,
which is fast and works even on a machine that only has generated profiles.
This module adds an opt-in exact path: rebuild the array for the requested
kWp (whole-module rounding), auto-select a CEC inverter for the resulting
DC/AC ratio, re-run the pvlib ModelChain on the cached raw weather, and store
the resulting monthly + hourly per-kWp profile under
``<sites_dir>/_resimulated/<city>_<kwp>kwp/``.

Exact re-simulation requires the cached raw weather from Stage 1. If it is
missing, callers get ``ResimulationUnavailable`` and can fall back to the
default linear-scaling profile (or run Stage 1 first).
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

from solar_common import city_key, load_config, load_site_profile, sites_dir_default


class ResimulationUnavailable(RuntimeError):
    """Raised when exact per-system pvlib re-simulation cannot run locally."""


def resimulated_cache_dir(city: str, system_kwp: float, sites_dir: str | Path | None = None) -> Path:
    root = Path(sites_dir) if sites_dir else sites_dir_default()
    target = round(float(system_kwp), 3)
    return root / "_resimulated" / f"{city_key(city)}_{target:g}kwp"


def _cached_profile(city: str, system_kwp: float, config: dict, cache_dir: Path) -> dict | None:
    meta_path = cache_dir / f"{city_key(city)}.json"
    if not meta_path.exists():
        return None
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    site = config["sites"][city_key(city)]
    if meta.get("generation_basis") != "resimulated":
        return None
    requested = meta.get("requested_kwp")
    if requested is None or abs(float(requested) - float(system_kwp)) > 1e-3:
        return None
    if abs(float(meta.get("lat", 999)) - float(site["lat"])) > 1e-4 or \
            abs(float(meta.get("lon", 999)) - float(site["lon"])) > 1e-4:
        return None
    try:
        return load_site_profile(city_key(city), cache_dir)
    except (OSError, ValueError, KeyError):
        return None


def load_or_resimulate_profile(city: str, system_kwp: float, config: dict | None = None,
                               sites_dir: str | Path | None = None,
                               raw_dir: str | Path | None = None) -> dict:
    """Return an exact per-system profile, re-running pvlib when not cached."""
    config = config or load_config()
    key = city_key(city)
    if key not in config["sites"]:
        raise KeyError(f"Unknown city '{city}'. Supported: {', '.join(sorted(config['sites']))}")
    target = round(float(system_kwp), 3)
    cache_dir = resimulated_cache_dir(key, target, sites_dir)
    cached = _cached_profile(key, target, config, cache_dir)
    if cached is not None:
        return cached

    # Imports are local so the default (linear-scaling) finance path does not
    # pay for importing pvlib unless exact re-simulation is requested.
    import stage2_simulate_pv as stage2
    import stage4_forecast_10yr as stage4

    raw_root = Path(raw_dir) if raw_dir else Path(stage2.RAW_DIR)
    raw_csv = raw_root / f"{key}_hourly.csv"
    raw_meta_path = raw_root / f"{key}_meta.json"
    if not raw_csv.exists() or not raw_meta_path.exists():
        raise ResimulationUnavailable(
            f"Exact re-simulation for {key} needs cached raw weather at {raw_csv}. "
            f"Run `python stage1_fetch_weather.py --city {key}` first, or leave exact_sizing off "
            "to use the site reference profile scaled linearly."
        )

    temp_dir = cache_dir / "_stage2"
    if temp_dir.exists():
        shutil.rmtree(temp_dir, ignore_errors=True)
    temp_dir.mkdir(parents=True, exist_ok=True)
    try:
        stage2.simulate(key, config, target_kwp=target, output_dir=temp_dir, output_stem=key)
        sim_meta = json.loads((temp_dir / f"{key}_sim_meta.json").read_text(encoding="utf-8"))
        stage4.profile_from_processed(
            key, config, temp_dir / f"{key}_hourly.csv", sim_meta,
            sites_dir=cache_dir, write_plot=False,
        )
    except Exception as exc:
        raise ResimulationUnavailable(f"Exact re-simulation failed for {key}: {exc}") from exc
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)

    profile = load_site_profile(key, cache_dir)
    return profile


def raw_weather_available(city: str, raw_dir: str | Path | None = None) -> bool:
    """Whether cached Stage 1 raw weather exists for ``city``."""
    import stage2_simulate_pv as stage2

    key = city_key(city)
    raw_root = Path(raw_dir) if raw_dir else Path(stage2.RAW_DIR)
    return (raw_root / f"{key}_hourly.csv").exists() and (raw_root / f"{key}_meta.json").exists()


def resolve_profile(city: str, system_kwp: float, config: dict | None = None,
                    sites_dir: str | Path | None = None,
                    raw_dir: str | Path | None = None, *,
                    exact_sizing: bool = False,
                    auto_exact_sizing: bool = False) -> tuple[dict, list[dict]]:
    """Load the reference profile or (auto-)resimulate it.

    Returns ``(profile, warnings)``. Explicit ``exact_sizing`` still raises
    ``ResimulationUnavailable`` when raw weather is missing; ``auto_exact_sizing``
    falls back to the reference profile with a visible warning.
    """
    config = config or load_config()
    key = city_key(city)
    if exact_sizing and auto_exact_sizing:
        raise ValueError("exact_sizing and auto_exact_sizing cannot both be true")
    if exact_sizing:
        return load_or_resimulate_profile(key, system_kwp, config, sites_dir, raw_dir), []
    if auto_exact_sizing:
        try:
            return load_or_resimulate_profile(key, system_kwp, config, sites_dir, raw_dir), []
        except ResimulationUnavailable as exc:
            profile = load_site_profile(key, sites_dir)
            warning = {
                "code": "exact_sizing_fallback",
                "message": (
                    f"Auto exact sizing could not run for {key} ({exc}). "
                    "Fell back to the site reference profile scaled linearly."
                ),
            }
            return profile, [warning]
    return load_site_profile(key, sites_dir), []
