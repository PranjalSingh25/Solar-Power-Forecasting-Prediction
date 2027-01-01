"""Shared pytest fixtures.

Every API / financial-engine test runs against a synthetic per-city profile
generated into a temporary directory (via ``SOLAR_SITES_DIR``), so those tests
never skip and never depend on downloaded weather data.

Tests in ``TestRealArtifacts`` exercise the actual generated files and skip
only when the pipeline has not been run.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from solar_common import load_config  # noqa: E402

# Synthetic monthly kWh/kWp shape (Delhi-like, monsoon dip in Jul-Aug).
_BASE_MONTHLY = np.array([105, 118, 140, 148, 142, 118, 100, 104, 122, 136, 112, 103], dtype=float)


def _hourly_shape_for_month(month: int) -> np.ndarray:
    """Relative solar shape for the 24 hours of a day (zero at night)."""
    hours = np.arange(24, dtype=float)
    x = (hours - 6.0) / 12.0  # sunrise ~06:00, sunset ~18:00
    shape = np.where((x > 0) & (x < 1), np.sin(np.pi * x), 0.0)
    # Slightly longer days in summer, shorter in winter.
    if month in (5, 6, 7):
        shape = np.where((np.arange(24) >= 5) & (np.arange(24) <= 19),
                         np.maximum(shape, np.sin(np.pi * (np.arange(24) - 5.0) / 15.0)), 0.0)
    return shape


def _synthetic_hourly(year: int, monthly_kwh: np.ndarray) -> tuple[pd.DatetimeIndex, np.ndarray]:
    idx = pd.date_range(f"{year}-01-01 00:00:00", f"{year}-12-31 23:00:00", freq="h")
    hourly = np.zeros(len(idx), dtype=float)
    for mo in range(1, 13):
        mask = np.asarray(idx.month == mo)
        day_shape = _hourly_shape_for_month(mo)
        raw = np.tile(day_shape, int(mask.sum() // 24))
        raw = raw[: int(mask.sum())]
        if raw.sum() > 0:
            hourly[mask] = raw / raw.sum() * monthly_kwh[mo - 1]
    assert abs(hourly.sum() - monthly_kwh.sum()) < 1e-6
    return idx, hourly


def _write_synthetic_profile(sites_dir: Path, city: str, site: dict, factor: float) -> None:
    monthly_kwh = _BASE_MONTHLY * factor
    year = 2023
    idx, hourly = _synthetic_hourly(year, monthly_kwh)

    hourly_file = f"{city}_hourly_1kwp.csv.gz"
    pd.DataFrame({
        "timestamp": idx.strftime("%Y-%m-%d %H:%M:%S"),
        "kwh_per_kwp": np.round(hourly, 6),
    }).to_csv(sites_dir / hourly_file, index=False, compression="gzip")

    yearly_frames = []
    for yr, yr_factor in ((2021, 0.94), (2022, 0.97), (2023, 1.0)):
        y_idx, y_hourly = _synthetic_hourly(yr, monthly_kwh * yr_factor)
        yearly_frames.append(pd.DataFrame({
            "timestamp": y_idx.strftime("%Y-%m-%d %H:%M:%S"),
            "kwh_per_kwp": np.round(y_hourly, 6),
        }))
    yearly_file = f"{city}_hourly_1kwp_by_year.csv.gz"
    pd.concat(yearly_frames, ignore_index=True).to_csv(
        sites_dir / yearly_file, index=False, compression="gzip"
    )

    profile = [
        {
            "month": mo,
            "kwh_per_kwp": round(float(monthly_kwh[mo - 1]), 2),
            "p50_kwh_per_kwp": round(float(monthly_kwh[mo - 1] * 0.97), 2),
            "p90_kwh_per_kwp": round(float(monthly_kwh[mo - 1] * 1.06), 2),
            "n_years": 10,
        }
        for mo in range(1, 13)
    ]
    annual = float(monthly_kwh.sum())
    meta = {
        "city": city,
        "name": site.get("name", city.title()),
        "lat": float(site["lat"]),
        "lon": float(site["lon"]),
        "altitude_m": site.get("altitude_m"),
        "tz": site.get("tz"),
        "tilt_deg": site.get("tilt_deg"),
        "azimuth_deg": site.get("azimuth_deg"),
        "discom": site.get("discom"),
        "system_kwp_ref": 6.0,
        "module": "Canadian_Solar_Inc__CS6X_300M",
        "inverter": "SYNTHETIC",
        "dc_ac_ratio": 1.2,
        "losses_pct_total": 10.5,
        "horizon_shading_loss_pct": 0.0,
        "weather_source": "synthetic fixture",
        "data_start": "2016-01-01",
        "data_end": "2025-12-31",
        "n_years": 10,
        "annual_kwh_per_kwp": round(annual, 1),
        "p50_annual_kwh_per_kwp": round(annual * 0.97, 1),
        "p90_annual_kwh_per_kwp": round(annual * 1.06, 1),
        "by_year_kwh_per_kwp": {str(y): round(annual * (0.97 + 0.006 * i), 1) for i, y in enumerate(range(2016, 2026))},
        "monthly_profile": profile,
        "representative_year": year,
        "hourly_profile_file": hourly_file,
        "yearly_hourly_file": yearly_file,
        "degradation_rate_per_year": 0.005,
        "generated_at": "2026-01-01T00:00:00+00:00",
    }
    (sites_dir / f"{city}.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")


@pytest.fixture(scope="session")
def config() -> dict:
    return load_config()


@pytest.fixture(scope="session")
def _synthetic_sites_dir(tmp_path_factory, config):
    """Built once per session: a distinct synthetic profile per configured city."""
    sites_dir = tmp_path_factory.mktemp("synthetic_sites")
    for idx, (city, site) in enumerate(config["sites"].items()):
        _write_synthetic_profile(sites_dir, city, site, factor=1.0 + 0.04 * idx)
    return sites_dir


@pytest.fixture
def synthetic_sites(_synthetic_sites_dir, monkeypatch):
    """Point the application at the synthetic sites directory for this test."""
    monkeypatch.setenv("SOLAR_SITES_DIR", str(_synthetic_sites_dir))
    return _synthetic_sites_dir


@pytest.fixture
def app_module(synthetic_sites):
    import app as module
    module.app.config["TESTING"] = True
    return module


@pytest.fixture
def client(app_module):
    with app_module.app.test_client() as test_client:
        yield test_client


@pytest.fixture
def delhi_profile(synthetic_sites):
    from solar_common import load_site_profile
    return load_site_profile("delhi")


@pytest.fixture
def valid_payload():
    return {
        "system_kwp": 6.0,
        "install_cost_rs": 270_000,
        "monthly_usage_kwh": 450,
        "city": "delhi",
    }
