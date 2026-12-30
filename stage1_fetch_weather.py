"""Stage 1 — Weather Data Fetcher.

Fetches hourly weather data from NASA POWER (UTC) for a site defined in
``config/config.json`` and writes:

- ``data/raw/<city>_hourly.csv``  (UTC timestamps)
- ``data/raw/<city>_meta.json``   (site coordinates, range, rows, completeness, sha256)

Usage:
    python stage1_fetch_weather.py --city delhi
    python stage1_fetch_weather.py --city all --force
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from solar_common import city_key, get_site, load_config

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
LOG_DIR = BASE_DIR / "logs"
RAW_DIR.mkdir(parents=True, exist_ok=True)
LOG_DIR.mkdir(exist_ok=True)

API_URL = "https://power.larc.nasa.gov/api/temporal/hourly/point"
DEFAULT_PARAMS = ["ALLSKY_SFC_SW_DWN", "ALLSKY_SFC_SW_DNI", "ALLSKY_SFC_SW_DIFF",
                  "T2M", "WS10M", "RH2M"]

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler(LOG_DIR / "stage1_fetch.log", mode="a", encoding="utf-8"),
        logging.StreamHandler(sys.stdout),
    ],
)
log = logging.getLogger("stage1")


def raw_paths(city: str) -> tuple[Path, Path]:
    key = city_key(city)
    return RAW_DIR / f"{key}_hourly.csv", RAW_DIR / f"{key}_meta.json"


def _make_session() -> requests.Session:
    s = requests.Session()
    retry = Retry(total=4, backoff_factor=1, status_forcelist=[429, 500, 502, 503, 504])
    s.mount("https://", HTTPAdapter(max_retries=retry))
    s.mount("http://", HTTPAdapter(max_retries=retry))
    return s


def fetch_one_year(session: requests.Session, lat: float, lon: float, year: int,
                   params_list: list[str]) -> pd.DataFrame:
    """Fetch a single calendar year of hourly UTC data from NASA POWER."""
    params = {
        "parameters": ",".join(params_list),
        "community": "RE",
        "longitude": lon,
        "latitude": lat,
        "start": f"{year}0101",
        "end": f"{year}1231",
        "format": "JSON",
        "time-standard": "UTC",
    }
    log.info("  Fetching %s for (%.4f, %.4f) ...", year, lat, lon)
    r = session.get(API_URL, params=params, timeout=120)
    r.raise_for_status()
    raw = r.json()
    pdata = raw.get("properties", {}).get("parameter", {})
    if not pdata:
        raise RuntimeError(f"NASA POWER returned no parameters for {year}")

    dfs = []
    for p in params_list:
        if p not in pdata:
            raise RuntimeError(f"NASA POWER response missing parameter {p} for {year}")
        vals = {k: (np.nan if v == -999 or v == -999.0 else v) for k, v in pdata[p].items()}
        dfs.append(pd.DataFrame.from_dict(vals, orient="index", columns=[p]))

    df = pd.concat(dfs, axis=1)
    df.index = pd.to_datetime(df.index, format="%Y%m%d%H", utc=True)
    df.index.name = "Timestamp"
    df = df.sort_index()
    df = df[~df.index.duplicated(keep="first")]
    expected = 8784 if (year % 4 == 0 and (year % 100 != 0 or year % 400 == 0)) else 8760
    log.info("  %s: %d rows (expected %d)", year, len(df), expected)
    if len(df) < expected * 0.995:
        raise RuntimeError(f"NASA POWER returned only {len(df)} of {expected} hours for {year}")
    return df


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_existing(city: str, site: dict, start_year: int, end_year: int) -> dict | None:
    csv_path, meta_path = raw_paths(city)
    if not (csv_path.exists() and meta_path.exists()):
        return None
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except Exception:
        return None
    coords_ok = (abs(float(meta.get("lat", 999)) - float(site["lat"])) < 1e-4
                 and abs(float(meta.get("lon", 999)) - float(site["lon"])) < 1e-4)
    range_ok = meta.get("start_year") == start_year and meta.get("end_year") == end_year
    if coords_ok and range_ok and meta.get("sha256") == _sha256(csv_path):
        return meta
    return None


def fetch_weather(city: str, config: dict | None = None,
                  start_year: int | None = None, end_year: int | None = None,
                  force: bool = False) -> dict:
    """Fetch (or reuse) hourly weather for ``city`` and return its metadata."""
    config = config or load_config()
    key = city_key(city)
    site = get_site(key, config)
    wcfg = config["weather"]
    start_year = int(wcfg["start_year"] if start_year is None else start_year)
    end_year = int(wcfg["end_year"] if end_year is None else end_year)
    if start_year > end_year:
        raise ValueError("start_year must be <= end_year")
    params_list = list(wcfg.get("parameters", DEFAULT_PARAMS))
    min_completeness = float(wcfg.get("min_completeness", 0.99))

    csv_path, meta_path = raw_paths(key)
    if not force:
        existing = _load_existing(key, site, start_year, end_year)
        if existing is not None:
            log.info("%s: reusing existing %s (%d rows, %.3f%% complete)",
                     key, csv_path.name, existing["rows"], existing["completeness"] * 100)
            return existing

    session = _make_session()
    frames = [fetch_one_year(session, site["lat"], site["lon"], yr, params_list)
              for yr in range(start_year, end_year + 1)]
    combined = pd.concat(frames).sort_index()
    combined = combined[~combined.index.duplicated(keep="first")]

    # Reindex onto the complete expected hourly range so missing rows are explicit.
    full = pd.date_range(f"{start_year}-01-01 00:00", f"{end_year}-12-31 23:00", freq="h", tz="UTC")
    full.name = "Timestamp"
    combined = combined.reindex(full)
    missing_rows = int(combined.isna().all(axis=1).sum())
    combined = combined.interpolate(method="time", limit=3)
    combined = combined.dropna()
    completeness = len(combined) / len(full)
    if completeness < min_completeness:
        raise RuntimeError(
            f"Weather data for {key} is only {completeness * 100:.2f}% complete "
            f"({len(combined)}/{len(full)} hours); minimum is {min_completeness * 100:.1f}%"
        )

    combined.to_csv(csv_path, float_format="%.4f")
    meta = {
        "city": key,
        "name": site.get("name", key.title()),
        "lat": float(site["lat"]),
        "lon": float(site["lon"]),
        "altitude_m": site.get("altitude_m"),
        "tz": site.get("tz"),
        "start_year": start_year,
        "end_year": end_year,
        "rows": int(len(combined)),
        "expected_rows": int(len(full)),
        "missing_rows_interpolated_or_dropped": missing_rows,
        "completeness": round(float(completeness), 5),
        "index_timezone": "UTC",
        "source": wcfg.get("source", "NASA POWER API hourly (UTC)"),
        "api_url": API_URL,
        "parameters": params_list,
        "fetched_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "sha256": _sha256(csv_path),
        "file": csv_path.name,
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    log.info("%s: saved %d rows (%.3f%% complete) -> %s",
             key, len(combined), completeness * 100, csv_path)
    return meta


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Stage 1: fetch NASA POWER hourly weather (UTC)")
    parser.add_argument("--city", default=None, help="configured city key or 'all'")
    parser.add_argument("--start-year", type=int, default=None)
    parser.add_argument("--end-year", type=int, default=None)
    parser.add_argument("--force", action="store_true", help="refetch even if cached data matches")
    args = parser.parse_args(argv)

    config = load_config()
    city_arg = args.city or config.get("default_city", "delhi")
    cities = list(config["sites"].keys()) if city_arg == "all" else [city_key(city_arg)]

    failures = []
    for c in cities:
        try:
            meta = fetch_weather(c, config, args.start_year, args.end_year, force=args.force)
            print(f"  [OK] {c:12s} {meta['start_year']}-{meta['end_year']}  "
                  f"{meta['rows']:>6,} rows  {meta['completeness'] * 100:.2f}%  "
                  f"({meta['lat']}, {meta['lon']})")
        except Exception as exc:  # keep going in --all mode
            log.error("%s: FAILED: %s", c, exc)
            print(f"  [FAIL] {c:12s} {exc}")
            failures.append(c)
    if failures:
        print(f"\nFailed: {', '.join(failures)}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
