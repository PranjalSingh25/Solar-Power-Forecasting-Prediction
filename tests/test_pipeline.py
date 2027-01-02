"""Test suite for the solar ROI pipeline (P0 correctness rewrite).

Unit / API tests run against a synthetic per-city profile fixture (see
``tests/conftest.py``) so they never skip. ``TestRealArtifacts`` checks the
actual generated data and skips only when the pipeline has not been run.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from solar_common import (
    _compute_irr,
    _npv,
    _resolve_tou,
    _tou_weighted_delta,
    blended_tariff,
    city_key,
    energy_charge,
    get_site,
    load_site_profile,
    pm_surya_ghar_subsidy,
    project_system,
    self_consumption_split,
)

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
SITES_DIR = PROCESSED_DIR / "sites"

EXPECTED_CITIES = {
    "delhi", "mumbai", "bangalore", "hyderabad", "chennai", "kolkata", "pune",
    "ahmedabad", "jaipur", "lucknow", "chandigarh", "bhopal",
}


def _run(config, profile, *, city="delhi", kwp=6.0, cost=270_000, usage=450.0, **overrides):
    kwargs = dict(
        config=config,
        city=city,
        system_kwp=kwp,
        install_cost_rs=cost,
        monthly_usage_kwh=usage,
        monthly_profile=profile["monthly"],
        hourly_kwh_per_kwp=profile["hourly"],
        yearly_hourly_profiles=profile.get("yearly_hourly"),
        site_meta=profile["meta"],
        include_historical_distribution=False,
    )
    kwargs.update(overrides)
    return project_system(**kwargs)


# ─────────────────────────────────────────────────────────────────────────────
# Configuration
# ─────────────────────────────────────────────────────────────────────────────

class TestConfig:
    def test_sites_present_without_generic_fallback(self, config):
        # 12 real cities were required; the legacy "generic" tariff must be gone.
        assert EXPECTED_CITIES <= set(config["sites"])
        assert "generic" not in config["sites"]
        assert len(config["sites"]) == 12

    def test_every_site_has_valid_geometry_and_timezone(self, config):
        for key, site in config["sites"].items():
            assert 8.0 <= site["lat"] <= 35.0, key
            assert 68.0 <= site["lon"] <= 90.0, key
            assert isinstance(site.get("altitude_m"), (int, float)), key
            assert site["tz"] == "Asia/Kolkata", key
            assert 0.0 <= site["tilt_deg"] <= 45.0, key
            assert 90.0 <= site["azimuth_deg"] <= 270.0, key
            assert site.get("name") and site.get("discom"), key

    def test_delhi_is_new_delhi_not_45n(self, config):
        delhi = config["sites"]["delhi"]
        assert abs(delhi["lat"] - 28.6139) < 1e-3
        assert abs(delhi["lon"] - 77.2090) < 1e-3

    def test_every_site_has_a_sourced_tariff(self, config):
        for key, site in config["sites"].items():
            tariff = site["tariff"]
            assert tariff.get("source"), key
            assert tariff.get("effective_from"), key
            assert tariff.get("slabs") or tariff.get("usage_tiers"), key
            tables = tariff.get("usage_tiers") or [{"slabs": tariff["slabs"]}]
            for i, table in enumerate(tables):
                slabs = table["slabs"]
                if i == len(tables) - 1:
                    assert slabs[-1]["upto_kwh"] is None, key
                else:
                    assert slabs[-1]["upto_kwh"] is not None, key
                finite = [float(s["upto_kwh"]) for s in slabs if s["upto_kwh"] is not None]
                assert finite == sorted(finite) and len(finite) == len(set(finite)), key
                for slab in slabs:
                    assert float(slab["rate"]) >= 0.0, key

    def test_defaults_and_finance_keys(self, config):
        assert config["default_city"] in config["sites"]
        assert config["default_system_kwp"] > 0
        assert config["forecast"]["years"] == 25
        fin = config["finance"]
        for key in ("horizon_years", "discount_rate", "tariff_escalation",
                    "om_rs_per_kwp_year", "om_escalation", "net_metering_pct",
                    "inverter_replacement_year", "load_shape_hourly",
                    "load_profiles", "default_load_profile"):
            assert key in fin, key
        assert len(fin["load_shape_hourly"]) == 24
        assert fin["default_load_profile"] in fin["load_profiles"]
        for name, shape in fin["load_profiles"].items():
            assert len(shape) == 24, name
            assert sum(shape) == pytest.approx(1.0, abs=1e-4), name
            assert min(shape) >= 0, name

    def test_every_site_has_sourced_export_credit_band(self, config):
        for key, site in config["sites"].items():
            ec = site.get("export_credit")
            assert isinstance(ec, dict), key
            base = ec["rate_rs_per_kwh"]
            low = ec["low_rs_per_kwh"]
            high = ec["high_rs_per_kwh"]
            assert 0.0 <= low <= base <= high <= 10.0, key
            assert ec.get("basis"), key
            # Source and note must make the indicative nature auditable.
            assert ec.get("source"), key
            assert ec.get("note"), key

    def test_every_site_has_state_subsidy_block_defaulting_to_zero(self, config):
        for key, site in config["sites"].items():
            ss = site.get("state_subsidy")
            assert isinstance(ss, dict), key
            assert ss.get("source"), key
            assert ss.get("fixed_rs", 0.0) >= 0, key
            assert ss.get("rs_per_kwp", 0.0) >= 0, key
        assert config["system"]["losses_pct"]["soiling"] > 0
        assert sum(config["system"]["losses_pct"].values()) > 5.0


# ─────────────────────────────────────────────────────────────────────────────
# Subsidy
# ─────────────────────────────────────────────────────────────────────────────

class TestSubsidy:
    @pytest.mark.parametrize("kwp,expected", [
        (0.5, 30_000), (1.0, 30_000),
        (1.01, 60_000), (1.5, 60_000), (2.0, 60_000),
        (2.5, 78_000), (3.0, 78_000),
        (4.0, 87_000), (4.5, 91_500), (6.0, 105_000), (10.0, 141_000),
        (15.0, 141_000), (100.0, 141_000),
    ])
    def test_slabs_and_cap(self, kwp, expected):
        assert pm_surya_ghar_subsidy(kwp) == expected

    @pytest.mark.parametrize("bad", [0, 0.0, -1, -6.0, float("nan"), float("inf"),
                                     "3", None, True, False])
    def test_invalid_sizes_raise(self, bad):
        with pytest.raises(ValueError):
            pm_surya_ghar_subsidy(bad)


# ─────────────────────────────────────────────────────────────────────────────
# IRR
# ─────────────────────────────────────────────────────────────────────────────

class TestIRR:
    def test_matches_polynomial_root(self):
        cfs = [-1000.0, 500.0, 500.0, 500.0]
        irr = _compute_irr(cfs)
        assert irr is not None and math.isfinite(irr)
        # Independent solution: sum(cf_t * x^t) = 0 with x = 1/(1+r).
        roots = np.roots(cfs[::-1])
        real_positive = [x.real for x in roots if abs(x.imag) < 1e-9 and x.real > 0]
        assert real_positive
        expected = 1.0 / max(real_positive) - 1.0
        assert irr == pytest.approx(expected, abs=1e-7)
        assert abs(_npv(irr, cfs)) < 1e-5

    def test_monthly_irr_annualises(self):
        irr_m = _compute_irr([-165_000.0] + [2500.0] * 300)
        assert irr_m is not None
        annual = (1 + irr_m) ** 12 - 1
        assert annual == pytest.approx(0.199, abs=0.005)  # ~2500*12/165000 = 18.2% simple

    def test_no_sign_change_returns_none(self):
        assert _compute_irr([-100.0, -100.0, -100.0]) is None
        assert _compute_irr([100.0, 100.0]) is None
        assert _compute_irr([0.0, 0.0, 0.0]) is None
        assert _compute_irr([]) is None
        assert _compute_irr([-100.0]) is None

    def test_zero_investment_returns_none(self):
        # Used to crash the API with 500 / OverflowError.
        assert _compute_irr([0.0, 100.0, 100.0]) is None
        assert _compute_irr([-0.0, 0.0, 0.0]) is None

    def test_huge_cashflows_do_not_overflow(self):
        # Scale invariance: a billion-times-larger project has the same IRR.
        base = _compute_irr([-1000.0, 500.0, 500.0, 500.0])
        scaled = _compute_irr([-1e12, 5e11, 5e11, 5e11])
        assert scaled == pytest.approx(base, abs=1e-7)
        # Extreme series must not raise OverflowError; None is acceptable.
        try:
            irr = _compute_irr([-1.0, 1e300, 1e300])
        except OverflowError:
            pytest.fail("_compute_irr overflowed on huge cash flows")
        assert irr is None or math.isfinite(irr)

    def test_non_finite_inputs_return_none(self):
        assert _compute_irr([-100.0, float("nan"), 200.0]) is None
        assert _compute_irr([-100.0, float("inf")]) is None


# ─────────────────────────────────────────────────────────────────────────────
# Tariffs
# ─────────────────────────────────────────────────────────────────────────────

class TestTariffs:
    def test_delhi_progressive_slabs(self, config):
        tariff = config["sites"]["delhi"]["tariff"]
        assert energy_charge(0, tariff) == 0.0
        # 100 units: 100 * 3.0, plus 20% surcharge.
        assert energy_charge(100, tariff) == pytest.approx(360.0)
        # 300 units: 200*3.0 + 100*4.5 = 1050, *1.2 = 1260 (NOT 300*4.5*1.2).
        assert energy_charge(300, tariff) == pytest.approx(1260.0)
        # 1000 units: 600+900+2600+1400 = 5500, *1.2 = 6600.
        assert energy_charge(1000, tariff) == pytest.approx(6600.0)
        # 1500 units: 600 + 900 + 2600 + 400*7.0 + 300*8.0 = 9300, *1.2 = 11160.
        assert energy_charge(1500, tariff) == pytest.approx((600 + 900 + 2600 + 400 * 7.0 + 300 * 8.0) * 1.2)

    def test_delhi_blended_rate_is_below_top_slab(self, config):
        tariff = config["sites"]["delhi"]["tariff"]
        blended = blended_tariff(300, tariff)
        assert blended == pytest.approx(1260.0 / 300.0)
        assert blended < 8.0 * 1.2
        # Zero usage falls back to the top-slab marginal rate.
        assert blended_tariff(0, tariff) == pytest.approx(8.0 * 1.2)

    def test_tariff_escalation_multiplies_rates(self, config):
        tariff = config["sites"]["delhi"]["tariff"]
        assert energy_charge(300, tariff, multiplier=1.05) == pytest.approx(1260.0 * 1.05)

    def test_telangana_usage_tiers(self, config):
        tariff = config["sites"]["hyderabad"]["tariff"]
        # <=100 units: 50*1.95 + 30*3.10 + 80*0.06 duty.
        assert energy_charge(80, tariff) == pytest.approx(50 * 1.95 + 30 * 3.10 + 80 * 0.06)
        # 101-200 units: the whole table switches to 3.40 / 4.80.
        assert energy_charge(150, tariff) == pytest.approx(100 * 3.40 + 50 * 4.80 + 150 * 0.06)
        # Above 200: 5.10 / 7.70 ...
        assert energy_charge(250, tariff) == pytest.approx(200 * 5.10 + 50 * 7.70 + 250 * 0.06)
        # Crossing 200 raises the bill on all units, not just the extra unit.
        assert energy_charge(201, tariff) - energy_charge(200, tariff) > 150.0

    def test_tamil_nadu_two_month_tiers_in_monthly_units(self, config):
        tariff = config["sites"]["chennai"]["tariff"]
        # 80 units/month (160 per 2-month bill): first 100/month free.
        assert energy_charge(80, tariff) == 0.0
        # 150 units/month: first 100 free, next 50 at 4.70.
        assert energy_charge(150, tariff) == pytest.approx(50 * 4.70)
        # 300 units/month (600 per bill): tier switches to 8.40 / 9.45 ...
        assert energy_charge(300, tariff) == pytest.approx(150 * 4.70 + 50 * 6.30 + 50 * 8.40)

    def test_unknown_city_raises_instead_of_generic(self, config):
        with pytest.raises(KeyError) as exc:
            get_site("atlantis", config)
        assert "delhi" in str(exc.value)
        assert "generic" not in config["sites"]

    def test_bangalore_flat_rate(self, config):
        tariff = config["sites"]["bangalore"]["tariff"]
        assert energy_charge(250, tariff) == pytest.approx(250 * 5.80)
        assert blended_tariff(250, tariff) == pytest.approx(5.80)


# ─────────────────────────────────────────────────────────────────────────────
# Self-consumption helper
# ─────────────────────────────────────────────────────────────────────────────

class TestSelfConsumption:
    def test_zero_load_exports_everything(self, delhi_profile, config):
        split = self_consumption_split(delhi_profile["hourly"], 6.0, 0.0,
                                       config["finance"]["load_shape_hourly"])
        assert len(split) == 12
        assert (split["self_consumption_kwh"].to_numpy() == 0).all()
        assert split["export_kwh"].sum() == pytest.approx(split["generation_kwh"].sum(), rel=1e-9)
        assert (split["self_consumption_ratio"].to_numpy() == 0).all()

    def test_huge_load_self_consumes_everything(self, delhi_profile, config):
        split = self_consumption_split(delhi_profile["hourly"], 1.0, 100_000.0,
                                       config["finance"]["load_shape_hourly"])
        assert split["export_kwh"].sum() == pytest.approx(0.0, abs=1e-6)
        assert (split["self_consumption_ratio"].to_numpy() > 0.999).all()

    def test_generation_scales_with_system_size(self, delhi_profile, config):
        a = self_consumption_split(delhi_profile["hourly"], 3.0, 450.0, config["finance"]["load_shape_hourly"])
        b = self_consumption_split(delhi_profile["hourly"], 6.0, 450.0, config["finance"]["load_shape_hourly"])
        assert b["generation_kwh"].sum() == pytest.approx(2.0 * a["generation_kwh"].sum())
        # Bigger system exports a larger fraction of its output.
        assert (b["export_kwh"].sum() / b["generation_kwh"].sum()) > (a["export_kwh"].sum() / a["generation_kwh"].sum())

    def test_bad_load_shape_rejected(self, delhi_profile):
        with pytest.raises(ValueError):
            self_consumption_split(delhi_profile["hourly"], 6.0, 450.0, [1, 2, 3])


# ─────────────────────────────────────────────────────────────────────────────
# Financial projection engine
# ─────────────────────────────────────────────────────────────────────────────

class TestProjection:
    def test_contract_keys(self, config, delhi_profile):
        out = _run(config, delhi_profile)
        assert {"input", "subsidy", "result", "monthly_cashflow"} <= set(out)
        assert {"system_kwp", "install_cost_rs", "city", "site", "monthly_usage_kwh",
                "net_metering_pct", "tariff_escalation", "discount_rate", "horizon_years",
                "degradation_rate", "annual_om_rs", "om_escalation",
                "inverter_replacement_year", "inverter_replacement_cost_rs"} <= set(out["input"])
        assert {"payback_month", "payback_years", "payback_readable", "payback_discounted_years",
                "net_profit_horizon_rs", "npv_rs", "irr_annual_pct", "horizon_years",
                "total_kwh", "self_consumed_kwh", "exported_kwh", "co2_saved_tonnes",
                "specific_yield_kwh_per_kwp", "tariff_basis"} <= set(out["result"])
        assert {"pm_surya_ghar_rs", "net_investment_rs"} <= set(out["subsidy"])
        assert {"city", "name", "lat", "lon", "discom"} <= set(out["input"]["site"])
        row = out["monthly_cashflow"][0]
        assert {"month_idx", "year", "month", "kwh_generated", "self_consumed_kwh",
                "exported_kwh", "grid_savings_rs", "export_credit_rs", "om_cost_rs",
                "replacement_cost_rs", "net_monthly_rs", "cumulative_rs"} <= set(row)

    def test_25_year_horizon_is_300_monthly_rows(self, config, delhi_profile):
        out = _run(config, delhi_profile)
        rows = out["monthly_cashflow"]
        assert len(rows) == 25 * 12 == 300
        assert [r["month_idx"] for r in rows] == list(range(1, 301))
        assert [r["year"] for r in rows[::12]] == list(range(1, 26))
        assert [r["month"] for r in rows[:12]] == list(range(1, 13))
        assert out["result"]["horizon_years"] == 25

    def test_subsidy_and_net_investment(self, config, delhi_profile):
        out = _run(config, delhi_profile, kwp=6.0, cost=270_000)
        assert out["subsidy"]["pm_surya_ghar_rs"] == 105_000
        assert out["subsidy"]["net_investment_rs"] == 165_000
        # Subsidy larger than cost must not create a negative investment.
        cheap = _run(config, delhi_profile, kwp=1.0, cost=10_000)
        assert cheap["subsidy"]["net_investment_rs"] == 0.0

    def test_generation_scales_with_system_kwp(self, config, delhi_profile):
        # The core old bug: 3 kWp and 6 kWp returned identical kWh.
        a = _run(config, delhi_profile, kwp=3.0, cost=135_000)
        b = _run(config, delhi_profile, kwp=6.0, cost=270_000)
        assert a["result"]["total_kwh"] > 0
        ratio = a["result"]["total_kwh"] / b["result"]["total_kwh"]
        assert ratio == pytest.approx(0.5, rel=0.005), f"3 kWp / 6 kWp = {ratio}"
        assert b["result"]["total_kwh"] == pytest.approx(2.0 * a["result"]["total_kwh"], rel=0.005)
        assert b["result"]["self_consumed_kwh"] > a["result"]["self_consumed_kwh"]
        assert b["result"]["exported_kwh"] > a["result"]["exported_kwh"]

    def test_city_profile_changes_generation(self, config, synthetic_sites):
        p_delhi = load_site_profile("delhi")
        p_chennai = load_site_profile("chennai")
        a = _run(config, p_delhi, city="delhi")
        b = _run(config, p_chennai, city="chennai")
        assert a["input"]["site"]["name"] == "New Delhi"
        assert b["input"]["site"]["name"] == "Chennai"
        rel = abs(a["result"]["total_kwh"] - b["result"]["total_kwh"]) / a["result"]["total_kwh"]
        assert rel > 0.05, "Changing city must change the generation profile, not just the tariff"
        assert a["result"]["specific_yield_kwh_per_kwp"] != b["result"]["specific_yield_kwh_per_kwp"]

    def test_degradation_reduces_year10_below_year1(self, config, delhi_profile):
        out = _run(config, delhi_profile)
        rows = pd.DataFrame(out["monthly_cashflow"])
        yr1 = rows[rows["year"] == 1]["kwh_generated"].sum()
        yr10 = rows[rows["year"] == 10]["kwh_generated"].sum()
        yr25 = rows[rows["year"] == 25]["kwh_generated"].sum()
        assert yr10 < yr1
        assert yr25 < yr10
        assert yr10 / yr1 == pytest.approx(0.995 ** 9, rel=0.002)
        assert yr25 / yr1 == pytest.approx(0.995 ** 24, rel=0.002)
        assert out["input"]["degradation_rate"] == 0.005

    def test_degradation_rate_is_configurable(self, config, delhi_profile):
        out = _run(config, delhi_profile, degradation_rate=0.02)
        rows = pd.DataFrame(out["monthly_cashflow"])
        yr1 = rows[rows["year"] == 1]["kwh_generated"].sum()
        yr10 = rows[rows["year"] == 10]["kwh_generated"].sum()
        assert yr10 / yr1 == pytest.approx(0.98 ** 9, rel=0.002)

    def test_monthly_energy_balance(self, config, delhi_profile):
        out = _run(config, delhi_profile)
        rows = pd.DataFrame(out["monthly_cashflow"])
        # Every generated kWh is either self-consumed or exported.
        assert np.allclose(rows["kwh_generated"], rows["self_consumed_kwh"] + rows["exported_kwh"], atol=0.05)
        assert (rows["self_consumed_kwh"] >= 0).all()
        assert (rows["exported_kwh"] >= 0).all()
        # Delhi uses annual net metering (March year-end settlement): export
        # credits only land in the settlement month, while surplus banks up.
        settlement = out["result"]["tariff_basis"]["settlement"]
        assert settlement["mode"] == "annual_net_metering"
        assert settlement["settlement_month"] == 3
        credited = rows["export_credit_rs"] > 0
        assert credited.any()
        assert (rows.loc[credited, "month"] == 3).all()
        assert (rows.loc[rows["month"] != 3, "export_credit_rs"] == 0).all()
        for col in ("retail_offset_kwh", "credited_export_kwh", "lapsed_kwh", "bank_close_kwh"):
            assert col in rows.columns
        assert (rows["credited_export_kwh"] >= 0).all()
        assert (rows["retail_offset_kwh"] >= 0).all()
        # Monthly net = savings + export - O&M - replacement.
        recomputed = (rows["grid_savings_rs"] + rows["export_credit_rs"]
                      - rows["om_cost_rs"] - rows["replacement_cost_rs"])
        assert np.allclose(rows["net_monthly_rs"], recomputed, atol=0.05)
        assert np.allclose(rows["cumulative_rs"], rows["net_monthly_rs"].cumsum(), atol=0.1)

    def test_grid_savings_never_exceed_original_bill(self, config, delhi_profile):
        out = _run(config, delhi_profile, usage=100.0, kwp=10.0)
        tariff = config["sites"]["delhi"]["tariff"]
        rows = pd.DataFrame(out["monthly_cashflow"])
        # Bill grows with tariff escalation, so compare each month to that year's bill.
        for row in rows.itertuples():
            bill = energy_charge(100.0, tariff, multiplier=row.tariff_multiplier)
            assert 0.0 <= row.grid_savings_rs <= bill + 0.05
        # Year-1 savings cannot exceed the year-1 bill, and with 10 kWp against
        # a 100 kWh/month load they should be substantial.
        year1_bill = energy_charge(100.0, tariff)
        year1_savings = rows[rows["year"] == 1]["grid_savings_rs"].sum()
        assert 0 < year1_savings <= 12 * year1_bill + 0.1
        assert year1_savings > 0.4 * 12 * year1_bill

    def test_om_and_inverter_replacement(self, config, delhi_profile):
        out = _run(config, delhi_profile, kwp=6.0)
        rows = pd.DataFrame(out["monthly_cashflow"])
        # Year-1 O&M: 750 Rs/kWp/yr * 6 kWp / 12 = 375 Rs/month.
        assert rows.loc[0, "om_cost_rs"] == pytest.approx(375.0)
        # O&M escalates at 5%/yr.
        assert rows.loc[12, "om_cost_rs"] == pytest.approx(375.0 * 1.05, abs=0.01)
        # Inverter replacement is a single one-off charge in year 12, month 1.
        repl = rows[rows["replacement_cost_rs"] > 0]
        assert len(repl) == 1
        assert int(repl.iloc[0]["year"]) == 12 and int(repl.iloc[0]["month"]) == 1
        assert repl.iloc[0]["replacement_cost_rs"] == pytest.approx(8000.0 * 6.0)
        # The replacement makes that month's net cash flow negative and dips the cumulative curve.
        assert repl.iloc[0]["net_monthly_rs"] < 0
        cum = rows["cumulative_rs"].to_numpy()
        assert (np.diff(cum) < 0).any(), "Cumulative cash flow must dip when the inverter is replaced"

    def test_inverter_replacement_can_be_disabled(self, config, delhi_profile):
        out = _run(config, delhi_profile, inverter_replacement_year=None)
        rows = pd.DataFrame(out["monthly_cashflow"])
        assert (rows["replacement_cost_rs"] == 0).all()
        assert out["input"]["inverter_replacement_year"] is None
        assert out["input"]["inverter_replacement_cost_rs"] == 0.0

    def test_payback_is_first_month_cumulative_covers_net_cost(self, config, delhi_profile):
        out = _run(config, delhi_profile)
        rows = pd.DataFrame(out["monthly_cashflow"])
        net_cost = out["subsidy"]["net_investment_rs"]
        payback = out["result"]["payback_month"]
        assert payback is not None and 1 <= payback <= 300
        assert rows.loc[payback - 1, "cumulative_rs"] >= net_cost
        if payback > 1:
            assert rows.loc[payback - 2, "cumulative_rs"] < net_cost
        assert out["result"]["payback_years"] == round(payback / 12.0, 2)
        assert "year" in out["result"]["payback_readable"]

    def test_npv_matches_discounted_cashflows(self, config, delhi_profile):
        out = _run(config, delhi_profile, discount_rate=0.08)
        rows = pd.DataFrame(out["monthly_cashflow"])
        r_m = (1.08) ** (1 / 12) - 1
        cfs = [-out["subsidy"]["net_investment_rs"]] + rows["net_monthly_rs"].tolist()
        expected = sum(cf / (1 + r_m) ** t for t, cf in enumerate(cfs))
        assert out["result"]["npv_rs"] == pytest.approx(expected, abs=10.0)
        # Zero discount rate => NPV is simply cumulative net cash flow minus net cost.
        flat = _run(config, delhi_profile, discount_rate=0.0)
        assert flat["result"]["npv_rs"] == pytest.approx(flat["result"]["net_profit_horizon_rs"], abs=2.0)

    def test_irr_matches_reported_cashflows(self, config, delhi_profile):
        out = _run(config, delhi_profile)
        rows = out["monthly_cashflow"]
        cfs = [-out["subsidy"]["net_investment_rs"]] + [r["net_monthly_rs"] for r in rows]
        monthly = _compute_irr(cfs)
        assert monthly is not None
        expected = ((1 + monthly) ** 12 - 1) * 100
        assert out["result"]["irr_annual_pct"] == pytest.approx(expected, abs=0.02)
        assert 0 < out["result"]["irr_annual_pct"] < 100

    def test_net_profit_equals_cumulative_minus_investment(self, config, delhi_profile):
        out = _run(config, delhi_profile)
        rows = out["monthly_cashflow"]
        assert out["result"]["net_profit_horizon_rs"] == pytest.approx(
            rows[-1]["cumulative_rs"] - out["subsidy"]["net_investment_rs"], abs=1.0)
        assert out["result"]["total_kwh"] == pytest.approx(
            sum(r["kwh_generated"] for r in rows), abs=1.0)
        assert out["result"]["self_consumed_kwh"] + out["result"]["exported_kwh"] == pytest.approx(
            out["result"]["total_kwh"], abs=0.5)
        assert out["result"]["co2_saved_tonnes"] == pytest.approx(
            out["result"]["total_kwh"] * 0.82 / 1000, abs=0.02)

    def test_zero_usage_is_allowed_and_exports_everything(self, config, delhi_profile):
        out = _run(config, delhi_profile, usage=0.0)
        rows = pd.DataFrame(out["monthly_cashflow"])
        assert out["result"]["self_consumed_kwh"] == 0.0
        assert out["result"]["exported_kwh"] == pytest.approx(out["result"]["total_kwh"], abs=0.5)
        assert (rows["grid_savings_rs"] == 0).all()
        assert rows["export_credit_rs"].sum() > 0
        assert (rows.loc[rows["export_credit_rs"] > 0, "month"] == 3).all()
        assert out["result"]["irr_annual_pct"] is not None

    def test_unrecoverable_project_has_no_irr_or_payback(self, config, delhi_profile):
        out = _run(config, delhi_profile, usage=0.0, net_metering_pct=0.0, cost=10_000_000)
        res = out["result"]
        assert res["payback_month"] is None
        assert res["payback_years"] is None
        assert res["payback_readable"] == "Not recovered within the horizon"
        assert res["payback_discounted_years"] is None
        assert res["irr_annual_pct"] is None
        assert res["npv_rs"] < 0
        assert res["net_profit_horizon_rs"] < 0

    def test_higher_tariff_escalation_improves_returns(self, config, delhi_profile):
        low = _run(config, delhi_profile, tariff_escalation=0.0)
        high = _run(config, delhi_profile, tariff_escalation=0.06)
        assert high["result"]["npv_rs"] > low["result"]["npv_rs"]
        assert high["result"]["payback_month"] <= low["result"]["payback_month"]

    def test_more_net_metering_improves_exports(self, config, delhi_profile):
        none = _run(config, delhi_profile, net_metering_pct=0.0)
        full = _run(config, delhi_profile, net_metering_pct=1.0)
        assert none["result"]["total_kwh"] == full["result"]["total_kwh"]
        assert full["result"]["npv_rs"] > none["result"]["npv_rs"]

    def test_export_credit_uses_site_rate_not_blended_tariff(self, config, delhi_profile):
        out = _run(config, delhi_profile)
        export_info = out["result"]["tariff_basis"]["export_credit"]
        site_rate = config["sites"]["delhi"]["export_credit"]["rate_rs_per_kwh"]
        assert out["input"]["export_rate_rs_per_kwh"] == pytest.approx(site_rate)
        assert export_info["rate_rs_per_kwh"] == pytest.approx(site_rate)
        assert export_info["overridden"] is False
        assert export_info["basis"]
        assert export_info["source"]
        assert export_info["low_rs_per_kwh"] <= export_info["rate_rs_per_kwh"] <= export_info["high_rs_per_kwh"]
        # Export credit uses the site rate (not the retail tariff), applied to
        # the credits actually settled in the configured settlement month.
        row = next(r for r in out["monthly_cashflow"] if r["credited_export_kwh"] > 0)
        assert row["export_rate_rs_per_kwh"] == pytest.approx(
            site_rate * row["tariff_multiplier"], abs=1e-3)
        assert row["export_credit_rs"] == pytest.approx(
            row["credited_export_kwh"] * row["export_rate_rs_per_kwh"], abs=2.0)
        # Different cities carry different configured rates.
        mumbai_rate = config["sites"]["mumbai"]["export_credit"]["rate_rs_per_kwh"]
        bangalore_rate = config["sites"]["bangalore"]["export_credit"]["rate_rs_per_kwh"]
        assert len({site_rate, mumbai_rate, bangalore_rate}) >= 2

    def test_export_rate_override_and_zero_eligibility(self, config, delhi_profile):
        base = _run(config, delhi_profile)
        low = _run(config, delhi_profile, export_rate_rs_per_kwh=2.0)
        assert low["input"]["export_rate_rs_per_kwh"] == pytest.approx(2.0)
        low_ec = low["result"]["tariff_basis"]["export_credit"]
        assert low_ec["overridden"] is True
        assert low_ec["confidence"] == "override"
        assert low_ec["source"] == "Request override (export_rate_rs_per_kwh)"
        assert low_ec["source_url"] is None and low_ec["verified_on"] is None
        assert low["result"]["npv_rs"] < base["result"]["npv_rs"]
        none = _run(config, delhi_profile, net_metering_pct=0.0)
        assert none["input"]["export_rate_rs_per_kwh"] == 0.0
        assert sum(r["export_credit_rs"] for r in none["monthly_cashflow"]) == 0
        high = _run(config, delhi_profile, export_rate_rs_per_kwh=7.0)
        assert high["result"]["npv_rs"] > base["result"]["npv_rs"]
        with pytest.raises(ValueError):
            _run(config, delhi_profile, export_rate_rs_per_kwh=-1)

    def test_export_sensitivity_and_tornado_contract(self, config, delhi_profile):
        out = _run(config, delhi_profile)
        sens = out["sensitivity"]
        assert sens["base_npv_rs"] == out["result"]["npv_rs"]
        scenarios = sens["export_compensation"]["scenarios"]
        assert [s["case"] for s in scenarios] == ["low", "base", "high"]
        rates = [s["export_rate_rs_per_kwh"] for s in scenarios]
        npvs = [s["npv_rs"] for s in scenarios]
        assert rates == sorted(rates)
        assert npvs[0] <= npvs[1] <= npvs[2]
        assert scenarios[1]["npv_rs"] == out["result"]["npv_rs"]
        assert scenarios[1]["payback_month"] == out["result"]["payback_month"]
        tornado = sens["tornado"]
        assert len(tornado) >= 6
        swings = [r["npv_swing_rs"] for r in tornado]
        assert swings == sorted(swings, reverse=True)
        drivers = {r["driver"] for r in tornado}
        assert {"export_rate", "tariff_escalation", "discount_rate", "install_cost_rs",
                "generation", "monthly_usage_kwh"} <= drivers
        for row in tornado:
            assert row["npv_swing_rs"] == pytest.approx(abs(row["npv_high_rs"] - row["npv_low_rs"]))
            assert row["low_label"] and row["high_label"]
        # Recursive variant calls must not attach sensitivity blocks.
        no_sens = _run(config, delhi_profile, include_sensitivity=False)
        assert "sensitivity" not in no_sens

    def test_monthly_usage_profile_changes_usage_and_self_consumption(self, config, delhi_profile):
        profile = [600, 550, 500, 450, 400, 350, 350, 350, 400, 450, 500, 600]
        out = _run(config, delhi_profile, monthly_usage_profile_kwh=profile)
        assert out["input"]["monthly_usage_profile_kwh"] == profile
        assert out["input"]["annual_usage_kwh"] == pytest.approx(sum(profile))
        assert out["result"]["self_consumed_kwh"] > out["result"]["self_consumed_kwh"] * 0.0
        base = _run(config, delhi_profile)
        assert out["result"]["self_consumed_kwh"] != pytest.approx(base["result"]["self_consumed_kwh"])
        with pytest.raises(ValueError):
            _run(config, delhi_profile, monthly_usage_profile_kwh=[450] * 11)

    def test_load_profile_and_custom_load_shape_change_self_consumption(self, config, delhi_profile):
        daytime = _run(config, delhi_profile, load_profile="daytime_heavy")
        evening = _run(config, delhi_profile, load_profile="evening_heavy")
        assert daytime["input"]["load_profile"] == "daytime_heavy"
        assert evening["input"]["load_profile"] == "evening_heavy"
        # Solar generates during the day, so a daytime-heavy load shape self-consumes more.
        assert daytime["result"]["self_consumed_kwh"] > evening["result"]["self_consumed_kwh"]
        shape = [1.0] * 24
        flat = _run(config, delhi_profile, load_shape_hourly=shape)
        assert flat["input"]["load_profile"] == "custom"
        assert flat["input"]["load_shape_hourly"] == pytest.approx([1 / 24] * 24, abs=1e-5)
        with pytest.raises(ValueError):
            _run(config, delhi_profile, load_profile="does_not_exist")
        with pytest.raises(ValueError):
            _run(config, delhi_profile, load_shape_hourly=[1.0] * 23)

    def test_state_subsidy_reduces_net_investment(self, config, delhi_profile):
        base = _run(config, delhi_profile)
        assert base["subsidy"]["state_subsidy_rs"] == 0.0
        assert base["subsidy"]["total_subsidy_rs"] == base["subsidy"]["pm_surya_ghar_rs"]
        with_state = _run(config, delhi_profile, state_subsidy_rs=25_000)
        assert with_state["subsidy"]["state_subsidy_rs"] == 25_000
        assert with_state["subsidy"]["total_subsidy_rs"] == base["subsidy"]["pm_surya_ghar_rs"] + 25_000
        assert with_state["subsidy"]["net_investment_rs"] == base["subsidy"]["net_investment_rs"] - 25_000
        assert with_state["result"]["npv_rs"] > base["result"]["npv_rs"]
        with pytest.raises(ValueError):
            _run(config, delhi_profile, state_subsidy_rs=-100)

    def test_horizon_respected(self, config, delhi_profile):
        out = _run(config, delhi_profile, horizon_years=10)
        assert len(out["monthly_cashflow"]) == 120
        assert out["result"]["horizon_years"] == 10
        # No inverter replacement inside a 10-year horizon.
        assert sum(r["replacement_cost_rs"] for r in out["monthly_cashflow"]) == 0

    def test_profile_without_hourly_uses_energy_balance_fallback(self, config, delhi_profile):
        kwargs = dict(
            config=config, city="delhi", system_kwp=6.0, install_cost_rs=270_000,
            monthly_usage_kwh=450.0, monthly_profile=delhi_profile["monthly"],
            hourly_kwh_per_kwp=None,
        )
        out = project_system(**kwargs)
        rows = pd.DataFrame(out["monthly_cashflow"])
        assert len(rows) == 300
        assert np.allclose(rows["kwh_generated"], rows["self_consumed_kwh"] + rows["exported_kwh"], atol=0.05)

    @pytest.mark.parametrize("field,value", [
        ("system_kwp", 0), ("system_kwp", -6), ("system_kwp", "6"), ("system_kwp", None),
        ("system_kwp", True), ("system_kwp", 101), ("system_kwp", float("nan")),
        ("system_kwp", float("inf")),
        ("install_cost_rs", 0), ("install_cost_rs", -1), ("install_cost_rs", "270000"),
        ("install_cost_rs", float("nan")),
        ("monthly_usage_kwh", -1), ("monthly_usage_kwh", "450"), ("monthly_usage_kwh", float("inf")),
        ("tariff_escalation", 2.0), ("tariff_escalation", 0.3), ("tariff_escalation", -0.01),
        ("discount_rate", 0.5), ("discount_rate", -0.01),
        ("net_metering_pct", 1.5), ("net_metering_pct", -0.1),
        ("degradation_rate", 0.1), ("degradation_rate", -0.01),
        ("om_escalation", 0.5), ("annual_om_rs", -1),
        ("horizon_years", 0), ("horizon_years", 31), ("horizon_years", 12.5),
        ("horizon_years", "25"), ("horizon_years", True),
        ("inverter_replacement_year", 0), ("inverter_replacement_year", 31),
        ("inverter_replacement_year", 12.5),
        ("inverter_replacement_cost_rs", -1), ("inverter_replacement_cost_rs", "8000"),
    ])
    def test_invalid_inputs_raise_value_error(self, config, delhi_profile, field, value):
        with pytest.raises(ValueError):
            _run(config, delhi_profile, **{field: value})

    def test_missing_or_bad_profile_raises(self, config, delhi_profile):
        with pytest.raises(KeyError):
            _run(config, delhi_profile, city="atlantis")
        with pytest.raises(ValueError):
            _run(config, delhi_profile, monthly_profile=[{"month": 1, "kwh_per_kwp": 10.0}])


# ─────────────────────────────────────────────────────────────────────────────
# Phase 1/2: settlement, tariff components, ToU, provenance & distribution
# ─────────────────────────────────────────────────────────────────────────────

class TestSettlementAndProvenance:
    def test_every_site_has_dated_provenance_and_valid_settlement(self, config):
        from solar_common import SETTLEMENT_MODES, SETTLEMENT_TREATMENTS

        for key, site in config["sites"].items():
            tariff = site["tariff"]
            for block_name, block in (("tariff", tariff),
                                      ("export_credit", site["export_credit"]),
                                      ("state_subsidy", site["state_subsidy"])):
                assert block.get("source"), (key, block_name)
                assert block.get("source_url"), (key, block_name)
                assert block.get("verified_on"), (key, block_name)
                assert block.get("confidence") in {"low", "medium", "high"}, (key, block_name)
            for field in ("fac_rs_per_kwh", "duty_pct", "free_units_kwh"):
                assert field in tariff, (key, field)
            assert tariff["fac_rs_per_kwh"] >= 0 and tariff["duty_pct"] >= 0
            settlement = site["settlement"]
            assert settlement["mode"] in SETTLEMENT_MODES, key
            assert settlement["surplus_treatment"] in SETTLEMENT_TREATMENTS, key
            assert settlement.get("source") and settlement.get("source_url")
            assert settlement.get("verified_on")
            assert settlement.get("confidence") in {"low", "medium", "high"}
            tou = tariff.get("tou")
            if tou:
                assert tou.get("enabled") is True
                assert tou.get("source") and tou.get("source_url") and tou.get("verified_on")
                assert tou["slots"]

    def test_export_and_state_subsidy_provenance_surface_in_projection(self, config, delhi_profile):
        from solar_common import comparison_row

        out = _run(config, delhi_profile)
        ec_cfg = config["sites"]["delhi"]["export_credit"]
        ec = out["result"]["tariff_basis"]["export_credit"]
        assert ec["source_url"] == ec_cfg["source_url"]
        assert ec["verified_on"] == ec_cfg["verified_on"]
        assert ec["confidence"] == ec_cfg["confidence"]
        ss = out["subsidy"]["state_subsidy_basis"]
        ss_cfg = config["sites"]["delhi"]["state_subsidy"]
        assert ss["source_url"] == ss_cfg["source_url"]
        assert ss["verified_on"] == ss_cfg["verified_on"]
        assert ss["confidence"] == ss_cfg["confidence"]
        assert ss["overridden"] is False

        override = _run(config, delhi_profile, state_subsidy_rs=5000.0)
        assert override["subsidy"]["state_subsidy_rs"] == 5000.0
        assert override["subsidy"]["state_subsidy_basis"]["overridden"] is True
        assert override["subsidy"]["state_subsidy_basis"]["confidence"] == "override"

        row = comparison_row(out)
        assert row["settlement_surplus_treatment"] == "export_rate"
        assert row["lapsed_kwh"] == out["result"]["lapsed_kwh"]

    def test_xlsx_includes_yield_percentiles_sheet_without_distribution(self, config, delhi_profile):
        import io

        from openpyxl import load_workbook

        from reporting import projection_xlsx

        out = _run(config, delhi_profile, include_sensitivity=False,
                   include_historical_distribution=False)
        assert "yield_distribution" not in out
        wb = load_workbook(io.BytesIO(projection_xlsx(out)), read_only=True)
        assert {"Yield distribution", "Yield percentiles"} <= set(wb.sheetnames)
        assert wb["Yield percentiles"].max_row >= 2
        wb.close()

    def test_resolve_profile_rejects_combining_exact_and_auto(self, config):
        from sizing import resolve_profile

        with pytest.raises(ValueError, match="cannot both be true"):
            resolve_profile("delhi", 6.0, config, exact_sizing=True, auto_exact_sizing=True)

    def test_tou_is_only_enabled_where_sourced(self, config):
        enabled = [k for k, s in config["sites"].items()
                   if (s["tariff"].get("tou") or {}).get("enabled")]
        assert enabled == ["pune"]
        pune_tariff = config["sites"]["pune"]["tariff"]
        without = energy_charge(300.0, pune_tariff)
        with_tou = energy_charge(300.0, pune_tariff,
                                 load_shape=config["finance"]["load_profiles"]["daytime_heavy"])
        assert with_tou < without  # 9am-5pm rebate reduces a daytime-heavy bill
        for key, site in config["sites"].items():
            if key == "pune":
                continue
            tariff_without_tou = dict(site["tariff"])
            tariff_without_tou.pop("tou", None)
            assert energy_charge(300.0, site["tariff"]) == pytest.approx(
                energy_charge(300.0, tariff_without_tou))

    def test_tariff_components_fac_duty_and_free_units(self):
        tariff = {
            "slabs": [{"upto_kwh": 100, "rate": 4.0}, {"upto_kwh": None, "rate": 6.0}],
            "per_unit_addon": 1.0,
            "surcharge_pct": 0.10,
            "duty_pct": 0.05,
            "fac_rs_per_kwh": 0.50,
            "free_units_kwh": 50.0,
        }
        # Slabs+addon: 100*(4+1) + 50*(6+1) = 850; 50 free units waive 50*(4+1) = 250;
        # FAC 150*0.5 = 75; then 10% surcharge and 5% duty apply to the total.
        expected = (850.0 - 250.0 + 75.0) * 1.10 * 1.05
        assert energy_charge(150.0, tariff) == pytest.approx(expected)
        assert blended_tariff(150.0, tariff) == pytest.approx(expected / 150.0)
        # Escalation scales slab rates, add-on and FAC (not duty/surcharge rates).
        assert energy_charge(150.0, tariff, multiplier=1.10) == pytest.approx(
            (850.0 - 250.0 + 75.0) * 1.10 * 1.10 * 1.05
        )

    def test_invalid_settlement_mode_is_rejected(self, config, delhi_profile):
        import copy
        bad = copy.deepcopy(config)
        bad["sites"]["delhi"]["settlement"]["mode"] = "magic_metering"
        with pytest.raises(ValueError):
            _run(bad, delhi_profile)
        bad2 = copy.deepcopy(config)
        bad2["sites"]["delhi"]["settlement"]["surplus_treatment"] = "wishful"
        with pytest.raises(ValueError):
            _run(bad2, delhi_profile)
        bad3 = copy.deepcopy(config)
        bad3["sites"]["delhi"]["settlement"].update({
            "mode": "monthly_net_metering", "settlement_month": None,
            "surplus_treatment": "lapse",
        })
        with pytest.raises(ValueError, match="only supported for annual_net_metering"):
            _run(bad3, delhi_profile)
        bad4 = copy.deepcopy(config)
        bad4["sites"]["delhi"]["settlement"].update({
            "mode": "monthly_net_metering", "settlement_month": 3,
            "surplus_treatment": "export_rate",
        })
        with pytest.raises(ValueError, match="settlement_month is only supported"):
            _run(bad4, delhi_profile)

    @pytest.mark.parametrize("mode", [
        "hourly_net_metering", "monthly_net_metering", "annual_net_metering", "monthly_net_billing",
    ])
    def test_settlement_modes_preserve_money_and_energy_identities(self, config, delhi_profile, mode):
        import copy
        cfg = copy.deepcopy(config)
        cfg["sites"]["delhi"]["settlement"].update({
            "mode": mode,
            "settlement_month": 3 if mode == "annual_net_metering" else None,
            "surplus_treatment": "export_rate",
        })
        out = _run(cfg, delhi_profile)
        rows = pd.DataFrame(out["monthly_cashflow"])
        rate = cfg["sites"]["delhi"]["export_credit"]["rate_rs_per_kwh"]
        assert out["input"]["settlement_mode"] == mode
        assert np.allclose(rows["kwh_generated"], rows["self_consumed_kwh"] + rows["exported_kwh"], atol=0.05)
        if mode != "annual_net_metering":
            assert np.allclose(
                rows["exported_kwh"],
                rows["retail_offset_kwh"] + rows["credited_export_kwh"],
                atol=0.06,
            )
        if mode == "hourly_net_metering":
            assert (rows["retail_offset_kwh"] == 0).all()
            assert np.allclose(rows["credited_export_kwh"], rows["exported_kwh"], atol=0.01)
        elif mode == "monthly_net_metering":
            assert (rows["retail_offset_kwh"] > 0).any()
            assert (rows["credited_export_kwh"] >= 0).all()
        elif mode == "monthly_net_billing":
            assert (rows["self_consumed_kwh"] == 0).all()
            assert (rows["grid_savings_rs"] == 0).all()
            assert np.allclose(rows["exported_kwh"], rows["kwh_generated"], atol=0.05)
        else:
            assert (rows["export_credit_rs"] > 0).any()
            assert (rows.loc[rows["export_credit_rs"] > 0, "month"] == 3).all()
            assert (rows["retail_offset_kwh"] >= 0).all()
        recomputed = rows["grid_savings_rs"] + rows["export_credit_rs"] - rows["om_cost_rs"] - rows["replacement_cost_rs"]
        assert np.allclose(rows["net_monthly_rs"], recomputed, atol=0.05)
        for row in out["monthly_cashflow"]:
            if row["credited_export_kwh"] > 0:
                assert row["export_credit_rs"] == pytest.approx(
                    row["credited_export_kwh"] * rate * row["tariff_multiplier"], abs=2.0)

    def test_lapse_and_carry_forward_treatments(self, config, delhi_profile):
        import copy
        lapse_cfg = copy.deepcopy(config)
        lapse_cfg["sites"]["delhi"]["settlement"].update({
            "mode": "annual_net_metering", "settlement_month": 3, "surplus_treatment": "lapse",
        })
        lapse = _run(lapse_cfg, delhi_profile)
        rows = pd.DataFrame(lapse["monthly_cashflow"])
        assert (rows["export_credit_rs"] == 0).all()
        assert rows["lapsed_kwh"].sum() > 0

        carry_cfg = copy.deepcopy(config)
        carry_cfg["sites"]["delhi"]["settlement"].update({
            "mode": "annual_net_metering", "settlement_month": 9, "surplus_treatment": "carry_forward",
        })
        carry = _run(carry_cfg, delhi_profile)
        crows = pd.DataFrame(carry["monthly_cashflow"])
        assert (crows["export_credit_rs"] == 0).all()
        assert (crows["lapsed_kwh"] == 0).all()
        assert (crows["bank_close_kwh"] >= 0).all()
        assert crows["bank_close_kwh"].iloc[-1] > 0

    def test_historical_year_distribution_p10_p50_p90(self, config, delhi_profile):
        out = _run(config, delhi_profile, include_historical_distribution=True)
        dist = out["yield_distribution"]
        assert dist["method"] == "historical_weather_years"
        assert dist["years"] == [2021, 2022, 2023]
        assert len(dist["outcomes"]) == 3
        pct = dist["percentiles"]
        for metric in ("npv_rs", "payback_month", "irr_annual_pct",
                       "net_profit_horizon_rs", "total_kwh", "specific_yield_kwh_per_kwp"):
            vals = pct[metric]
            assert set(vals) == {"p10", "p50", "p90"}
            if vals["p10"] is not None:
                if metric == "payback_month":
                    # Longer payback is the cautious outcome.
                    assert vals["p10"] <= vals["p50"] <= vals["p90"], metric
                else:
                    # Solar exceedance convention: P90 is cautious/downside.
                    assert vals["p90"] <= vals["p50"] <= vals["p10"], metric
        assert pct["npv_rs"]["p90"] < pct["npv_rs"]["p50"] < pct["npv_rs"]["p10"]
        assert pct["payback_month"]["p10"] <= pct["payback_month"]["p90"]
        assert "P90 is the cautious" in dist["note"]
        assert dist["base_case"]["npv_rs"] == out["result"]["npv_rs"]
        yields = {o["year"]: o["specific_yield_kwh_per_kwp"] for o in dist["outcomes"]}
        assert yields[2021] < yields[2022] < yields[2023]
        no_dist = _run(config, delhi_profile, yearly_hourly_profiles=None,
                       include_historical_distribution=True)
        assert "yield_distribution" not in no_dist


# ─────────────────────────────────────────────────────────────────────────────
# Financing, tax, settlement caps/expiry and ToU framework
# ─────────────────────────────────────────────────────────────────────────────

class TestFinancingTaxAndPolicyFramework:
    def test_financing_disabled_by_default_preserves_unlevered_result(self, config, delhi_profile):
        out = _run(config, delhi_profile)
        fin = out["financing"]
        assert fin["enabled"] is False
        assert fin["loan_principal_rs"] == 0.0
        assert fin["monthly_emi_rs"] == 0.0
        assert fin["total_interest_rs"] == 0.0
        assert fin["upfront_equity_rs"] == out["subsidy"]["net_investment_rs"]
        assert fin["equity_result"]["payback_month"] == out["result"]["payback_month"]
        assert fin["equity_result"]["npv_rs"] == out["result"]["npv_rs"]
        assert fin["equity_result"]["irr_annual_pct"] == out["result"]["irr_annual_pct"]
        rows = pd.DataFrame(out["monthly_cashflow"])
        assert (rows["emi_rs"] == 0).all()
        assert (rows["principal_rs"] == 0).all()
        assert (rows["interest_rs"] == 0).all()
        assert np.allclose(rows["net_monthly_after_financing_rs"], rows["net_monthly_rs"])
        assert np.allclose(rows["equity_cumulative_rs"], rows["cumulative_rs"])

    def test_emi_amortisation_matches_reducing_balance_formula(self, config, delhi_profile):
        base = _run(config, delhi_profile)
        out = _run(config, delhi_profile, loan_fraction=0.8,
                   loan_interest_rate=0.09, loan_tenure_years=5)
        fin = out["financing"]
        net = out["subsidy"]["net_investment_rs"]
        principal = net * 0.8
        r = 0.09 / 12.0
        n = 60
        expected_emi = principal * r * (1 + r) ** n / ((1 + r) ** n - 1)
        assert fin["enabled"] is True
        assert fin["loan_principal_rs"] == pytest.approx(principal, abs=0.02)
        assert fin["monthly_emi_rs"] == pytest.approx(expected_emi, abs=0.02)
        assert fin["upfront_equity_rs"] == pytest.approx(net - principal, abs=0.02)
        assert fin["loan_tenure_months"] == n
        rows = pd.DataFrame(out["monthly_cashflow"])
        assert rows["principal_rs"].sum() == pytest.approx(principal, abs=1.0)
        assert rows["interest_rs"].sum() == pytest.approx(fin["total_interest_rs"], abs=2.0)
        assert rows["emi_rs"].sum() == pytest.approx(fin["total_payment_rs"], abs=2.0)
        assert fin["total_payment_rs"] == pytest.approx(principal + fin["total_interest_rs"], abs=3.0)
        assert fin["loan_outstanding_at_horizon_rs"] == 0.0
        assert (rows.iloc[:60]["emi_rs"] > 0).all()
        assert (rows.iloc[60:]["emi_rs"] == 0).all()
        assert (rows["interest_rs"].iloc[:59] > 0).all()
        # Project-level (unlevered) result is unchanged by financing.
        assert out["result"]["npv_rs"] == base["result"]["npv_rs"]
        assert out["result"]["payback_month"] == base["result"]["payback_month"]
        base_rows = pd.DataFrame(base["monthly_cashflow"])
        assert np.allclose(rows["net_monthly_rs"], base_rows["net_monthly_rs"], atol=0.02)
        assert np.allclose(rows["net_monthly_after_financing_rs"],
                           rows["net_monthly_rs"] - rows["emi_rs"], atol=0.02)
        expected_eq_cum = np.cumsum(rows["net_monthly_after_financing_rs"])
        assert np.allclose(rows["equity_cumulative_rs"], expected_eq_cum, atol=0.5)
        eq = fin["equity_result"]
        assert eq["payback_month"] is not None
        assert eq["npv_rs"] != base["result"]["npv_rs"]
        assert eq["net_profit_horizon_rs"] == pytest.approx(
            expected_eq_cum.iloc[-1] - fin["upfront_equity_rs"], abs=2.0)
        # Loan can outlive a short horizon.
        short = _run(config, delhi_profile, horizon_years=2, loan_fraction=0.5,
                     loan_interest_rate=0.08, loan_tenure_years=5)
        assert short["financing"]["loan_outstanding_at_horizon_rs"] > 0
        assert (pd.DataFrame(short["monthly_cashflow"])["emi_rs"] > 0).all()

    def test_zero_interest_loan_splits_principal_evenly(self, config, delhi_profile):
        out = _run(config, delhi_profile, loan_fraction=0.5, loan_interest_rate=0.0,
                   loan_tenure_years=4)
        fin = out["financing"]
        assert fin["total_interest_rs"] == 0.0
        assert fin["monthly_emi_rs"] == pytest.approx(fin["loan_principal_rs"] / 48.0, abs=0.02)
        rows = pd.DataFrame(out["monthly_cashflow"])
        assert (rows["interest_rs"] == 0).all()
        assert rows["principal_rs"].sum() == pytest.approx(fin["loan_principal_rs"], abs=0.5)

    def test_financing_input_validation(self, config, delhi_profile):
        with pytest.raises(ValueError, match="loan_fraction"):
            _run(config, delhi_profile, loan_fraction=1.5)
        with pytest.raises(ValueError, match="loan_interest_rate"):
            _run(config, delhi_profile, loan_interest_rate=0.5)
        with pytest.raises(ValueError, match="loan_tenure_years must be between"):
            _run(config, delhi_profile, loan_tenure_years=0)
        with pytest.raises(ValueError, match="loan_tenure_years must be an integer"):
            _run(config, delhi_profile, loan_tenure_years=2.5)

    def test_tax_shield_disabled_by_default_and_optional_wdv(self, config, delhi_profile):
        base = _run(config, delhi_profile)
        assert base["tax"]["enabled"] is False
        assert base["tax"]["total_tax_shield_rs"] == 0.0
        assert base["result"]["tax_shield_total_rs"] == 0.0
        rows = pd.DataFrame(base["monthly_cashflow"])
        assert (rows["tax_shield_rs"] == 0).all()

        out = _run(config, delhi_profile, tax_enabled=True, tax_rate=0.30,
                   depreciation_rate=0.40)
        tax = out["tax"]
        net = out["subsidy"]["net_investment_rs"]
        assert tax["enabled"] is True
        assert tax["depreciation_basis"] == "net_investment"
        assert tax["depreciation_basis_rs"] == pytest.approx(net, abs=0.01)
        expected_year1 = net * 0.40 * 0.30
        trows = pd.DataFrame(out["monthly_cashflow"])
        assert trows["tax_shield_rs"].sum() == pytest.approx(
            out["result"]["tax_shield_total_rs"], abs=1.0)
        assert out["result"]["tax_shield_total_rs"] == pytest.approx(
            tax["total_tax_shield_rs"], abs=0.01)
        assert trows.loc[trows["month"] == 12, "tax_shield_rs"].iloc[0] == pytest.approx(
            expected_year1, abs=1.0)
        assert (trows.loc[trows["month"] != 12, "tax_shield_rs"] == 0).all()
        # Year-2 WDV is 60% of the opening basis.
        assert trows.loc[trows["month"] == 12, "tax_shield_rs"].iloc[1] == pytest.approx(
            net * 0.60 * 0.40 * 0.30, abs=1.0)
        recomputed = (trows["grid_savings_rs"] + trows["export_credit_rs"]
                      + trows["tax_shield_rs"] - trows["om_cost_rs"]
                      - trows["replacement_cost_rs"])
        assert np.allclose(trows["net_monthly_rs"], recomputed, atol=0.05)
        assert out["result"]["npv_rs"] > base["result"]["npv_rs"]

        with pytest.raises(ValueError, match="tax_enabled requires"):
            _run(config, delhi_profile, tax_enabled=True, tax_rate=0.0,
                 depreciation_rate=0.40)
        with pytest.raises(ValueError, match="tax_enabled must be true or false"):
            _run(config, delhi_profile, tax_enabled="yes")

    def test_annual_bank_cap_and_credit_cap_lapse_excess(self, config, delhi_profile):
        import copy
        capped = copy.deepcopy(config)
        capped["sites"]["delhi"]["settlement"].update({
            "mode": "annual_net_metering", "settlement_month": 9,
            "surplus_treatment": "carry_forward", "bank_cap_kwh": 50.0,
        })
        out = _run(capped, delhi_profile)
        rows = pd.DataFrame(out["monthly_cashflow"])
        assert (rows["bank_close_kwh"] <= 50.0 + 1e-6).all()
        assert rows["lapsed_kwh"].sum() > 0
        assert out["result"]["tariff_basis"]["settlement"]["bank_cap_kwh"] == 50.0

        credit_capped = copy.deepcopy(config)
        credit_capped["sites"]["delhi"]["settlement"].update({
            "mode": "annual_net_metering", "settlement_month": 3,
            "surplus_treatment": "export_rate", "annual_credited_export_cap_kwh": 100.0,
        })
        out2 = _run(credit_capped, delhi_profile)
        rows2 = pd.DataFrame(out2["monthly_cashflow"])
        per_year = rows2.groupby("year")["credited_export_kwh"].sum()
        assert (per_year <= 100.0 + 1e-6).all()
        assert rows2["credited_export_kwh"].sum() > 0
        assert rows2["lapsed_kwh"].sum() > 0
        assert out2["result"]["tariff_basis"]["settlement"]["annual_credited_export_cap_kwh"] == 100.0

    def test_carry_forward_expiry_lapses_old_lots(self, config, delhi_profile):
        import copy
        cfg = copy.deepcopy(config)
        cfg["sites"]["delhi"]["settlement"].update({
            "mode": "annual_net_metering", "settlement_month": 9,
            "surplus_treatment": "carry_forward", "carry_forward_expiry_months": 12,
        })
        out = _run(cfg, delhi_profile)
        rows = pd.DataFrame(out["monthly_cashflow"])
        assert (rows["export_credit_rs"] == 0).all()
        assert rows["lapsed_kwh"].sum() > 0
        # No lot can expire before 12 months have elapsed.
        assert (rows.loc[rows["month_idx"] <= 12, "lapsed_kwh"] == 0).all()
        assert out["result"]["tariff_basis"]["settlement"]["carry_forward_expiry_months"] == 12

    def test_settlement_caps_rejected_for_non_annual_modes(self, config, delhi_profile):
        import copy
        for key, value in (("bank_cap_kwh", 100.0),
                           ("carry_forward_expiry_months", 12),
                           ("annual_credited_export_cap_kwh", 100.0)):
            cfg = copy.deepcopy(config)
            cfg["sites"]["delhi"]["settlement"].update({
                "mode": "monthly_net_metering", "settlement_month": None,
                "surplus_treatment": "export_rate", key: value,
            })
            with pytest.raises(ValueError, match=f"{key} is only supported for annual_net_metering"):
                _run(cfg, delhi_profile)

    def test_tou_validation_and_seasonal_months(self, config):
        delhi_tariff = config["sites"]["delhi"]["tariff"]
        assert _resolve_tou(delhi_tariff) is None
        enabled = {
            "enabled": True,
            "source": "test",
            "source_url": "https://example.test/tou",
            "verified_on": "2027-01-01",
            "confidence": "low",
            "slots": [
                {"start_hour": 9, "end_hour": 17, "delta_rs_per_kwh": -1.0, "months": [1, 2]},
                {"start_hour": 18, "end_hour": 22, "delta_rs_per_kwh": 0.5, "months": [6, 7]},
            ],
        }
        tariff = {**delhi_tariff, "tou": enabled}
        resolved = _resolve_tou(tariff)
        assert len(resolved["slots"]) == 2
        flat = [1.0 / 24.0] * 24
        assert _tou_weighted_delta(tariff, flat, month=1) == pytest.approx(
            -8.0 / 24.0, abs=1e-9)
        assert _tou_weighted_delta(tariff, flat, month=6) == pytest.approx(
            4.0 * 0.5 / 24.0, abs=1e-9)
        assert _tou_weighted_delta(tariff, flat, month=10) == pytest.approx(0.0, abs=1e-9)
        # Month filtering changes the energy charge only in matching months.
        t = {**tariff, "surcharge_pct": 0.0, "duty_pct": 0.0, "per_unit_addon": 0.0,
             "fac_rs_per_kwh": 0.0}
        plain = {**delhi_tariff, "surcharge_pct": 0.0, "duty_pct": 0.0,
                 "per_unit_addon": 0.0, "fac_rs_per_kwh": 0.0}
        assert energy_charge(300, t, load_shape=flat, month=6) != pytest.approx(
            energy_charge(300, plain, load_shape=flat, month=6))
        assert energy_charge(300, t, load_shape=flat, month=10) == pytest.approx(
            energy_charge(300, plain, load_shape=flat, month=10))

        bad_missing = {**tariff, "tou": {**enabled, "source_url": ""}}
        with pytest.raises(ValueError, match="source_url"):
            _resolve_tou(bad_missing)
        bad_overlap = {**tariff, "tou": {**enabled, "slots": [
            {"start_hour": 9, "end_hour": 17, "delta_rs_per_kwh": -1.0},
            {"start_hour": 16, "end_hour": 20, "delta_rs_per_kwh": 0.2},
        ]}}
        with pytest.raises(ValueError, match="overlap"):
            _resolve_tou(bad_overlap)
        bad_hours = {**tariff, "tou": {**enabled, "slots": [
            {"start_hour": 9, "end_hour": 9, "delta_rs_per_kwh": -1.0},
        ]}}
        with pytest.raises(ValueError, match="must differ"):
            _resolve_tou(bad_hours)
        bad_month = {**tariff, "tou": {**enabled, "slots": [
            {"start_hour": 9, "end_hour": 17, "delta_rs_per_kwh": -1.0, "months": [0, 13]},
        ]}}
        with pytest.raises(ValueError, match="months"):
            _resolve_tou(bad_month)
        # Mid-wrapping slot is supported and overlaps are detected across midnight.
        wrap = {**tariff, "tou": {**enabled, "slots": [
            {"start_hour": 22, "end_hour": 3, "delta_rs_per_kwh": -1.0},
        ]}}
        assert sorted(_resolve_tou(wrap)["slots"][0].keys()) >= [
            "delta_rs_per_kwh", "end_hour", "start_hour"]
        wrap_overlap = {**tariff, "tou": {**enabled, "slots": [
            {"start_hour": 22, "end_hour": 3, "delta_rs_per_kwh": -1.0},
            {"start_hour": 2, "end_hour": 5, "delta_rs_per_kwh": 0.1},
        ]}}
        with pytest.raises(ValueError, match="overlap"):
            _resolve_tou(wrap_overlap)


# ─────────────────────────────────────────────────────────────────────────────
# Stage 2 helpers (inverter sizing, horizon profile)
# ─────────────────────────────────────────────────────────────────────────────

class TestStage2Helpers:
    def test_inverter_auto_selection_sizes_dc_ac_ratio(self):
        import pvlib
        from stage2_simulate_pv import select_inverter
        name = select_inverter(6.0, target_ratio=1.2, vac=240.0)
        db = pvlib.pvsystem.retrieve_sam("CECInverter")
        assert name in db.columns
        ratio = 6.0 * 1000.0 / float(db[name]["Paco"])
        assert 1.0 <= ratio <= 1.35, f"DC/AC ratio {ratio} for {name}"

    def test_horizon_profile_interpolates_by_azimuth(self):
        from stage2_simulate_pv import horizon_elevation
        cfg = {"profile": [(0, 5.0), (180, 10.0), (360, 5.0)]}
        vals = horizon_elevation(np.array([0.0, 90.0, 180.0, 270.0]), cfg)
        assert vals == pytest.approx([5.0, 7.5, 10.0, 7.5], abs=1e-6)
        flat = horizon_elevation(np.array([0.0, 180.0]), {"elevation_deg": 3.0})
        assert flat == pytest.approx([3.0, 3.0])


# ─────────────────────────────────────────────────────────────────────────────
# Stage 4 helpers
# ─────────────────────────────────────────────────────────────────────────────

class TestStage4Helpers:
    def test_profile_p90_is_cautious_lower_exceedance_percentile(self, tmp_path):
        from stage4_forecast_10yr import profile_from_processed

        frames = []
        for year, factor in ((2019, 0.9), (2020, 1.0), (2021, 1.1)):
            idx = pd.date_range(f"{year}-01-01", f"{year}-12-31 23:00", freq="h")
            hours = idx.hour.to_numpy()
            watts = np.where((hours >= 6) & (hours <= 17), 1000.0 * factor, 0.0)
            frames.append(pd.DataFrame({
                "Timestamp": idx.strftime("%Y-%m-%d %H:%M:%S"),
                "ac_power_shaded_W": watts,
            }))
        processed = tmp_path / "delhi_hourly.csv"
        pd.concat(frames, ignore_index=True).to_csv(processed, index=False)
        sim_meta = {
            "lat": 28.6139,
            "lon": 77.2090,
            "tilt_deg": 20.0,
            "azimuth_deg": 180.0,
            "system": {
                "system_kwp": 1.0,
                "module": "SYNTHETIC",
                "inverter": "SYNTHETIC",
                "dc_ac_ratio": 1.2,
                "losses_pct_total": 11.0,
                "layout_mode": "configured",
            },
            "results": {"horizon_shading_loss_pct": 0.0},
            "weather": {
                "weather_source": "synthetic fixture",
                "start": "2019-01-01",
                "end": "2021-12-31",
            },
        }
        config = json.loads((ROOT / "config" / "config.json").read_text(encoding="utf-8"))
        meta = profile_from_processed(
            "delhi", config, processed, sim_meta,
            sites_dir=tmp_path / "sites", write_plot=False,
        )
        prof = pd.DataFrame(meta["monthly_profile"])
        assert (prof["p90_kwh_per_kwp"] <= prof["p50_kwh_per_kwp"]).all()
        assert (prof["p90_kwh_per_kwp"] < prof["p50_kwh_per_kwp"]).any()
        assert meta["p90_annual_kwh_per_kwp"] < meta["p50_annual_kwh_per_kwp"]
        annual = list(meta["by_year_kwh_per_kwp"].values())
        assert meta["p90_annual_kwh_per_kwp"] == pytest.approx(
            float(np.percentile(annual, 10)), abs=0.2
        )


# ─────────────────────────────────────────────────────────────────────────────
# API
# ─────────────────────────────────────────────────────────────────────────────

class TestAPI:
    def test_health_ok_with_default_profile(self, client):
        r = client.get("/api/v1/health")
        assert r.status_code == 200
        data = r.get_json()
        assert data["status"] == "ok"
        assert data["default_city"] == "delhi"
        assert "delhi" in data["profiles_ready"]
        assert data["profiles_missing"] == []
        assert client.get("/health").get_json()["status"] == "ok"

    def test_sites_lists_configured_cities_and_tariff_basis(self, client):
        r = client.get("/api/v1/sites")
        assert r.status_code == 200
        data = r.get_json()
        cities = {s["city"] for s in data["sites"]}
        assert EXPECTED_CITIES <= cities
        assert "generic" not in cities
        assert len(cities) == 12
        for site in data["sites"]:
            assert site["profile_ready"] is True
            assert site["tariff"]["source"]
            assert site["tariff"]["effective_from"]
            assert 8.0 <= site["lat"] <= 35.0 and 68.0 <= site["lon"] <= 90.0
            assert site["export_credit"]["rate_rs_per_kwh"] > 0
            assert site["export_credit"]["source"]
            assert site["export_credit"]["source_url"]
            assert site["export_credit"]["verified_on"]
            assert site["export_credit"]["confidence"] in {"low", "medium", "high"}
            assert site["tariff"]["source_url"] and site["tariff"]["verified_on"]
            assert site["tariff"]["confidence"] in {"low", "medium", "high"}
            assert site["settlement"]["mode"]
            assert site["settlement"]["source_url"]
            assert "fac_rs_per_kwh" in site["tariff"] and "duty_pct" in site["tariff"]
            assert "state_subsidy" in site
        assert "subsidy_slabs" in data
        assert data["defaults"]["horizon_years"] == 25
        assert data["defaults"]["default_load_profile"] in data["defaults"]["load_profiles"]
        # Alias returns the same document.
        assert client.get("/tariffs").get_json()["sites"] == data["sites"]

    def test_root_is_json_for_api_clients(self, client):
        r = client.get("/")
        assert r.status_code == 200
        assert r.mimetype == "application/json"
        data = r.get_json()
        assert "endpoints" in data
        assert "POST /api/v1/roi-report" in data["endpoints"]
        assert data["forecast_ready"] is True
        assert "generic" not in data["sites"]

    def test_root_is_a_real_dashboard_for_browsers(self, client):
        r = client.get("/", headers={"Accept": "text/html,application/xhtml+xml"})
        assert r.status_code == 200
        assert r.mimetype == "text/html"
        html = r.get_data(as_text=True)
        # Old page had no form at all; these must exist.
        assert "<form" in html
        assert "<select" in html and 'id="city"' in html
        assert 'id="system_kwp"' in html and 'id="install_cost_rs"' in html
        assert 'id="monthly_usage_kwh"' in html
        assert 'fetch("/api/v1/roi-report"' in html
        assert "New Delhi" in html and "Chennai" in html
        assert "<script" in html
        # Regression: install cost must allow realistic five/six-figure values.
        assert 'id="install_cost_rs"' in html
        assert 'min="1000"' in html and 'step="1000"' in html
        # Regression: inline SVG favicon avoids a 404 for /favicon.ico.
        assert 'rel="icon"' in html and "data:image/svg+xml" in html
        # P2 surfaces: export, sensitivity, comparison and load-shape controls.
        assert 'id="load_profile"' in html
        assert 'id="download-csv"' in html and 'id="download-xlsx"' in html
        assert 'id="export-chart"' in html and 'id="tornado-chart"' in html
        assert 'fetch("/api/v1/compare"' in html
        assert 'fetch("/api/v1/roi-export?format="' in html
        assert 'id="exact_sizing"' in html
        assert 'id="auto_exact_sizing"' in html
        assert 'id="distribution-chart"' in html and 'id="distribution-table"' in html
        assert 'fetch("/api/v1/compare-export?format="' in html

    def test_valid_request_contract(self, client, valid_payload):
        r = client.post("/api/v1/roi-report", json=valid_payload)
        assert r.status_code == 200, r.get_data(as_text=True)
        data = r.get_json()
        assert {"input", "subsidy", "result", "monthly_cashflow"} <= set(data)
        assert len(data["monthly_cashflow"]) == 25 * 12
        assert data["subsidy"]["pm_surya_ghar_rs"] == 105_000
        assert data["subsidy"]["net_investment_rs"] == 165_000
        assert data["input"]["city"] == "delhi"
        assert data["input"]["site"]["name"] == "New Delhi"
        res = data["result"]
        assert res["horizon_years"] == 25
        assert res["payback_month"] is not None
        assert res["payback_readable"] != "Not recovered within the horizon"
        assert res["net_profit_horizon_rs"] > 0
        assert res["irr_annual_pct"] is not None
        assert res["co2_saved_tonnes"] > 0
        assert res["tariff_basis"]["discom"]
        assert res["tariff_basis"]["export_credit"]["rate_rs_per_kwh"] > 0
        assert res["tariff_basis"]["export_credit"]["source_url"]
        assert res["tariff_basis"]["export_credit"]["confidence"] in {"low", "medium", "high"}
        assert data["subsidy"]["state_subsidy_basis"]["confidence"] in {"low", "medium", "high"}
        assert res["tariff_basis"]["settlement"]["mode"] == "annual_net_metering"
        assert res["tariff_basis"]["confidence"] in {"low", "medium", "high"}
        assert {"export_compensation", "tornado", "base_npv_rs"} <= set(data["sensitivity"])
        assert data["warnings"] == []
        assert data["input"]["settlement_mode"] == "annual_net_metering"
        assert {"mode", "surplus_treatment", "source_url", "verified_on", "confidence"} <= set(
            res["tariff_basis"]["settlement"])
        dist = data["yield_distribution"]
        assert dist["method"] == "historical_weather_years"
        assert set(dist["percentiles"]) >= {"npv_rs", "payback_month", "total_kwh"}
        assert dist["base_case"]["npv_rs"] == res["npv_rs"]
        assert len(dist["outcomes"]) == 3
        for metric, vals in dist["percentiles"].items():
            if metric == "payback_month":
                assert vals["p10"] <= vals["p50"] <= vals["p90"], metric
            else:
                assert vals["p90"] <= vals["p50"] <= vals["p10"], metric
        # Legacy alias accepts the same payload.
        alias = client.post("/roi-report", json=valid_payload)
        assert alias.status_code == 200
        assert alias.get_json()["result"]["total_kwh"] == res["total_kwh"]

    def test_api_generation_scales_with_kwp(self, client, valid_payload):
        small = client.post("/api/v1/roi-report", json={**valid_payload, "system_kwp": 3.0,
                                                         "install_cost_rs": 135_000})
        big = client.post("/api/v1/roi-report", json={**valid_payload, "system_kwp": 6.0})
        assert small.status_code == 200 and big.status_code == 200
        a = small.get_json()["result"]["total_kwh"]
        b = big.get_json()["result"]["total_kwh"]
        assert a > 0 and a / b == pytest.approx(0.5, rel=0.005)
        assert small.get_json()["subsidy"]["pm_surya_ghar_rs"] == 78_000
        assert big.get_json()["subsidy"]["pm_surya_ghar_rs"] == 105_000

    def test_api_city_changes_generation_profile(self, client, valid_payload):
        delhi = client.post("/api/v1/roi-report", json={**valid_payload, "city": "delhi"}).get_json()
        chennai = client.post("/api/v1/roi-report", json={**valid_payload, "city": "Chennai "}).get_json()
        assert chennai["input"]["city"] == "chennai"
        assert chennai["input"]["site"]["name"] == "Chennai"
        rel = abs(delhi["result"]["total_kwh"] - chennai["result"]["total_kwh"]) / delhi["result"]["total_kwh"]
        assert rel > 0.05

    def test_api_matches_engine(self, client, valid_payload, config, delhi_profile):
        api = client.post("/api/v1/roi-report", json=valid_payload).get_json()
        engine = _run(config, delhi_profile)
        for key in ("total_kwh", "net_profit_horizon_rs", "npv_rs", "irr_annual_pct",
                    "payback_month"):
            assert api["result"][key] == engine["result"][key], key

    def test_legacy_415_wrong_content_type(self, client):
        r = client.post("/api/v1/roi-report", data="not json")
        assert r.status_code == 415
        assert "error" in r.get_json()

    def test_malformed_json_returns_400(self, client):
        r = client.post("/api/v1/roi-report", data="{not valid json",
                       content_type="application/json")
        assert r.status_code == 400
        assert "error" in r.get_json()

    @pytest.mark.parametrize("payload_patch,field", [
        ({"system_kwp": None}, "system_kwp"),
        ({"system_kwp": 0}, "system_kwp"),
        ({"system_kwp": -6}, "system_kwp"),
        ({"system_kwp": "6"}, "system_kwp"),
        ({"system_kwp": True}, "system_kwp"),
        ({"system_kwp": 100.1}, "system_kwp"),
        ({"install_cost_rs": 0}, "install_cost_rs"),
        ({"install_cost_rs": -5}, "install_cost_rs"),
        ({"install_cost_rs": "270000"}, "install_cost_rs"),
        ({"install_cost_rs": None}, "install_cost_rs"),
        ({"monthly_usage_kwh": -1}, "monthly_usage_kwh"),
        ({"monthly_usage_kwh": "450"}, "monthly_usage_kwh"),
        ({"monthly_usage_kwh": None}, "monthly_usage_kwh"),
        ({"city": "atlantis"}, "city"),
        ({"city": "generic"}, "city"),
        ({"city": ""}, "city"),
        ({"city": 123}, "city"),
        ({"city": None}, "city"),
        ({"tariff_escalation": 2.0}, "tariff_escalation"),
        ({"tariff_escalation": -0.1}, "tariff_escalation"),
        ({"tariff_escalation": "5%"}, "tariff_escalation"),
        ({"discount_rate": 0.31}, "discount_rate"),
        ({"net_metering_pct": 1.2}, "net_metering_pct"),
        ({"horizon_years": 0}, "horizon_years"),
        ({"horizon_years": 31}, "horizon_years"),
        ({"horizon_years": 12.5}, "horizon_years"),
        ({"horizon_years": "25"}, "horizon_years"),
        ({"degradation_rate": 0.2}, "degradation_rate"),
        ({"annual_om_rs": -1}, "annual_om_rs"),
        ({"om_escalation": 0.9}, "om_escalation"),
        ({"inverter_replacement_year": 0}, "inverter_replacement_year"),
        ({"inverter_replacement_cost_rs": -100}, "inverter_replacement_cost_rs"),
        ({"export_rate_rs_per_kwh": -1}, "export_rate_rs_per_kwh"),
        ({"export_rate_rs_per_kwh": 21}, "export_rate_rs_per_kwh"),
        ({"export_rate_rs_per_kwh": "5"}, "export_rate_rs_per_kwh"),
        ({"state_subsidy_rs": -1}, "state_subsidy_rs"),
        ({"state_subsidy_rs": "1000"}, "state_subsidy_rs"),
        ({"load_profile": "unknown"}, "load_profile"),
        ({"load_profile": 1}, "load_profile"),
        ({"monthly_usage_profile_kwh": [450] * 11}, "monthly_usage_profile_kwh"),
        ({"monthly_usage_profile_kwh": [-1] + [450] * 11}, "monthly_usage_profile_kwh"),
        ({"monthly_usage_profile_kwh": "450"}, "monthly_usage_profile_kwh"),
        ({"load_shape_hourly": [1] * 23}, "load_shape_hourly"),
        ({"load_shape_hourly": [0] * 24}, "load_shape_hourly"),
        ({"load_shape_hourly": [-1] + [1] * 23}, "load_shape_hourly"),
        ({"exact_sizing": "yes"}, "exact_sizing"),
        ({"auto_exact_sizing": "yes"}, "auto_exact_sizing"),
        ({"exact_sizing": True, "auto_exact_sizing": True}, "exact_sizing"),
        ({"unexpected_field": 1}, "unexpected_field"),
    ])
    def test_invalid_payloads_return_422_with_field_errors(self, client, valid_payload, payload_patch, field):
        r = client.post("/api/v1/roi-report", json={**valid_payload, **payload_patch})
        assert r.status_code == 422, f"{payload_patch} -> {r.status_code} {r.get_data(as_text=True)}"
        data = r.get_json()
        assert data["error"] == "Validation failed"
        assert isinstance(data["fields"], list) and data["fields"]
        assert field in {f["field"] for f in data["fields"]}
        assert "monthly_cashflow" not in data

    @pytest.mark.parametrize("missing", ["system_kwp", "install_cost_rs", "monthly_usage_kwh", "city"])
    def test_missing_required_field_returns_422(self, client, valid_payload, missing):
        payload = {k: v for k, v in valid_payload.items() if k != missing}
        r = client.post("/api/v1/roi-report", json=payload)
        assert r.status_code == 422
        data = r.get_json()
        assert missing in {f["field"] for f in data["fields"]}

    def test_non_object_body_returns_422(self, client):
        r = client.post("/api/v1/roi-report", json=[1, 2, 3])
        assert r.status_code == 422
        assert r.get_json()["fields"][0]["field"] == "body"

    def test_multiple_errors_are_all_reported(self, client, valid_payload):
        payload = {**valid_payload, "system_kwp": -1, "city": "atlantis",
                   "tariff_escalation": 5, "monthly_usage_kwh": -10}
        r = client.post("/api/v1/roi-report", json=payload)
        assert r.status_code == 422
        fields = {f["field"] for f in r.get_json()["fields"]}
        assert {"system_kwp", "city", "tariff_escalation", "monthly_usage_kwh"} <= fields

    def test_optional_fields_accepted_and_applied(self, client, valid_payload):
        payload = {**valid_payload, "horizon_years": 10, "discount_rate": 0.09,
                   "tariff_escalation": 0.0, "net_metering_pct": 0.5,
                   "annual_om_rs": 6000, "degradation_rate": 0.01,
                   "om_escalation": 0.03, "inverter_replacement_year": None}
        r = client.post("/api/v1/roi-report", json=payload)
        assert r.status_code == 200, r.get_data(as_text=True)
        data = r.get_json()
        assert len(data["monthly_cashflow"]) == 120
        inp = data["input"]
        assert inp["horizon_years"] == 10
        assert inp["discount_rate"] == 0.09
        assert inp["tariff_escalation"] == 0.0
        assert inp["net_metering_pct"] == 0.5
        assert inp["annual_om_rs"] == 6000
        assert inp["degradation_rate"] == 0.01
        assert inp["om_escalation"] == 0.03
        assert inp["inverter_replacement_year"] is None
        assert sum(r["replacement_cost_rs"] for r in data["monthly_cashflow"]) == 0
        assert all(r["om_cost_rs"] == 500.0 for r in data["monthly_cashflow"][:12])

    def test_load_shape_monthly_profile_export_and_subsidy_fields(self, client, valid_payload):
        profile = [500, 480, 460, 440, 420, 400, 400, 420, 440, 460, 480, 500]
        payload = {
            **valid_payload,
            "load_profile": "daytime_heavy",
            "monthly_usage_profile_kwh": profile,
            "export_rate_rs_per_kwh": 3.25,
            "state_subsidy_rs": 15_000,
        }
        r = client.post("/api/v1/roi-report", json=payload)
        assert r.status_code == 200, r.get_data(as_text=True)
        data = r.get_json()
        inp = data["input"]
        assert inp["load_profile"] == "daytime_heavy"
        assert inp["monthly_usage_profile_kwh"] == profile
        assert inp["annual_usage_kwh"] == pytest.approx(sum(profile), abs=0.2)
        assert inp["export_rate_rs_per_kwh"] == pytest.approx(3.25)
        assert data["result"]["tariff_basis"]["export_credit"]["overridden"] is True
        assert data["subsidy"]["state_subsidy_rs"] == 15_000
        assert data["subsidy"]["state_subsidy_basis"]["overridden"] is True
        assert data["subsidy"]["net_investment_rs"] == 270_000 - 105_000 - 15_000
        # Custom 24-hour shape is normalised and overrides the named preset.
        shape = [0.0] * 24
        shape[10] = 1.0
        r2 = client.post("/api/v1/roi-report", json={**valid_payload, "load_shape_hourly": shape})
        assert r2.status_code == 200
        d2 = r2.get_json()
        assert d2["input"]["load_profile"] == "custom"
        assert d2["input"]["load_shape_hourly"][10] == pytest.approx(1.0)
        assert sum(d2["input"]["load_shape_hourly"]) == pytest.approx(1.0)

    def test_financing_and_tax_fields_accepted_and_reported(self, client, valid_payload):
        payload = {**valid_payload, "loan_fraction": 0.8, "loan_interest_rate": 0.09,
                   "loan_tenure_years": 5, "tax_enabled": True, "tax_rate": 0.30,
                   "depreciation_rate": 0.40}
        r = client.post("/api/v1/roi-report", json=payload)
        assert r.status_code == 200, r.get_data(as_text=True)
        data = r.get_json()
        fin = data["financing"]
        assert fin["enabled"] is True
        assert fin["monthly_emi_rs"] > 0
        assert fin["equity_result"]["npv_rs"] is not None
        assert data["input"]["loan_fraction"] == 0.8
        assert data["input"]["loan_tenure_years"] == 5
        assert data["tax"]["enabled"] is True
        assert data["tax"]["total_tax_shield_rs"] > 0
        assert data["input"]["tax_enabled"] is True
        tax_rows = [row for row in data["monthly_cashflow"] if row["tax_shield_rs"] > 0]
        assert len(tax_rows) == 25
        assert all(row["month"] == 12 for row in tax_rows)
        assert any(row["emi_rs"] > 0 for row in data["monthly_cashflow"])
        assert all(row["net_monthly_after_financing_rs"] <= row["net_monthly_rs"] + 0.01
                   for row in data["monthly_cashflow"])

    def test_financing_and_tax_validation_errors(self, client, valid_payload):
        payload = {**valid_payload, "loan_fraction": 1.5, "loan_interest_rate": 0.5,
                   "loan_tenure_years": 3.5, "tax_enabled": "yes"}
        r = client.post("/api/v1/roi-report", json=payload)
        assert r.status_code == 422
        fields = {f["field"] for f in r.get_json()["fields"]}
        assert {"loan_fraction", "loan_interest_rate", "loan_tenure_years",
                "tax_enabled"} <= fields
        r2 = client.post("/api/v1/roi-report",
                         json={**valid_payload, "tax_enabled": True, "tax_rate": 0.0})
        assert r2.status_code == 422
        assert any(f["field"] == "tax_rate" for f in r2.get_json()["fields"])
        r3 = client.post("/api/v1/roi-report",
                         json={**valid_payload, "tax_enabled": True,
                               "depreciation_rate": 0.0})
        assert r3.status_code == 422
        assert any(f["field"] == "depreciation_rate" for f in r3.get_json()["fields"])

    def test_sites_expose_financing_tax_defaults_and_validated_tou(self, client):
        data = client.get("/api/v1/sites").get_json()
        defaults = data["defaults"]
        assert defaults["loan_fraction"] == 0.0
        assert defaults["loan_tenure_years"] == 5
        assert defaults["tax_enabled"] is False
        assert data["financing"]["loan_fraction"] == 0.0
        assert data["tax"]["enabled"] is False
        pune = next(s for s in data["sites"] if s["city"] == "pune")
        assert pune["tariff"]["tou"]["enabled"] is True
        assert pune["tariff"]["tou"]["source_url"]

    def test_compare_endpoint_ranks_two_to_six_systems(self, client, valid_payload):
        systems = [
            valid_payload,
            {**valid_payload, "city": "mumbai"},
            {**valid_payload, "system_kwp": 8.0, "install_cost_rs": 360_000,
             "monthly_usage_kwh": 600},
        ]
        r = client.post("/api/v1/compare", json={"systems": systems})
        assert r.status_code == 200, r.get_data(as_text=True)
        data = r.get_json()
        assert data["count"] == 3
        rows = data["comparisons"]
        assert [row["city"] for row in rows] == ["delhi", "mumbai", "delhi"]
        assert [row["system_kwp"] for row in rows] == [6.0, 6.0, 8.0]
        assert rows[0]["label"] == "New Delhi 6 kWp"
        assert all(row["npv_rs"] is not None and row["payback_readable"] for row in rows)
        assert set(data["best"]) == {"npv", "irr", "payback", "net_profit"}
        assert data["best"]["npv"]["index"] == max(range(3), key=lambda i: rows[i]["npv_rs"])
        assert data["best"]["payback"]["index"] == min(range(3), key=lambda i: rows[i]["payback_month"])

        one = client.post("/api/v1/compare", json={"systems": systems[:1]})
        assert one.status_code == 422
        assert any(f["field"] == "systems" for f in one.get_json()["fields"])
        too_many = client.post("/api/v1/compare", json={"systems": [valid_payload] * 7})
        assert too_many.status_code == 422
        unknown = client.post("/api/v1/compare", json={"systems": systems, "extra": True})
        assert unknown.status_code == 422
        bad_item = client.post("/api/v1/compare", json={"systems": [valid_payload, {**valid_payload, "city": "atlantis"}]})
        assert bad_item.status_code == 422
        assert any(f["field"] == "systems[1].city" for f in bad_item.get_json()["fields"])
        wrong_type = client.post("/api/v1/compare", data="not json")
        assert wrong_type.status_code == 415

    def test_roi_export_csv_and_xlsx(self, client, valid_payload):
        import csv
        import io
        import zipfile

        from openpyxl import load_workbook

        r = client.post("/api/v1/roi-export?format=csv", json=valid_payload)
        assert r.status_code == 200
        assert r.mimetype == "text/csv"
        assert r.headers["X-Export-Filename"].endswith(".csv")
        rows = list(csv.DictReader(io.StringIO(r.get_data(as_text=True))))
        assert len(rows) == 300
        assert {"month_idx", "kwh_generated", "exported_kwh", "export_credit_rs",
                "net_monthly_rs"} <= set(rows[0])

        r = client.post("/api/v1/roi-export?format=xlsx", json=valid_payload)
        assert r.status_code == 200
        assert "spreadsheetml" in r.mimetype
        assert r.headers["X-Export-Filename"].endswith(".xlsx")
        content = r.get_data()
        assert zipfile.is_zipfile(io.BytesIO(content))
        wb = load_workbook(io.BytesIO(content), read_only=True)
        assert {"Summary", "Annual", "Monthly", "Export scenarios", "Sensitivity tornado",
                "Yield distribution", "Yield percentiles"} <= set(wb.sheetnames)
        assert wb["Monthly"].max_row == 301
        assert wb["Yield distribution"].max_row == 4  # header + 3 synthetic years
        summary = {row[0]: row[1] for row in wb["Summary"].iter_rows(min_row=2, values_only=True)
                   if row and row[0] is not None}
        assert summary["Export credit source URL"].startswith("http")
        assert summary["Export credit verified on"]
        assert summary["Export credit confidence"] in {"low", "medium", "high"}
        assert summary["State subsidy confidence"] == "low"
        assert summary["Settlement source URL"].startswith("http")
        wb.close()

        # "excel" is accepted as an alias for xlsx.
        alias = client.post("/api/v1/roi-export?format=excel", json=valid_payload)
        assert alias.status_code == 200 and "spreadsheetml" in alias.mimetype

        assert client.post("/api/v1/roi-export?format=pdf", json=valid_payload).status_code == 422
        assert client.post("/api/v1/roi-export", data="not json").status_code == 415
        assert client.post("/api/v1/roi-export?format=csv", json={**valid_payload, "city": "atlantis"}).status_code == 422

    def test_exact_sizing_unavailable_returns_503_without_raw_weather(
        self, client, valid_payload, tmp_path, monkeypatch,
    ):
        import stage2_simulate_pv as stage2

        monkeypatch.setattr(stage2, "RAW_DIR", tmp_path / "missing_raw")
        payload = {**valid_payload, "system_kwp": 5.3, "exact_sizing": True}
        r = client.post("/api/v1/roi-report", json=payload)
        assert r.status_code == 503
        err = r.get_json()["error"]
        assert "raw weather" in err.lower()
        assert "monthly_cashflow" not in r.get_json()
        # Compare and export surface the same actionable 503 instead of a generic 500.
        cmp_r = client.post("/api/v1/compare", json={"systems": [valid_payload, payload]})
        assert cmp_r.status_code == 503
        exp_r = client.post("/api/v1/roi-export?format=csv", json=payload)
        assert exp_r.status_code == 503
        # Explicit false is accepted and uses the reference profile.
        ok = client.post("/api/v1/roi-report", json={**valid_payload, "exact_sizing": False})
        assert ok.status_code == 200
        assert ok.get_json()["input"]["site"].get("generation_basis") is None

        # Auto exact sizing falls back with a visible warning when raw weather is missing.
        auto = client.post("/api/v1/roi-report",
                           json={**valid_payload, "system_kwp": 5.3, "auto_exact_sizing": True})
        assert auto.status_code == 200, auto.get_data(as_text=True)
        auto_data = auto.get_json()
        assert auto_data["input"]["site"].get("generation_basis") is None
        assert any(w["code"] == "exact_sizing_fallback" for w in auto_data["warnings"])
        # Compare rows carry settlement mode and distribution percentile columns.
        cmp = client.post("/api/v1/compare", json={"systems": [valid_payload, {
            **valid_payload, "city": "mumbai"}]}).get_json()
        row = cmp["comparisons"][0]
        assert row["settlement_mode"] == "annual_net_metering"
        assert row["settlement_surplus_treatment"] == "export_rate"
        assert "lapsed_kwh" in row and "retail_offset_kwh" in row and "credited_export_kwh" in row
        for key in ("npv_p10_rs", "npv_p50_rs", "npv_p90_rs"):
            assert key in row

    def test_compare_export_csv_and_xlsx(self, client, valid_payload, tmp_path):
        import csv
        import io
        import zipfile

        from openpyxl import load_workbook

        systems = [
            valid_payload,
            {**valid_payload, "city": "mumbai", "system_kwp": 8.0, "install_cost_rs": 360_000},
        ]
        r = client.post("/api/v1/compare-export?format=csv", json={"systems": systems})
        assert r.status_code == 200, r.get_data(as_text=True)
        assert r.mimetype == "text/csv"
        assert r.headers["X-Export-Filename"].endswith(".csv")
        rows = list(csv.DictReader(io.StringIO(r.get_data(as_text=True))))
        assert len(rows) == 2
        assert {"city", "settlement_mode", "settlement_surplus_treatment", "npv_rs",
                "npv_p10_rs", "npv_p50_rs", "npv_p90_rs", "retail_offset_kwh",
                "credited_export_kwh", "lapsed_kwh", "warnings"} <= set(rows[0])

        x = client.post("/api/v1/compare-export?format=xlsx", json={"systems": systems})
        assert x.status_code == 200
        assert "spreadsheetml" in x.mimetype
        assert x.headers["X-Export-Filename"].endswith(".xlsx")
        assert zipfile.is_zipfile(io.BytesIO(x.get_data()))
        wb = load_workbook(io.BytesIO(x.get_data()), read_only=True)
        assert "Comparison" in wb.sheetnames and wb["Comparison"].max_row == 3
        wb.close()

        # A single system is allowed for compare-export, and "excel" is an alias.
        one = client.post("/api/v1/compare-export?format=excel", json={"systems": [valid_payload]})
        assert one.status_code == 200 and "spreadsheetml" in one.mimetype
        assert client.post("/api/v1/compare-export?format=pdf", json={"systems": systems}).status_code == 422
        assert client.post("/api/v1/compare-export?format=csv", json={"systems": []}).status_code == 422
        assert client.post("/api/v1/compare-export?format=csv",
                           json={"systems": systems, "extra": 1}).status_code == 422
        assert client.post("/api/v1/compare-export?format=csv",
                           data="not json").status_code == 415
        bad = client.post("/api/v1/compare-export?format=csv", json={"systems": [valid_payload, {
            **valid_payload, "city": "atlantis"}]})
        assert bad.status_code == 422
        assert any(f["field"] == "systems[1].city" for f in bad.get_json()["fields"])

    def test_cli_all_cities_batch_exports(self, synthetic_sites, tmp_path, config,
                                          monkeypatch, capsys):
        import csv
        import io

        import stage56_financial_roi as stage56
        import stage2_simulate_pv as stage2

        monkeypatch.setattr(stage2, "RAW_DIR", tmp_path / "missing_raw")
        csv_path = tmp_path / "all.csv"
        xlsx_path = tmp_path / "all.xlsx"
        # Export flags alone enable batch mode (no explicit --all-cities).
        rc = stage56.main([
            "--kwp", "5.3", "--no-plot",
            "--auto-exact-sizing",
            "--all-cities-csv", str(csv_path),
            "--all-cities-xlsx", str(xlsx_path),
        ])
        assert rc == 0
        out = capsys.readouterr().out
        assert out.count("WARNING [") >= len(config["sites"])
        assert "Fell back" in out
        assert csv_path.exists() and xlsx_path.exists()
        rows = list(csv.DictReader(io.StringIO(csv_path.read_text(encoding="utf-8"))))
        assert len(rows) == len(config["sites"]) == 12
        assert {r["city"] for r in rows} == set(config["sites"])
        assert all("Fell back" in r["warnings"] for r in rows)
        assert all(r["settlement_mode"] in {"annual_net_metering", "monthly_net_metering"}
                   for r in rows)
        assert all(row["lapsed_kwh"] != "" for row in rows)

    def test_missing_profile_returns_503(self, client, valid_payload, tmp_path, monkeypatch):
        monkeypatch.setenv("SOLAR_SITES_DIR", str(tmp_path / "empty_sites"))
        r = client.post("/api/v1/roi-report", json=valid_payload)
        assert r.status_code == 503
        data = r.get_json()
        assert "profile" in data["error"].lower()
        assert "monthly_cashflow" not in data
        h = client.get("/api/v1/health")
        assert h.status_code == 503
        assert h.get_json()["status"] == "degraded"
        assert client.get("/").get_json()["forecast_ready"] is False

    def test_internal_error_does_not_leak_details(self, client, valid_payload, app_module, monkeypatch):
        def boom(**kwargs):
            raise RuntimeError("secret-database-password-123")
        monkeypatch.setattr(app_module, "project_system", boom)
        r = client.post("/api/v1/roi-report", json=valid_payload)
        assert r.status_code == 500
        body = r.get_data(as_text=True)
        assert "secret-database-password" not in body
        data = r.get_json()
        assert "detail" not in data
        assert data["error"] == "Internal ROI calculation error"


# ─────────────────────────────────────────────────────────────────────────────
# Real generated artifacts (integration; skips if pipeline not run)
# ─────────────────────────────────────────────────────────────────────────────

class TestRealArtifacts:
    def test_processed_data_comes_from_the_configured_location(self, config):
        raw_meta_path = RAW_DIR / "delhi_meta.json"
        raw_csv = RAW_DIR / "delhi_hourly.csv"
        proc_csv = PROCESSED_DIR / "delhi_hourly.csv"
        sim_meta_path = PROCESSED_DIR / "delhi_sim_meta.json"
        legacy = PROCESSED_DIR / "weather_and_simulated_hourly_power.csv"

        if not raw_meta_path.exists():
            if legacy.exists() or proc_csv.exists():
                pytest.fail("Legacy processed data exists without traceable raw weather metadata; "
                            "it was simulated for the wrong location (45N) and must be regenerated/deleted.")
            pytest.skip("Stage 1 has not been run for Delhi")
        assert raw_csv.exists() and proc_csv.exists() and sim_meta_path.exists()

        site = config["sites"]["delhi"]
        raw_meta = json.loads(raw_meta_path.read_text(encoding="utf-8"))
        sim_meta = json.loads(sim_meta_path.read_text(encoding="utf-8"))
        # Raw and simulated metadata must both point at the Delhi site.
        for meta in (raw_meta, sim_meta):
            assert abs(meta["lat"] - site["lat"]) < 1e-4
            assert abs(meta["lon"] - site["lon"]) < 1e-4
            assert meta["tz"] == site["tz"]
        assert raw_meta["rows"] == raw_meta["expected_rows"] or raw_meta["completeness"] >= 0.99
        assert abs(raw_meta["completeness"] - 1.0) < 0.01

        raw = pd.read_csv(raw_csv, index_col="Timestamp", parse_dates=True)
        proc = pd.read_csv(proc_csv, index_col="Timestamp", parse_dates=True)
        # Raw is UTC; processed is site-local (Asia/Kolkata, +05:30). CSV
        # round-trips the offset rather than the IANA name, so check the offset.
        assert raw.index.tz is not None and str(raw.index.tz) == "UTC"
        assert proc.index.tz is not None
        assert proc.index[0].utcoffset() == pd.Timedelta(hours=5, minutes=30)
        assert proc.index[0] == raw.index[0]  # same instant, different wall clock

        # 2016-2025 inclusive: 10 years + leap days in 2016, 2020 and 2024.
        expected_hours = (pd.Timestamp("2026-01-01", tz="UTC") - pd.Timestamp("2016-01-01", tz="UTC")).total_seconds() / 3600
        assert expected_hours == 87_672
        assert len(raw) == pytest.approx(expected_hours, rel=0.0, abs=1), "2016-2025 UTC must be complete (incl. leap days)"
        assert raw.index.min() == pd.Timestamp("2016-01-01 00:00", tz="UTC")
        assert raw.index.max() == pd.Timestamp("2025-12-31 23:00", tz="UTC")
        assert len(proc) == len(raw)

        # The processed weather columns must be the same weather, just timezone-shifted.
        raw_utc = raw.tz_convert("UTC")
        proc_utc = proc.tz_convert("UTC")
        common = raw_utc.index.intersection(proc_utc.index)
        assert len(common) >= 0.99 * len(raw)
        diff = (raw_utc.loc[common, "ALLSKY_SFC_SW_DWN"] - proc_utc.loc[common, "ALLSKY_SFC_SW_DWN"]).abs()
        assert diff.mean() < 1.0, f"processed GHI differs from raw Delhi GHI by {diff.mean():.1f} W/m2"
        for col in ("simulated_ac_power_W", "shading_factor", "ac_power_shaded_W", "system_kwp"):
            assert col in proc.columns
        assert (proc["ac_power_shaded_W"] <= proc["simulated_ac_power_W"] + 1e-6).all()
        assert not legacy.exists(), "legacy wrong-location processed file should be removed"

    def test_all_configured_cities_have_profiles(self, config):
        if not SITES_DIR.exists() or not list(SITES_DIR.glob("*.json")):
            pytest.skip("Stage 4 profiles not generated yet")
        for city in config["sites"]:
            assert (SITES_DIR / f"{city}.json").exists(), f"Missing Stage 4 profile for {city}"
            assert (SITES_DIR / f"{city}_hourly_1kwp.csv.gz").exists(), f"Missing hourly profile for {city}"
            meta = json.loads((SITES_DIR / f"{city}.json").read_text(encoding="utf-8"))
            assert meta.get("yearly_hourly_file"), f"Missing per-year hourly metadata for {city}"
            assert (SITES_DIR / meta["yearly_hourly_file"]).exists(), f"Missing per-year hourly data for {city}"

    def test_profiles_are_complete_and_monotonic(self, config):
        if not SITES_DIR.exists() or not list(SITES_DIR.glob("*.json")):
            pytest.skip("Stage 4 profiles not generated yet")
        for city in config["sites"]:
            path = SITES_DIR / f"{city}.json"
            if not path.exists():
                continue
            meta = json.loads(path.read_text(encoding="utf-8"))
            prof = pd.DataFrame(meta["monthly_profile"])
            assert len(prof) == 12, city
            assert list(prof["month"].astype(int)) == list(range(1, 13)), city
            assert (prof["kwh_per_kwp"] > 0).all(), city
            assert (prof["p90_kwh_per_kwp"] <= prof["p50_kwh_per_kwp"]).all(), city
            assert meta["p90_annual_kwh_per_kwp"] <= meta["p50_annual_kwh_per_kwp"], city
            assert abs(prof["kwh_per_kwp"].sum() - meta["annual_kwh_per_kwp"]) < 3.0, city
            assert meta["lat"] == pytest.approx(config["sites"][city]["lat"])
            assert meta["lon"] == pytest.approx(config["sites"][city]["lon"])
            hourly = pd.read_csv(SITES_DIR / meta["hourly_profile_file"])
            assert len(hourly) in (8760, 8784), (city, len(hourly))
            assert hourly["kwh_per_kwp"].sum() == pytest.approx(meta["annual_kwh_per_kwp"], rel=0.03), city
            assert (hourly["kwh_per_kwp"] >= 0).all()

    def test_delhi_specific_yield_is_realistic(self):
        path = SITES_DIR / "delhi.json"
        if not path.exists():
            pytest.skip("Delhi profile not generated yet")
        meta = json.loads(path.read_text(encoding="utf-8"))
        yield_kwh_per_kwp = meta["annual_kwh_per_kwp"]
        # Old wrong-location data was not Delhi; honest Delhi yield should sit here.
        assert 1_300 <= yield_kwh_per_kwp <= 1_750, f"Delhi yield {yield_kwh_per_kwp} kWh/kWp/yr out of range"
        by_year = meta["by_year_kwh_per_kwp"]
        assert len(by_year) == 10 and set(by_year) == {str(y) for y in range(2016, 2026)}
        # Monsoon months (Jul/Aug) must generate less than pre-monsoon (Mar/Apr/May).
        prof = {int(r["month"]): r["kwh_per_kwp"] for r in meta["monthly_profile"]}
        assert prof[7] < prof[3] and prof[8] < prof[4]
        assert prof[12] < prof[3]

    def test_real_cities_generate_different_energy_and_scale_with_kwp(self, config):
        if not (SITES_DIR / "delhi.json").exists():
            pytest.skip("Stage 4 profiles not generated yet")
        delhi = load_site_profile("delhi")
        ahmedabad = load_site_profile("ahmedabad")
        a3 = _run(config, delhi, city="delhi", kwp=3.0, cost=135_000)
        a6 = _run(config, delhi, city="delhi", kwp=6.0)
        b6 = _run(config, ahmedabad, city="ahmedabad", kwp=6.0)
        assert a3["result"]["total_kwh"] / a6["result"]["total_kwh"] == pytest.approx(0.5, rel=0.005)
        rel = abs(a6["result"]["total_kwh"] - b6["result"]["total_kwh"]) / a6["result"]["total_kwh"]
        assert rel > 0.05, f"Delhi vs Ahmedabad generation differs by only {rel * 100:.1f}%"
        # Ahmedabad (23N, high-irradiance Gujarat) should out-yield Delhi per kWp.
        assert ahmedabad["meta"]["annual_kwh_per_kwp"] > delhi["meta"]["annual_kwh_per_kwp"]

    def test_delhi_real_project_is_plausible(self, config):
        if not (SITES_DIR / "delhi.json").exists():
            pytest.skip("Delhi profile not generated yet")
        profile = load_site_profile("delhi")
        out = _run(config, profile, city="delhi", kwp=6.0, cost=270_000, usage=450.0)
        res = out["result"]
        assert res["payback_years"] is not None
        assert 2.0 <= res["payback_years"] <= 6.0
        assert 5.0 <= res["irr_annual_pct"] <= 60.0
        assert res["net_profit_horizon_rs"] > 0
        assert res["npv_rs"] > 0
        assert res["self_consumed_kwh"] > 0 and res["exported_kwh"] > 0
        assert 1_300 <= res["specific_yield_kwh_per_kwp"] <= 1_750

    def test_exact_resimulation_selects_inverter_and_caches_profile(self, config, tmp_path):
        if not (RAW_DIR / "delhi_hourly.csv").exists() or not (RAW_DIR / "delhi_meta.json").exists():
            pytest.skip("Stage 1 raw weather not generated yet")
        from sizing import load_or_resimulate_profile, resimulated_cache_dir

        profile = load_or_resimulate_profile("delhi", 4.2, config, sites_dir=tmp_path, raw_dir=RAW_DIR)
        meta = profile["meta"]
        assert meta["generation_basis"] == "resimulated"
        assert meta["layout_mode"] == "resimulated"
        assert meta["requested_kwp"] == pytest.approx(4.2)
        assert meta["system_kwp_ref"] == pytest.approx(4.2, abs=0.1)
        assert meta["inverter"]
        assert 1.0 <= meta["dc_ac_ratio"] <= 1.35
        assert profile["hourly"] is not None and len(profile["hourly"]) in (8760, 8784)
        cache_dir = resimulated_cache_dir("delhi", 4.2, tmp_path)
        assert (cache_dir / "delhi.json").exists()
        assert (cache_dir / "delhi_hourly_1kwp.csv.gz").exists()
        # Second call hits the cache and keeps the same metadata.
        cached = load_or_resimulate_profile("delhi", 4.2, config, sites_dir=tmp_path, raw_dir=RAW_DIR)
        assert cached["meta"] == meta
