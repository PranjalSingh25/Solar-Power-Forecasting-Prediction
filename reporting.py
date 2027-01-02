"""CSV / Excel export helpers shared by the API and CLI.

The CSV export is the monthly cash-flow table (one row per month). The Excel
workbook contains the summary, annual roll-up, monthly cash flow, export-rate
scenarios and the one-at-a-time sensitivity tornado.
"""
from __future__ import annotations

import csv
import io
from pathlib import Path

from solar_common import format_payback

MONTHLY_COLUMNS = [
    "month_idx", "year", "month", "kwh_generated", "self_consumed_kwh", "exported_kwh",
    "retail_offset_kwh", "credited_export_kwh", "lapsed_kwh", "bank_close_kwh",
    "tariff_multiplier", "export_rate_rs_per_kwh", "grid_savings_rs", "export_credit_rs",
    "tax_shield_rs", "om_cost_rs", "replacement_cost_rs", "net_monthly_rs", "cumulative_rs",
    "emi_rs", "principal_rs", "interest_rs", "net_monthly_after_financing_rs",
    "equity_cumulative_rs",
]


def annual_summary(projection: dict) -> list[dict]:
    """Aggregate monthly cash flows to one row per year."""
    years: dict[int, dict] = {}
    for row in projection["monthly_cashflow"]:
        y = years.setdefault(int(row["year"]), {
            "year": int(row["year"]),
            "kwh_generated": 0.0,
            "self_consumed_kwh": 0.0,
            "exported_kwh": 0.0,
            "retail_offset_kwh": 0.0,
            "credited_export_kwh": 0.0,
            "lapsed_kwh": 0.0,
            "grid_savings_rs": 0.0,
            "export_credit_rs": 0.0,
            "tax_shield_rs": 0.0,
            "om_cost_rs": 0.0,
            "replacement_cost_rs": 0.0,
            "net_rs": 0.0,
            "cumulative_rs": 0.0,
            "emi_rs": 0.0,
            "principal_rs": 0.0,
            "interest_rs": 0.0,
            "net_after_financing_rs": 0.0,
            "equity_cumulative_rs": 0.0,
        })
        y["kwh_generated"] += row["kwh_generated"]
        y["self_consumed_kwh"] += row["self_consumed_kwh"]
        y["exported_kwh"] += row["exported_kwh"]
        y["retail_offset_kwh"] += row.get("retail_offset_kwh", 0.0)
        y["credited_export_kwh"] += row.get("credited_export_kwh", 0.0)
        y["lapsed_kwh"] += row.get("lapsed_kwh", 0.0)
        y["grid_savings_rs"] += row["grid_savings_rs"]
        y["export_credit_rs"] += row["export_credit_rs"]
        y["tax_shield_rs"] += row.get("tax_shield_rs", 0.0)
        y["om_cost_rs"] += row["om_cost_rs"]
        y["replacement_cost_rs"] += row["replacement_cost_rs"]
        y["net_rs"] += row["net_monthly_rs"]
        y["cumulative_rs"] = row["cumulative_rs"]
        y["emi_rs"] += row.get("emi_rs", 0.0)
        y["principal_rs"] += row.get("principal_rs", 0.0)
        y["interest_rs"] += row.get("interest_rs", 0.0)
        y["net_after_financing_rs"] += row.get("net_monthly_after_financing_rs", row["net_monthly_rs"])
        y["equity_cumulative_rs"] = row.get("equity_cumulative_rs", row["cumulative_rs"])
    rows = []
    for year in sorted(years):
        y = years[year]
        for key in ("kwh_generated", "self_consumed_kwh", "exported_kwh", "retail_offset_kwh",
                    "credited_export_kwh", "lapsed_kwh", "grid_savings_rs",
                    "export_credit_rs", "tax_shield_rs", "om_cost_rs", "replacement_cost_rs",
                    "net_rs", "cumulative_rs", "emi_rs", "principal_rs", "interest_rs",
                    "net_after_financing_rs", "equity_cumulative_rs"):
            y[key] = round(y[key], 2)
        rows.append(y)
    return rows


def projection_csv(projection: dict) -> str:
    """Monthly cash-flow table as CSV text (no summary header rows)."""
    buf = io.StringIO(newline="")
    writer = csv.DictWriter(buf, fieldnames=MONTHLY_COLUMNS, extrasaction="ignore")
    writer.writeheader()
    for row in projection["monthly_cashflow"]:
        writer.writerow({k: row.get(k, "") for k in MONTHLY_COLUMNS})
    return buf.getvalue()


def comparison_csv(rows: list[dict]) -> str:
    """Side-by-side scenario comparison as CSV text."""
    if not rows:
        return ""
    columns: list[str] = []
    for row in rows:
        for key in row:
            if key not in columns:
                columns.append(key)
    buf = io.StringIO(newline="")
    writer = csv.DictWriter(buf, fieldnames=columns, extrasaction="ignore")
    writer.writeheader()
    for row in rows:
        writer.writerow(row)
    return buf.getvalue()


def projection_xlsx(projection: dict) -> bytes:
    """Multi-sheet Excel workbook (bytes) for a projection."""
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font, PatternFill

    wb = Workbook()
    bold = Font(bold=True)
    header_fill = PatternFill("solid", fgColor="DCEBE5")

    def style_header(ws, row_idx: int = 1):
        for cell in ws[row_idx]:
            cell.font = bold
            cell.fill = header_fill
            cell.alignment = Alignment(horizontal="center")
        ws.freeze_panes = f"A{row_idx + 1}"

    def write_rows(ws, headers: list[str], rows: list[list]):
        ws.append(headers)
        style_header(ws)
        for row in rows:
            ws.append(row)
        for column_cells in ws.columns:
            width = max(len(str(c.value)) if c.value is not None else 0 for c in column_cells)
            ws.column_dimensions[column_cells[0].column_letter].width = min(max(width + 2, 12), 48)

    inp = projection["input"]
    sub = projection["subsidy"]
    res = projection["result"]
    site = inp["site"]
    export_info = res["tariff_basis"].get("export_credit", {})
    settlement = res["tariff_basis"].get("settlement", {})
    tou = res["tariff_basis"].get("tou")
    subsidy_basis = sub.get("state_subsidy_basis") or {}
    financing = projection.get("financing") or {}
    equity = financing.get("equity_result") or {}
    tax = projection.get("tax") or {}
    dist = (projection.get("yield_distribution") or {}).get("percentiles", {})
    npv_dist = dist.get("npv_rs", {})

    ws = wb.active
    ws.title = "Summary"
    summary_rows = [
        ("City", f"{site.get('name')} ({inp['city']})"),
        ("DISCOM", site.get("discom") or ""),
        ("System size (kWp)", inp["system_kwp"]),
        ("Installed cost (Rs)", inp["install_cost_rs"]),
        ("PM Surya Ghar subsidy (Rs)", sub["pm_surya_ghar_rs"]),
        ("State subsidy (Rs)", sub["state_subsidy_rs"]),
        ("State subsidy source", subsidy_basis.get("source") or ""),
        ("State subsidy source URL", subsidy_basis.get("source_url") or ""),
        ("State subsidy verified on", subsidy_basis.get("verified_on") or ""),
        ("State subsidy confidence", subsidy_basis.get("confidence") or ""),
        ("Total subsidy (Rs)", sub["total_subsidy_rs"]),
        ("Net investment (Rs)", sub["net_investment_rs"]),
        ("Financing enabled", bool(financing.get("enabled"))),
        ("Loan fraction", financing.get("loan_fraction", 0.0)),
        ("Loan principal (Rs)", financing.get("loan_principal_rs", 0.0)),
        ("Loan interest rate", financing.get("loan_interest_rate", 0.0)),
        ("Loan tenure (years)", financing.get("loan_tenure_years")),
        ("Monthly EMI (Rs)", financing.get("monthly_emi_rs", 0.0)),
        ("Total interest (Rs)", financing.get("total_interest_rs", 0.0)),
        ("Total loan payment (Rs)", financing.get("total_payment_rs", 0.0)),
        ("Loan outstanding at horizon (Rs)", financing.get("loan_outstanding_at_horizon_rs", 0.0)),
        ("Upfront equity (Rs)", financing.get("upfront_equity_rs", sub["net_investment_rs"])),
        ("Equity payback", equity.get("payback_readable", "")),
        ("Equity payback month", equity.get("payback_month")),
        ("Equity NPV (Rs)", equity.get("npv_rs")),
        ("Equity IRR (%)", equity.get("irr_annual_pct")),
        ("Equity net profit over horizon (Rs)", equity.get("net_profit_horizon_rs")),
        ("Tax shield enabled", bool(tax.get("enabled"))),
        ("Tax rate", tax.get("tax_rate", 0.0)),
        ("Depreciation rate (WDV)", tax.get("depreciation_rate", 0.0)),
        ("Depreciation basis", tax.get("depreciation_basis", "")),
        ("Depreciation basis amount (Rs)", tax.get("depreciation_basis_rs", 0.0)),
        ("Total tax shield (Rs)", tax.get("total_tax_shield_rs", 0.0)),
        ("Tax source", tax.get("source") or ""),
        ("Tax source URL", tax.get("source_url") or ""),
        ("Tax verified on", tax.get("verified_on") or ""),
        ("Tax confidence", tax.get("confidence") or ""),
        ("Monthly usage baseline (kWh)", inp["monthly_usage_kwh"]),
        ("Annual usage profile (kWh)", inp["annual_usage_kwh"]),
        ("Load profile", inp["load_profile"]),
        ("Settlement mode", settlement.get("mode") or inp.get("settlement_mode") or ""),
        ("Settlement surplus treatment", settlement.get("surplus_treatment") or ""),
        ("Settlement bank cap (kWh)", settlement.get("bank_cap_kwh")),
        ("Settlement carry-forward expiry (months)", settlement.get("carry_forward_expiry_months")),
        ("Settlement annual credited export cap (kWh)", settlement.get("annual_credited_export_cap_kwh")),
        ("Settlement source", settlement.get("source") or ""),
        ("Settlement source URL", settlement.get("source_url") or ""),
        ("Settlement verified on", settlement.get("verified_on") or ""),
        ("Settlement confidence", settlement.get("confidence") or ""),
        ("Export rate - effective (Rs/kWh)", inp["export_rate_rs_per_kwh"]),
        ("Export rate - site base (Rs/kWh)", export_info.get("rate_rs_per_kwh")),
        ("Export credit basis", export_info.get("basis") or ""),
        ("Export credit source", export_info.get("source") or ""),
        ("Export credit source URL", export_info.get("source_url") or ""),
        ("Export credit verified on", export_info.get("verified_on") or ""),
        ("Export credit confidence", export_info.get("confidence") or ""),
        ("Export eligibility multiplier", inp["net_metering_pct"]),
        ("Tariff escalation", inp["tariff_escalation"]),
        ("Discount rate", inp["discount_rate"]),
        ("Horizon (years)", inp["horizon_years"]),
        ("Degradation rate", inp["degradation_rate"]),
        ("Annual O&M (Rs)", inp["annual_om_rs"]),
        ("O&M escalation", inp["om_escalation"]),
        ("Inverter replacement year", inp["inverter_replacement_year"]),
        ("Inverter replacement cost (Rs)", inp["inverter_replacement_cost_rs"]),
        ("Payback", res["payback_readable"]),
        ("Payback month", res["payback_month"]),
        ("Payback - discounted (years)", res["payback_discounted_years"]),
        ("Net profit over horizon (Rs)", res["net_profit_horizon_rs"]),
        ("NPV (Rs)", res["npv_rs"]),
        ("Historical-year NPV P10 upside (Rs)", npv_dist.get("p10")),
        ("Historical-year NPV P50 (Rs)", npv_dist.get("p50")),
        ("Historical-year NPV P90 cautious (Rs)", npv_dist.get("p90")),
        ("Annual IRR (%)", res["irr_annual_pct"]),
        ("Total generation (kWh)", res["total_kwh"]),
        ("Self-consumed (kWh)", res["self_consumed_kwh"]),
        ("Exported (kWh)", res["exported_kwh"]),
        ("Retail-offset exports (kWh)", res.get("retail_offset_kwh")),
        ("Credited exports (kWh)", res.get("credited_export_kwh")),
        ("Lapsed surplus (kWh)", res.get("lapsed_kwh")),
        ("Tax shield total (Rs)", res.get("tax_shield_total_rs", 0.0)),
        ("Specific yield (kWh/kWp/yr)", res["specific_yield_kwh_per_kwp"]),
        ("CO2 avoided (tonnes)", res["co2_saved_tonnes"]),
        ("Tariff basis effective from", res["tariff_basis"].get("effective_from") or ""),
        ("Tariff source", res["tariff_basis"].get("source") or ""),
        ("Tariff source URL", res["tariff_basis"].get("source_url") or ""),
        ("Tariff verified on", res["tariff_basis"].get("verified_on") or ""),
        ("Tariff confidence", res["tariff_basis"].get("confidence") or ""),
        ("Fuel adjustment (Rs/kWh)", res["tariff_basis"].get("fac_rs_per_kwh", 0.0)),
        ("Electricity duty (%)", res["tariff_basis"].get("duty_pct", 0.0) * 100),
        ("Free units (kWh/month)", res["tariff_basis"].get("free_units_kwh", 0.0)),
        ("ToU schedule", (tou or {}).get("note") or (tou or {}).get("source")
         or ("Not applied (no sourced schedule for this site)" if not tou else "")),
        ("ToU source URL", (tou or {}).get("source_url") or ""),
        ("ToU confidence", (tou or {}).get("confidence") or ""),
        ("Export note", res["tariff_basis"].get("net_metering_note") or ""),
        ("Warnings", " | ".join(w.get("message", "") for w in projection.get("warnings", []))),
        ("Disclaimer", "Indicative estimate only. Verify tariffs, export rules and site conditions before investing."),
    ]
    write_rows(ws, ["Metric", "Value"], [[k, v] for k, v in summary_rows])
    ws.column_dimensions["A"].width = 38
    ws.column_dimensions["B"].width = 90
    for row in ws.iter_rows(min_row=2, min_col=2, max_col=2):
        for cell in row:
            cell.alignment = Alignment(wrap_text=True, vertical="top")

    ws = wb.create_sheet("Annual")
    annual = annual_summary(projection)
    write_rows(
        ws,
        ["Year", "Generation kWh", "Self-used kWh", "Exported kWh", "Retail-offset kWh",
         "Credited export kWh", "Lapsed kWh", "Bill savings Rs", "Export credit Rs",
         "Tax shield Rs", "O&M Rs", "Replacement Rs", "Net Rs", "Cumulative Rs",
         "EMI Rs", "Principal Rs", "Interest Rs", "Net after financing Rs",
         "Equity cumulative Rs"],
        [[r["year"], r["kwh_generated"], r["self_consumed_kwh"], r["exported_kwh"],
          r["retail_offset_kwh"], r["credited_export_kwh"], r["lapsed_kwh"],
          r["grid_savings_rs"], r["export_credit_rs"], r["tax_shield_rs"], r["om_cost_rs"],
          r["replacement_cost_rs"], r["net_rs"], r["cumulative_rs"], r["emi_rs"],
          r["principal_rs"], r["interest_rs"], r["net_after_financing_rs"],
          r["equity_cumulative_rs"]] for r in annual],
    )

    ws = wb.create_sheet("Monthly")
    write_rows(
        ws,
        [c.replace("_", " ").title() for c in MONTHLY_COLUMNS],
        [[row.get(c) for c in MONTHLY_COLUMNS] for row in projection["monthly_cashflow"]],
    )

    ws = wb.create_sheet("Export scenarios")
    scenarios = projection.get("sensitivity", {}).get("export_compensation", {}).get("scenarios", [])
    write_rows(
        ws,
        ["Case", "Export rate Rs/kWh", "Payback", "Payback month", "NPV Rs", "IRR %", "Net profit Rs"],
        [[s["case"], s["export_rate_rs_per_kwh"], s["payback_readable"], s["payback_month"],
          s["npv_rs"], s["irr_annual_pct"], s["net_profit_horizon_rs"]] for s in scenarios],
    )

    ws = wb.create_sheet("Sensitivity tornado")
    tornado = projection.get("sensitivity", {}).get("tornado", [])
    write_rows(
        ws,
        ["Driver", "Low label", "High label", "NPV low Rs", "NPV high Rs", "NPV swing Rs",
         "Payback low (months)", "Payback high (months)", "IRR low %", "IRR high %"],
        [[t["label"], t["low_label"], t["high_label"], t["npv_low_rs"], t["npv_high_rs"],
          t["npv_swing_rs"], t["payback_low_month"], t["payback_high_month"],
          t["irr_low_pct"], t["irr_high_pct"]] for t in tornado],
    )

    ws = wb.create_sheet("Yield distribution")
    dist = projection.get("yield_distribution")
    if dist:
        write_rows(
            ws,
            ["Year", "NPV Rs", "Payback months", "IRR %", "Net profit Rs",
             "Total kWh", "Specific yield kWh/kWp/yr"],
            [[o["year"], o["npv_rs"], o["payback_month"], o["irr_annual_pct"],
              o["net_profit_horizon_rs"], o["total_kwh"], o["specific_yield_kwh_per_kwp"]]
             for o in dist.get("outcomes", [])],
        )
    else:
        write_rows(ws, ["Note"], [["No historical-year profiles were supplied for this projection."]])

    ws2 = wb.create_sheet("Yield percentiles")
    if dist:
        pct = dist.get("percentiles", {})
        write_rows(
            ws2,
            ["Metric", "P10 upside", "P50", "P90 cautious"],
            [[name, vals.get("p10"), vals.get("p50"), vals.get("p90")]
             for name, vals in pct.items()],
        )
    else:
        write_rows(ws2, ["Note"], [["No historical-year percentiles for this projection."]])

    buf = io.BytesIO()
    wb.save(buf)
    return buf.getvalue()


def comparison_xlsx(rows: list[dict]) -> bytes:
    """Excel workbook for a comparison / all-cities batch (bytes)."""
    from openpyxl import Workbook
    from openpyxl.styles import Font, PatternFill

    wb = Workbook()
    ws = wb.active
    ws.title = "Comparison"
    columns: list[str] = []
    for row in rows:
        for key in row:
            if key not in columns:
                columns.append(key)
    ws.append(columns)
    for cell in ws[1]:
        cell.font = Font(bold=True)
        cell.fill = PatternFill("solid", fgColor="DCEBE5")
    for row in rows:
        ws.append([row.get(c, "") for c in columns])
    for column_cells in ws.columns:
        width = max(len(str(c.value)) if c.value is not None else 0 for c in column_cells)
        ws.column_dimensions[column_cells[0].column_letter].width = min(max(width + 2, 12), 48)
    buf = io.BytesIO()
    wb.save(buf)
    return buf.getvalue()


def comparison_bytes(rows: list[dict], fmt: str) -> tuple[bytes, str, str]:
    """Return ``(content, content_type, extension)`` for a comparison export."""
    fmt = (fmt or "").lower().lstrip(".")
    if fmt == "csv":
        return comparison_csv(rows).encode("utf-8"), "text/csv; charset=utf-8", "csv"
    if fmt in ("xlsx", "excel"):
        return (comparison_xlsx(rows),
                "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", "xlsx")
    raise ValueError("format must be 'csv' or 'xlsx'")


def comparison_filename(rows: list[dict], ext: str) -> str:
    if len(rows) == 1:
        city = rows[0].get("city", "system")
        return f"solar_comparison_{city}.{ext}"
    return f"solar_comparison_{len(rows)}systems.{ext}"


def write_comparison_export(rows: list[dict], path: str | Path) -> Path:
    path = Path(path)
    fmt = path.suffix.lower().lstrip(".")
    if fmt not in ("csv", "xlsx"):
        raise ValueError("Export path must end in .csv or .xlsx")
    content, _, _ = comparison_bytes(rows, fmt)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    return path


def export_bytes(projection: dict, fmt: str) -> tuple[bytes, str, str]:
    """Return ``(content, content_type, file_extension)`` for ``csv`` or ``xlsx``."""
    fmt = (fmt or "").lower().lstrip(".")
    if fmt == "csv":
        return projection_csv(projection).encode("utf-8"), "text/csv; charset=utf-8", "csv"
    if fmt in ("xlsx", "excel"):
        return (projection_xlsx(projection),
                "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", "xlsx")
    raise ValueError("format must be 'csv' or 'xlsx'")


def export_filename(projection: dict, ext: str) -> str:
    inp = projection["input"]
    res = projection["result"]
    return f"solar_roi_{inp['city']}_{inp['system_kwp']:g}kwp_{res['horizon_years']}yr.{ext}"


def write_export(projection: dict, path: str | Path) -> Path:
    """Write CSV or Excel based on the path extension."""
    path = Path(path)
    fmt = path.suffix.lower().lstrip(".")
    if fmt not in ("csv", "xlsx"):
        raise ValueError("Export path must end in .csv or .xlsx")
    content, _, _ = export_bytes(projection, fmt)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    return path
