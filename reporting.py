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
    "tariff_multiplier", "export_rate_rs_per_kwh", "grid_savings_rs", "export_credit_rs",
    "om_cost_rs", "replacement_cost_rs", "net_monthly_rs", "cumulative_rs",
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
            "grid_savings_rs": 0.0,
            "export_credit_rs": 0.0,
            "om_cost_rs": 0.0,
            "replacement_cost_rs": 0.0,
            "net_rs": 0.0,
            "cumulative_rs": 0.0,
        })
        y["kwh_generated"] += row["kwh_generated"]
        y["self_consumed_kwh"] += row["self_consumed_kwh"]
        y["exported_kwh"] += row["exported_kwh"]
        y["grid_savings_rs"] += row["grid_savings_rs"]
        y["export_credit_rs"] += row["export_credit_rs"]
        y["om_cost_rs"] += row["om_cost_rs"]
        y["replacement_cost_rs"] += row["replacement_cost_rs"]
        y["net_rs"] += row["net_monthly_rs"]
        y["cumulative_rs"] = row["cumulative_rs"]
    rows = []
    for year in sorted(years):
        y = years[year]
        for key in ("kwh_generated", "self_consumed_kwh", "exported_kwh", "grid_savings_rs",
                    "export_credit_rs", "om_cost_rs", "replacement_cost_rs", "net_rs", "cumulative_rs"):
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

    ws = wb.active
    ws.title = "Summary"
    summary_rows = [
        ("City", f"{site.get('name')} ({inp['city']})"),
        ("DISCOM", site.get("discom") or ""),
        ("System size (kWp)", inp["system_kwp"]),
        ("Installed cost (Rs)", inp["install_cost_rs"]),
        ("PM Surya Ghar subsidy (Rs)", sub["pm_surya_ghar_rs"]),
        ("State subsidy (Rs)", sub["state_subsidy_rs"]),
        ("Total subsidy (Rs)", sub["total_subsidy_rs"]),
        ("Net investment (Rs)", sub["net_investment_rs"]),
        ("Monthly usage baseline (kWh)", inp["monthly_usage_kwh"]),
        ("Annual usage profile (kWh)", inp["annual_usage_kwh"]),
        ("Load profile", inp["load_profile"]),
        ("Export rate - effective (Rs/kWh)", inp["export_rate_rs_per_kwh"]),
        ("Export rate - site base (Rs/kWh)", export_info.get("rate_rs_per_kwh")),
        ("Export credit basis", export_info.get("basis") or ""),
        ("Export credit source", export_info.get("source") or ""),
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
        ("Annual IRR (%)", res["irr_annual_pct"]),
        ("Total generation (kWh)", res["total_kwh"]),
        ("Self-consumed (kWh)", res["self_consumed_kwh"]),
        ("Exported (kWh)", res["exported_kwh"]),
        ("Specific yield (kWh/kWp/yr)", res["specific_yield_kwh_per_kwp"]),
        ("CO2 avoided (tonnes)", res["co2_saved_tonnes"]),
        ("Tariff basis effective from", res["tariff_basis"].get("effective_from") or ""),
        ("Tariff source", res["tariff_basis"].get("source") or ""),
        ("Export note", res["tariff_basis"].get("net_metering_note") or ""),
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
        ["Year", "Generation kWh", "Self-used kWh", "Exported kWh", "Bill savings Rs",
         "Export credit Rs", "O&M Rs", "Replacement Rs", "Net Rs", "Cumulative Rs"],
        [[r["year"], r["kwh_generated"], r["self_consumed_kwh"], r["exported_kwh"],
          r["grid_savings_rs"], r["export_credit_rs"], r["om_cost_rs"],
          r["replacement_cost_rs"], r["net_rs"], r["cumulative_rs"]] for r in annual],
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

    buf = io.BytesIO()
    wb.save(buf)
    return buf.getvalue()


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
