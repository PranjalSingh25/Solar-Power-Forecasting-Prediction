"""Keep the published API docs aligned with the Flask app."""
from __future__ import annotations

import json
import pathlib

import yaml

from app import app

ROOT = pathlib.Path(__file__).resolve().parents[1]
OPENAPI_PATH = ROOT / "docs" / "openapi.yaml"
POSTMAN_PATH = ROOT / "docs" / "solar_roi.postman_collection.json"


def _load_spec() -> dict:
    return yaml.safe_load(OPENAPI_PATH.read_text(encoding="utf-8"))


def test_openapi_documents_every_route_and_method():
    spec = _load_spec()
    documented = spec["paths"]
    actual: dict[str, set[str]] = {}
    for rule in app.url_map.iter_rules():
        if rule.endpoint == "static":
            continue
        methods = {m.lower() for m in rule.methods if m not in ("HEAD", "OPTIONS")}
        actual[rule.rule] = methods

    assert set(documented) == set(actual)
    for path, methods in actual.items():
        documented_methods = {m.lower() for m in documented[path] if m != "parameters"}
        assert documented_methods == methods, path


def test_openapi_roi_request_matches_validator_fields():
    import app as app_module

    spec = _load_spec()
    schema = spec["components"]["schemas"]["RoiRequest"]
    documented = set(schema["properties"])
    assert documented == set(app_module.REQUIRED_FIELDS) | set(app_module.OPTIONAL_FIELDS)
    assert set(schema["required"]) == set(app_module.REQUIRED_FIELDS)
    assert schema["additionalProperties"] is False


def test_openapi_refs_resolve_and_new_schemas_exist():
    spec = _load_spec()
    schemas = spec["components"]["schemas"]

    def walk(node):
        if isinstance(node, dict):
            if "$ref" in node:
                ref = node["$ref"]
                assert ref.startswith("#/components/schemas/"), ref
                assert ref.split("/")[-1] in schemas, f"unresolved schema ref {ref}"
            for value in node.values():
                walk(value)
        elif isinstance(node, list):
            for value in node:
                walk(value)

    walk(spec)
    for name in ("CompareRequest", "CompareExportRequest", "CompareResponse", "ComparisonRow",
                 "Sensitivity", "ExportScenario", "TornadoRow", "ExportCreditBasis",
                 "SettlementBasis", "TouConfig", "YieldDistribution", "Warning",
                 "Financing", "TaxTreatment"):
        assert name in schemas, name
    assert spec["info"]["version"] == "2.1.0"


def test_postman_collection_only_calls_documented_routes():
    spec = _load_spec()
    collection = json.loads(POSTMAN_PATH.read_text(encoding="utf-8"))
    assert collection["info"]["schema"].endswith("v2.1.0/collection.json")

    def walk(items):
        for item in items:
            if "item" in item:
                yield from walk(item["item"])
            else:
                yield item["name"], item["request"]

    requests = list(walk(collection["item"]))
    assert len(requests) >= 10
    for name, req in requests:
        path = req["url"].split("{{baseUrl}}", 1)[1].split("?", 1)[0]
        assert path in spec["paths"], f"{name}: undocumented path {path}"
        assert req["method"].lower() in spec["paths"][path], f"{name}: undocumented method"


def test_readme_links_exist():
    import re

    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    targets = re.findall(r"\]\(([^)#]+)\)", readme)
    local = [t for t in targets if not t.startswith(("http://", "https://", "mailto:"))]
    assert local, "README should link to local docs"
    for target in local:
        assert (ROOT / target).exists(), f"README link target missing: {target}"


def test_stage56_help_lists_documented_finance_options():
    import subprocess
    import sys

    proc = subprocess.run(
        [sys.executable, str(ROOT / "stage56_financial_roi.py"), "--help"],
        cwd=str(ROOT), capture_output=True, text=True, check=True,
    )
    text = proc.stdout
    for flag in ("--city", "--kwp", "--install-cost", "--monthly-usage", "--monthly-profile",
                 "--load-profile", "--export-rate", "--state-subsidy", "--net-metering-pct",
                 "--tariff-escalation", "--discount-rate", "--horizon-years",
                 "--degradation-rate", "--annual-om", "--om-escalation",
                 "--inverter-replacement-year", "--inverter-replacement-cost",
                 "--no-inverter-replacement", "--exact-sizing", "--auto-exact-sizing",
                 "--loan-fraction", "--loan-interest-rate", "--loan-tenure-years",
                 "--tax-enabled", "--tax-rate", "--depreciation-rate",
                 "--all-cities", "--all-cities-csv", "--all-cities-xlsx",
                 "--export-csv", "--export-xlsx", "--no-plot"):
        assert flag in text, f"stage56 --help is missing {flag}"


def test_readme_python_claim_matches_ci():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    workflow = (ROOT / ".github" / "workflows" / "test.yml").read_text(encoding="utf-8")
    assert "Python-3.11" in readme, "README badge must match the tested Python version"
    assert "Requires **Python 3.11+**" in readme
    assert "3.10+" not in readme
    # The workflow pins the version the README claims; keep them in sync.
    assert "3.11" in workflow and "3.10" not in workflow
