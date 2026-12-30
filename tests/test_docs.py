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
        path = req["url"].split("{{baseUrl}}", 1)[1]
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
