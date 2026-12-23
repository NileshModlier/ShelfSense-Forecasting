"""The bundle creates a schema and nothing that would train or serve a model."""

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]


def test_schema_is_shelfsense_in_the_shared_catalog():
    document = yaml.safe_load((ROOT / "resources" / "shelfsense.schema.yml").read_text(encoding="utf-8"))
    resources = document["resources"]

    assert set(resources) == {"schemas"}
    schema = resources["schemas"]["shelfsense"]
    assert schema["name"] == "shelfsense"
    assert schema["catalog_name"] == "${var.catalog}"
    assert schema["properties"]["phase"] == "foundation"


def test_bundle_includes_resources_and_shares_the_retailpulse_catalog():
    document = yaml.safe_load((ROOT / "databricks.yml").read_text(encoding="utf-8"))

    assert document["bundle"]["name"] == "shelfsense"
    assert document["include"] == ["resources/*.yml"]
    assert document["variables"]["catalog"]["default"] == "main"
    assert "dev" in document["targets"]
    assert "prod" in document["targets"]
    assert "jobs" not in document
    assert "pipelines" not in document
