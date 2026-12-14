"""Validate a full ordered model vector against the frozen feature contract."""

import hashlib
import json
import math
from numbers import Real
from pathlib import Path
from typing import Any

import pandas as pd
import pandera.pandas as pa
import yaml

ROOT = Path(__file__).resolve().parents[2]


def _load_contract(schema_hash: str) -> dict[str, Any]:
    path = ROOT / "contracts/feature-contract.json"
    contract = json.loads(path.read_text(encoding="utf-8"))
    declared = contract.pop("schema_hash")
    canonical = json.dumps(contract, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)
    computed = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    config = yaml.safe_load((ROOT / "ml/configs/features.yaml").read_text(encoding="utf-8"))
    if not schema_hash == computed == declared == config["schema_hash"]:
        raise ValueError("Feature schema_hash mismatch")
    velocity = contract["x-velocity"]
    windows = {window["seconds"] for window in config["windows"].values() if window["scope"] == "model"}
    if (
        config["window_bounds"] != velocity["window"]
        or config["time_basis"] != velocity["time_basis"]
        or windows != {feature["window_seconds"] for feature in velocity["features"]}
        or any(config["cold_start"][key] != velocity[key] for key in ("empty_value", "missing_entity_value"))
    ):
        raise ValueError("Feature config differs from the velocity contract")
    return contract


def _valid_value(value: object, spec: dict[str, Any]) -> bool:
    if "enum" in spec:
        return isinstance(value, str) and value in spec["enum"]
    kind = spec["type"]
    if isinstance(kind, list):
        kind = next(item for item in kind if item != "null")
    if kind == "string":
        return isinstance(value, str) and spec["minLength"] <= len(value) <= spec["maxLength"]
    if kind in {"integer", "number"}:
        return (
            isinstance(value, Real)
            and not isinstance(value, bool)
            and math.isfinite(value)
            and (kind != "integer" or value % 1 == 0)
            and spec["minimum"] <= value <= spec.get("maximum", math.inf)
        )
    raise ValueError(f"Unsupported model feature type: {kind}")


def _column(spec: dict[str, Any]) -> pa.Column:
    return pa.Column(
        checks=pa.Check(lambda value: _valid_value(value, spec), element_wise=True, name="contract_value"),
        nullable="null" in spec.get("type", ()),
    )


def validate_features(frame: pd.DataFrame, *, schema_hash: str) -> pd.DataFrame:
    contract = _load_contract(schema_hash)
    columns = {}
    for name in contract["x-model-feature-order"]:
        spec = contract["properties"][name]
        if "$ref" in spec:
            if spec["$ref"] != f"#/$defs/core/properties/{name}":
                raise ValueError(f"Unexpected property reference for {name}")
            spec = contract["$defs"]["core"]["properties"][name]
        columns[name] = _column(spec)
    schema = pa.DataFrameSchema(columns, strict=True, ordered=True, unique_column_names=True)
    return schema.validate(frame, lazy=True)
