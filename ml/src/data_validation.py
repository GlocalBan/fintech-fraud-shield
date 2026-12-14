"""Validate a full ordered model vector against the frozen feature contract."""

import math
from numbers import Real
from typing import Any

import pandas as pd
import pandera.pandas as pa

from shared.feature_spec import load_feature_spec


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
    contract = load_feature_spec(schema_hash).contract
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
