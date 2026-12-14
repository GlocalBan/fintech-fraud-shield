"""Load the same checked feature definitions in the ML and serving environments."""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]
SCHEMA_HASH = "fdfdcf2da1e46c3a32ef5762c24fd35a9447d74ea89a1a6c7ca845f91d522f07"
MICROS = 1_000_000


@dataclass(frozen=True)
class FeatureSpec:
    contract: dict[str, Any]
    hour: int
    day: int
    week: int
    std_floor: float

    @property
    def model_columns(self) -> tuple[str, ...]:
        return tuple(field["name"] for field in self.contract["x-velocity"]["features"])


def load_feature_spec(schema_hash: str = SCHEMA_HASH) -> FeatureSpec:
    path = ROOT / "contracts/feature-contract.json"
    contract = json.loads(path.read_text(encoding="utf-8"))
    declared = contract.pop("schema_hash")
    canonical = json.dumps(contract, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)
    computed = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    config = yaml.safe_load((ROOT / "ml/configs/features.yaml").read_text(encoding="utf-8"))
    if not schema_hash == computed == declared == config["schema_hash"] == SCHEMA_HASH:
        raise ValueError("Feature schema_hash mismatch")
    velocity = contract["x-velocity"]
    windows = config["windows"]
    hour, day, week = (windows[key]["seconds"] for key in ("1h", "24h", "7d"))
    if (
        config["window_bounds"] != velocity["window"]
        or config["time_basis"] != velocity["time_basis"]
        or {k for k, window in windows.items() if window["scope"] == "model"} != {"1h", "24h"}
        or (hour, day, week) != (3600, 86400, 604800)
        or {hour, day} != {feature["window_seconds"] for feature in velocity["features"]}
        or any(config["cold_start"][key] != velocity[key] for key in ("empty_value", "missing_entity_value"))
        or config["history"]["stddev"] != "population"
        or config["history"]["std_floor_usd"] != 1e-9
        or config["history"]["no_prior_seconds"] != -1
    ):
        raise ValueError("Feature config differs from the velocity contract")
    return FeatureSpec(contract, hour, day, week, config["history"]["std_floor_usd"])
