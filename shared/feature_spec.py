"""Load the same checked feature definitions in the ML and serving environments."""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]
SCHEMA_HASH = "0c1e2c5e9cd8a7caaf26f028f2bf419019f3debbd9c3c4f86b87273d243ea140"
MICROS = 1_000_000
EDGE_CAP = 500


def email_key(domain: str | None, address: int | None) -> str:
    clean = (domain or "").strip(" ")
    return f"{clean.lower()}|{address}" if clean and clean.isascii() and address is not None else ""


@dataclass(frozen=True)
class FeatureSpec:
    contract: dict[str, Any]
    hour: int
    day: int
    week: int
    std_floor: float

    def resolve(self, name: str) -> str:
        return self.contract["x-aliases"].get(name, name)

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
        contract["x-entity-graph"]["cap"] != EDGE_CAP
        or config["window_bounds"] != velocity["window"]
        or config["time_basis"] != velocity["time_basis"]
        or {k for k, window in windows.items() if window["scope"] == "model"} != {"1h", "24h", "7d"}
        or (hour, day, week) != (3600, 86400, 604800)
        or {hour, day, week} != {feature["window_seconds"] for feature in velocity["features"]}
        or any(config["cold_start"][key] != velocity[key] for key in ("empty_value", "missing_entity_value"))
        or config["history"]["stddev"] != "population"
        or config["history"]["std_floor_usd"] != 1e-9
        or config["history"]["no_prior_seconds"] != -1
    ):
        raise ValueError("Feature config differs from the velocity contract")
    return FeatureSpec(contract, hour, day, week, config["history"]["std_floor_usd"])
