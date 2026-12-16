"""Bind the drift baseline to the exact bytes and units produced by training."""

import hashlib
import io
import json
from pathlib import Path

import numpy as np

from shared.feature_spec import SCHEMA_HASH, load_feature_spec


def manifest(data: bytes):
    return {
        "schema_hash": SCHEMA_HASH,
        "feature_order": load_feature_spec().contract["x-model-feature-order"],
        "monetary_unit": "USD",
        "dtype": "float64",
        "sha256": hashlib.sha256(data).hexdigest(),
    }


def validate(matrix):
    if (
        matrix.ndim != 2
        or not len(matrix)
        or matrix.shape[1] != len(load_feature_spec().contract["x-model-feature-order"])
        or matrix.dtype != np.float64
        or not np.isfinite(matrix).all()
    ):
        raise ValueError("Invalid drift reference matrix")


def write_reference(directory: Path, samples):
    values = np.asarray(samples, dtype=np.float64)
    validate(values)
    directory.mkdir(exist_ok=True, parents=True)
    path = directory / "serving_samples.npz"
    np.savez(path, test=values)
    metadata = manifest(path.read_bytes())
    (directory / "reference_manifest.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")


def load_reference(directory: Path):
    data = (directory / "serving_samples.npz").read_bytes()
    expected = manifest(data)
    stored = json.loads((directory / "reference_manifest.json").read_text(encoding="utf-8"))
    if stored != expected:
        raise ValueError("Drift reference manifest or checksum mismatch")
    with np.load(io.BytesIO(data), allow_pickle=False) as samples:
        matrix = samples["test"]
    validate(matrix)
    return matrix
