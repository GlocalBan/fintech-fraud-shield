"""Pure CPU inference. Input is the locked F_star order, using persisted category IDs."""

import json
from pathlib import Path

import numpy as np
import onnxruntime as ort  # type: ignore[import-untyped]


def sigmoid(z):
    return 1 / (1 + np.exp(-np.clip(np.asarray(z, dtype=float), -45, 45)))


def logit(p):
    p = np.clip(np.asarray(p, dtype=float), 1e-10, 1 - 1e-10)
    return np.log(p) - np.log1p(-p)


def calibrated(config, z, a):
    method = config["method"]
    if method == "Isotonic":
        return np.interp(z, config["x"], config["y"])
    b, *w = config["coef"]
    if method.startswith("Beta"):
        out = b - w[0] * np.logaddexp(0, -z) + w[1] * np.logaddexp(0, z)
    else:
        out = b + w[0] * z
    return sigmoid(out + config["tail"] * np.maximum(0, np.log(np.maximum(a, 1) / 500)))


def policy(p, a):
    if not np.all(np.isfinite(a) & (a >= 0) & np.isfinite(p) & (p >= 0) & (p <= 1)):
        raise ValueError("Invalid policy input")
    block = np.where(a > 100 / 15, 20 / (24 + 0.2 * a), 25 / (25 + a))
    return np.where(p >= block, "BLOCK", np.where((a > 100 / 15) & (p >= 5 / (1 + 0.8 * a)), "REVIEW", "APPROVE"))


def keys(x):
    return np.where(np.isfinite(x) & (x >= 0), x + 1, 0).astype(np.int32)


def prepare(table):
    if not table:
        return None
    return [(np.array(row["lookup"], dtype="f"), row["k"]) for row in table["rows"]]


def encode(x, table, arrays):
    if not table:
        return x
    cols: list = []
    group = table["prior"]
    for j, (lookup, k) in enumerate(arrays, 1):
        ids = keys(x[:, j])
        n, s = lookup[np.minimum(ids, len(lookup) - 1)].T
        base = group if j == 2 else table["prior"]
        te = (s + 20 * base) / (n + 20)
        if j == 1:
            product = np.where((n > 0) & (ids <= 5), ids, 0)
            group = te
        else:
            cols.extend((te, np.log((n + 1) / (table["n"] + k))))
    return np.column_stack([product, x[:, 0], x[:, 2:], *cols]).astype("f")


def branch(x, kind):
    if kind == "XGB":
        return np.column_stack([x[:, 0, None] == np.arange(1, 6), x[:, 1:]]).astype("f")
    return x


def blend(values, weights, mode):
    if mode == "logit":
        return sum(weights[k] * values[k] for k in weights)
    return logit(sum(weights[k] * sigmoid(values[k]) for k in weights))


def session(path):
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = opts.inter_op_num_threads = 1
    return ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])


class V3ApexInferenceBundle:
    def __init__(self, folder):
        folder = Path(folder)
        self.config = json.loads((folder / "bundle_config.json").read_text(encoding="utf-8"))
        self.lookup = prepare(self.config["table"])
        paths = {k: folder / (k + ".onnx") for k in self.config["weights"]}
        if not 1 <= len(paths) <= 4 or sum(p.stat().st_size for p in paths.values()) > 8000000:
            raise ValueError("ONNX budget")
        self.models = {k: session(p) for k, p in paths.items()}

    def predict(self, x, usd=None):
        x = np.atleast_2d(np.asarray(x, dtype="f"))
        cfg = self.config
        if x.shape[1] != len(cfg["columns"]):
            raise ValueError("Wrong feature width")
        a = np.asarray(x[:, 0] if usd is None else usd, dtype=float)
        mat = encode(x, cfg["table"], self.lookup)
        values = {}
        for k, model in self.models.items():
            z = model.run(None, {"x": branch(mat, cfg["kinds"][k])})[0].reshape(-1)
            scale, offset = cfg["alignment"][k]
            values[k] = scale * z.astype(float) + offset
        p = calibrated(cfg["calibrator"], blend(values, cfg["weights"], cfg["mode"]), a)
        return p, policy(p, a)
