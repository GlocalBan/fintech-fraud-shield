"""Export scalar raw margins to retain calibrated probability precision."""

import json
import math
from time import perf_counter
from typing import Any

import lightgbm as lgb
import numpy as np
import onnx
import torch
import xgboost as xgb
from onnx import helper as h

from ml.src.v3_apex.encoders_v3 import fit_encode
from ml.src.v3_apex.runtime_bundle import V3ApexInferenceBundle, branch, policy, session, sigmoid
from ml.src.v3_apex.tabm_model import Mini


def tree_graph(model, kind, n, path):
    attrs: dict[str, Any] = {
        k: []
        for k in [
            "nodes_treeids",
            "nodes_nodeids",
            "nodes_featureids",
            "nodes_modes",
            "nodes_values",
            "nodes_truenodeids",
            "nodes_falsenodeids",
            "nodes_missing_value_tracks_true",
            "target_treeids",
            "target_nodeids",
            "target_ids",
            "target_weights",
        ]
    }
    base = 0.0

    def node(t, i, j=0, mode="LEAF", val=0.0, yes=0, no=0, missing=False, leaf=None):
        for key, value in zip(attrs, (t, i, j, mode, val, yes, no, int(missing)), strict=False):
            attrs[key].append(value)
        if leaf is not None:
            for key, value in zip(list(attrs)[8:], (t, i, 0, float(leaf)), strict=True):
                attrs[key].append(value)

    if kind == "LGB":
        for t, tree in enumerate(model.dump_model()["tree_info"]):
            stack = [(0, tree["tree_structure"])]
            cursor = 1
            while stack:
                i, s = stack.pop()
                if "leaf_value" in s:
                    node(t, i, leaf=s["leaf_value"])
                    continue
                threshold = s["threshold"]
                # LGB uses +/-1e300 sentinels for missing-only splits.
                limit = float(np.finfo(np.float32).max)
                v = np.float32(max(-limit, min(limit, threshold)))
                if threshold < -limit:
                    v = np.float32(-np.inf)
                elif float(v) > threshold:
                    v = np.nextafter(v, np.float32(-np.inf))
                missing = s["default_left"] if s["missing_type"] == "NaN" else threshold >= 0
                node(t, i, s["split_feature"], "BRANCH_LEQ", float(v), cursor, cursor + 1, missing)
                stack.extend([(cursor, s["left_child"]), (cursor + 1, s["right_child"])])
                cursor += 2
    elif kind == "XGB":
        p = float(json.loads(model.save_config())["learner"]["learner_model_param"]["base_score"].strip("[]"))
        base = math.log(p / (1 - p))
        for t, dump in enumerate(model.get_dump(dump_format="json")):
            pending = [json.loads(dump)]
            while pending:
                s = pending.pop()
                i = s["nodeid"]
                if "leaf" in s:
                    node(t, i, leaf=s["leaf"])
                else:
                    node(
                        t,
                        i,
                        int(s["split"][1:]),
                        "BRANCH_LT",
                        s["split_condition"],
                        s["yes"],
                        s["no"],
                        s["missing"] == s["yes"],
                    )
                    pending.extend(s["children"])
    else:
        temp = path.with_suffix(".cat.json")
        model.save_model(str(temp), format="json")
        raw = json.loads(temp.read_text(encoding="utf-8"))
        temp.unlink()
        scale, bias = raw["scale_and_bias"]
        base = bias[0]
        for t, tree in enumerate(raw["oblivious_trees"]):
            splits = tree["splits"] or []
            for level, s in enumerate(reversed(splits)):
                for i in range(2**level - 1, 2 ** (level + 1) - 1):
                    node(t, i, s["float_feature_index"], "BRANCH_GT", s["border"], 2 * i + 2, 2 * i + 1)
            for j, v in enumerate(tree["leaf_values"]):
                node(t, 2 ** len(splits) - 1 + j, leaf=v * scale)
    tree_op = h.make_node(
        "TreeEnsembleRegressor", ["x"], ["z"], domain="ai.onnx.ml", n_targets=1, base_values=[float(base)], **attrs
    )
    graph = h.make_graph(
        [tree_op], kind, [h.make_tensor_value_info("x", 1, [None, n])], [h.make_tensor_value_info("z", 1, [None, 1])]
    )
    proto = h.make_model(graph, opset_imports=[h.make_opsetid("", 17), h.make_opsetid("ai.onnx.ml", 3)], ir_version=9)
    onnx.checker.check_model(proto)
    onnx.save(proto, str(path))


def margins(model, kind, x):
    if kind == "XGB":
        return model.predict(xgb.DMatrix(x, nthread=4), output_margin=True).astype(float)
    if kind == "LGB":
        return np.asarray(model.predict(x, raw_score=True, num_threads=4), dtype=float)
    if kind == "CAT":
        return model.predict(x, prediction_type="RawFormulaVal", thread_count=4)
    with torch.no_grad():
        dev = next(model.parameters()).device
        return np.concatenate(
            [model(batch).mean(1).cpu().numpy() for batch in torch.as_tensor(x, device=dev).split(512)]
        ).astype(float)


def export(model, kind, x, path):
    if kind in ("PLE", "PBLD"):
        model.export(path, x.shape[1])
    else:
        tree_graph(model, kind, x.shape[1], path)


def latency(bundle, x, usd):
    for _ in range(12):
        bundle.predict(x[:1], usd[:1])
    samples = []
    for i in range(len(x)):
        start = perf_counter()
        bundle.predict(x[i : i + 1], usd[i : i + 1])
        samples.append((perf_counter() - start) * 1000)
    return float(np.percentile(samples, 95))


def smoke(folder):
    torch.set_num_threads(2)
    torch.manual_seed(42)
    start = perf_counter()
    x = np.random.default_rng(42).normal(size=(1200, 18)).astype("f")
    x[:, 0] = np.abs(x[:, 0]) * 200
    x[:, 1:5] = np.arange(len(x))[:, None] % 5
    x[:, 14] = 0
    x[:, 6] = 1
    x[::3, 7] = np.nan
    y = (np.arange(len(x)) % 3 == 0).astype(int)
    table, mat = fit_encode(x, y, np.arange(len(y)), 1000)
    kinds = {k: k for k in ("LGB", "XGB", "PLE", "PBLD")}
    config = {
        "columns": list(range(18)),
        "table": table,
        "kinds": kinds,
        "weights": dict.fromkeys(kinds, 0.25),
        "alignment": {k: [0.9, 0.1] for k in kinds},
        "mode": "logit",
        "calibrator": {"method": "Platt", "coef": [0.1, 0.8], "tail": 0},
    }
    (folder / "bundle_config.json").write_text(json.dumps(config), encoding="utf-8")
    errors = {}
    sizes = {}
    native = np.zeros(200)
    model: Any
    for kind in kinds:
        rows = branch(mat, kind)
        val = rows[1000:]
        if kind == "LGB":
            model = lgb.train(
                {"objective": "binary", "num_threads": 2, "verbosity": -1}, lgb.Dataset(rows[:1000], label=y[:1000]), 4
            )
        elif kind == "XGB":
            model = xgb.train(
                {"objective": "binary:logistic", "nthread": 2, "max_depth": 3},
                xgb.DMatrix(rows[:1000], label=y[:1000], nthread=2),
                4,
            )
        else:
            model = Mini(rows[:1000], y[:1000], kind).eval()
            assert model.scale.shape == (32, 128) and model.width.min() >= 1e-6
        path = folder / (kind + ".onnx")
        export(model, kind, rows, path)
        pred = margins(model, kind, val)
        onnx_pred = session(path).run(None, {"x": val})[0].ravel()
        assert np.isfinite(onnx_pred).all()
        errors[kind] = float(abs(onnx_pred - pred).max())
        sizes[kind] = path.stat().st_size
        native += (0.9 * pred + 0.1) * 0.25
    bundle = V3ApexInferenceBundle(folder)
    check = x[1000:]
    p, actions = bundle.predict(check)
    expected = sigmoid(0.1 + 0.8 * native)
    errors["bundle"] = float(abs(p - expected).max())
    np.testing.assert_array_equal(actions, policy(expected, check[:, 0].astype(float)))
    return {
        "rows": len(p),
        "errors": errors,
        "heads": 32,
        "onnx_bytes": sum(sizes.values()),
        "neural_bytes": max(sizes["PLE"], sizes["PBLD"]),
        "p95_ms": latency(bundle, check, check[:, 0]),
        "seconds": perf_counter() - start,
    }
