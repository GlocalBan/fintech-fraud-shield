"""Budgeted selection using cached out-of-fold margins. No training-library imports in the bundle."""

import hashlib
import json
from pathlib import Path

import numpy as np

from ml.src.v3_apex.calibrate_v3 import METHODS, align, fit_map
from ml.src.v3_apex.encoders_v3 import fit_encode, fit_table
from ml.src.v3_apex.export_v3 import export, latency, margins
from ml.src.v3_apex.features_v3 import GAP, START, TABLE, WORK, N
from ml.src.v3_apex.prune_v3 import folds, realized, risk
from ml.src.v3_apex.runtime_bundle import V3ApexInferenceBundle, blend, branch, calibrated, policy, sigmoid
from ml.src.v3_apex.train_v3_apex import (
    BUNDLE,
    EPOCHS,
    KINDS,
    LOCK,
    MAX_ROUNDS,
    PATIENCE,
    RECEIPT,
    RESULT,
    clean,
    dataset,
    eligible,
    fit,
    fresh,
    median_iter,
    read,
    sha,
    write,
)


def outcomes(p, y, a):
    act = policy(p, a)
    return np.where(act == "BLOCK", 25 * (1 - y), np.where(act == "REVIEW", 5 + y * (0.2 * a - 1), y * a))


def slices(p, y, a):
    cost = outcomes(p, y, a)
    result = []
    for mask in (a < 50, (a >= 50) & (a < 100), (a >= 100) & (a < 500), a >= 500):
        pos = int(y[mask].sum())
        result.append(
            {
                "n": int(mask.sum()),
                "positives": pos,
                "predicted": float(p[mask].sum()),
                "bias": float(p[mask].sum() / pos) if pos else None,
                "loss": float(cost[mask].sum()),
            }
        )
    return result


def generate(oof, mode):
    weights: dict[str, float] = {}
    old: list = []
    trace = []
    for step in range(1, 21):
        options = []
        for k in oof[0]["check"]:
            w = {j: v * (step - 1) / step for j, v in weights.items()}
            w[k] = w.get(k, 0) + 1 / step
            size = max(sum(f["size"][j] for j in w) for f in oof)
            if len(w) > 4 or size > 8000000 or any(sum(f["ms"][j] for j in w) > 2.5 for f in oof):
                continue
            vals = [sigmoid(blend(f["check"], w, mode)) for f in oof]
            losses = [float(outcomes(p, f["y"], f["a"]).sum()) for p, f in zip(vals, oof, strict=True)]
            if weights and k not in weights and not eligible(old, losses, len(w), size):
                continue
            options.append((risk(losses), k, losses, size))
        if not options:
            raise ValueError("No feasible greedy step")
        score, winner, old, size = min(options)
        weights = {k: round(v * (step - 1)) / step for k, v in weights.items()}
        weights[winner] = weights.get(winner, 0) + 1 / step
        trace.append({"add": winner, "risk": score, "size": size, "losses": old})
    return {
        "mode": mode,
        "weights": {k: round(v, 2) for k, v in weights.items()},
        "trace": trace,
        "losses": old,
        "risk": risk(old),
    }


def compare(oof):
    mixes = [generate(oof, mode) for mode in ("logit", "prob")]
    options = []
    for mix in mixes:
        w, mode = mix["weights"], mix["mode"]
        for method in METHODS:
            predictions = []
            losses = []
            for f in oof:
                cal = fit_map(method, blend(f["cal"], w, mode), f["cy"], f["ca"])
                p = calibrated(cal, blend(f["check"], w, mode), f["a"])
                predictions.append(p)
                losses.append(realized(p, f["y"], f["a"]))
            pred = np.concatenate(predictions)
            y = np.concatenate([f["y"] for f in oof])
            a = np.concatenate([f["a"] for f in oof])
            fp = float((policy(pred, a)[y == 0] == "BLOCK").mean())
            options.append(
                {
                    "method": method,
                    "mode": mode,
                    "weights": w,
                    "risk": risk(losses),
                    "losses": losses,
                    "fp": fp,
                    "audit": slices(pred, y, a),
                }
            )
    chosen = min((v for v in options if v["fp"] <= 0.0075), key=lambda v: v["risk"])
    return {"mixes": mixes, "calibration": options, "chosen": chosen}


def proof(folder, config, x, usd, expected):
    write(folder / "bundle_config.json", config)
    bundle = V3ApexInferenceBundle(folder)
    p, actions = bundle.predict(x, usd)
    diff = float(np.max(np.abs(p - expected)))
    if not diff < 1e-5 or not np.array_equal(actions, policy(expected, usd)):
        raise ValueError(f"Runtime mismatch {diff}")
    return {
        "n": len(p),
        "parity": diff,
        "p95_ms": latency(bundle, x, usd),
        "bytes": sum((folder / (k + ".onnx")).stat().st_size for k in config["weights"]),
    }


def load_oof(t, y, a, x, names):
    rows = []
    board: dict[str, list] = {k: [] for k in KINDS}
    for i, (tr, cal, check) in enumerate(folds(t), 1):
        folder = WORK / f"F{i}"
        stats = read(folder / "stats.json")
        table = fit_table(x[tr], y[tr])
        f = {"y": y[check], "a": a[check], "cy": y[cal], "ca": a[cal], "check": {}, "cal": {}, "size": {}, "ms": {}}
        for k, r in stats.items():
            scale, bias = r["alignment"]
            with np.load(folder / (k + ".npz")) as raw:
                for s in ("cal", "check"):
                    f[s][k] = scale * raw[s] + bias
            config = {
                "columns": names,
                "table": table,
                "kinds": KINDS,
                "weights": {k: 1.0},
                "alignment": {k: r["alignment"]},
                "mode": "logit",
                "calibrator": {"method": "Platt", "coef": [0.0, 1.0], "tail": 0.0},
            }
            idx = np.linspace(0, len(check) - 1, 200, dtype=int)
            metrics = proof(folder, config, x[check[idx]], a[check[idx]], sigmoid(f["check"][k][idx]))
            f["size"][k] = metrics["bytes"]
            f["ms"][k] = metrics["p95_ms"]
            board[k].append({**r, **metrics})
        rows.append(f)
        print("Profiled", i, flush=True)
    return rows, board


def pooled(keys, first, splits, y, a, limit):
    vals = {}
    idx = np.concatenate([splits[i][-1] for i in (first - 1, first)])
    for k in keys:
        parts = []
        for f in (first, first + 1):
            with np.load(WORK / f"F{f}" / (k + ".npz")) as raw:
                parts.append(raw["check"])
        vals[k] = np.concatenate(parts)[idx < limit]
    # Purge the terminal embargo before the rehearsal just as at final refit.
    idx = idx[idx < limit]
    return vals, y[idx], a[idx]


def refit(ds, chosen, strategy, final):
    t, y, a, x, names, mapping = ds
    splits = list(folds(t))
    last = splits[-1][-1]
    n = len(t) if final else int(np.searchsorted(t, t[last[0]] - GAP))
    w, mode = chosen["weights"], chosen["mode"]
    best = read(WORK / "sweep.json")["best"]
    fixed: dict = {}
    if strategy == "A":
        tr, cal = fresh(t[:n], GAP)
        raw, cy, ca = {}, y[cal], a[cal]
    else:
        tr, cal = np.arange(n), np.array([], dtype=int)
        first = 4 if final else 3
        raw, cy, ca = pooled(w, first, splits, y, a, n)
        for k in w:
            fixed[k] = median_iter([read(WORK / f"F{i}" / "stats.json")[k]["it"] for i in (first, first + 1)])
    table, mat = fit_encode(x, y, t, len(tr))
    target = np.linspace(0, n - 1, 2000, dtype=int) if final else last
    if final:
        from ml.src.v3_apex.runtime_bundle import encode, prepare

        # Serving uses the final lookup, including when replaying training samples.
        inference = encode(x[target], table, prepare(table))
        BUNDLE.mkdir(exist_ok=True)
    else:
        inference = mat[target]
    z = {}
    params = {}
    iterations = {}
    swa = {}
    tree = max((k for k in w if KINDS[k] in ("LGB", "XGB", "CAT")), key=lambda name: w[name], default=None)
    for k in w:
        kind = KINDS[k]
        model, it = fit(k, best.get(k, best["Tuned"]), mat, t, y, a, tr, cal, fixed.get(k))
        iterations[k] = it
        if hasattr(model, "swa_epochs"):
            swa[k] = model.swa_epochs
        if strategy == "A":
            raw[k] = margins(model, kind, branch(mat[cal], kind))
        scale, bias = params[k] = align(raw[k], cy)
        raw[k] = scale * raw[k] + bias
        sample = branch(inference, kind)
        z[k] = scale * margins(model, kind, sample) + bias
        if final:
            export(model, kind, sample, BUNDLE / (k + ".onnx"))
            if k == tree:
                if kind == "LGB":
                    (WORK / "primary.txt").write_text(model.model_to_string(), encoding="utf-8")
                else:
                    model.save_model(str(WORK / ("primary." + {"CAT": "cbm", "XGB": "ubj"}[kind])))
        del model
        clean()
    calmap = fit_map(chosen["method"], blend(raw, w, mode), cy, ca)
    p = calibrated(calmap, blend(z, w, mode), a[target])
    info = {
        "strategy": strategy,
        "train": len(tr),
        "cal": len(cy),
        "iterations": iterations,
        "swa": swa,
        "calibrator": calmap,
        "alignment": params,
        "primary": tree,
    }
    if not final:
        return {**info, "loss": realized(p, y[target], a[target]), "audit": slices(p, y[target], a[target])}
    config = {
        **info,
        "table": table,
        "columns": names,
        "category_ids": mapping,
        "mode": mode,
        "weights": w,
        "kinds": {k: KINDS[k] for k in w},
    }
    evidence = proof(BUNDLE, config, x[target], a[target], p)
    if evidence["p95_ms"] > 2.5 or evidence["bytes"] > 8000000:
        raise ValueError("Serving limits exceeded")
    if {v.stem for v in BUNDLE.glob("*.onnx")} != set(w):
        raise ValueError("Unaccounted model")
    return {**info, "proof": evidence}


def digest(config):
    return hashlib.sha256(
        json.dumps(config, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    ).hexdigest()


def verify_lock(root):
    payload = read(root / "validation_lock.json")
    receipt = (root / "one_pass.receipt").read_text(encoding="utf-8")
    token = payload.pop("validation_lock_sha256")
    if digest(payload) != token or token != receipt or payload["start"] != START:
        raise ValueError("Inconsistent validation seal")
    for folder, section in ((root, "artifacts"), (Path(__file__).parent, "sources")):
        if any(sha(folder / file) != value for file, value in payload[section].items()):
            raise ValueError("Research inputs changed")
    return {**payload, "validation_lock_sha256": token}


def select():
    ds = dataset()
    rows, board = load_oof(*ds[:5])
    result = compare(rows)
    result["board"] = board
    write(WORK / "selection.json", result)
    print("Selected", result["chosen"], flush=True)


def lock():
    ds = dataset()
    result = read(WORK / "selection.json")
    chosen = result["chosen"]
    trials = [refit(ds, chosen, s, False) for s in ("A", "B")]
    winner = min(trials, key=lambda r: r["loss"])
    print("Refit", [(r["strategy"], r["loss"]) for r in trials], flush=True)
    final = refit(ds, chosen, winner["strategy"], True)
    inputs = [
        TABLE,
        RESULT,
        WORK / "sweep.json",
        WORK / "selection.json",
        WORK / "fx.npy",
        *WORK.glob("primary.*"),
        *BUNDLE.iterdir(),
    ]
    payload = {
        "selection": result,
        "shootout": read(RESULT),
        "sweep": read(WORK / "sweep.json"),
        "refit": trials,
        "final": final,
        "prefix": N,
        "start": START,
        "gap": GAP,
        "seed": 42,
        "max_rounds": MAX_ROUNDS,
        "patience": PATIENCE,
        "epochs": EPOCHS,
        "folds": read(WORK / "gate_a_pruning.json")["folds"],
        "feature_order": ds[4],
        "settings": {
            "feature_selection": {"min_delta": 500, "wins": 4, "17F": ["is_foreign_fx_amt", "amt_cents_int"]},
            "greedy": {
                "steps": 20,
                "min_delta": 300,
                "wins": 3,
                "max_fp": 0.0075,
                "limit": 4,
                "bytes": 8000000,
                "p95_ms": 2.5,
            },
            "tail": {"positive_min": 50, "threshold": 500, "alpha": 10.0, "max_abs": 0.35},
            "trees": {
                "max_depth_lgb": 7,
                "high_reg": [16, 350, 25.0, 0.3],
                "soft_amt": [0.2, 2000.0],
                "decay": 0.008,
                "cat_depth": 6,
                "xgb_base_score": 0.035,
            },
            "encoder": {"prior": 0.03, "blocks": 12, "m": 20},
            "refit": {"fresh_fraction": 0.1, "recent_folds": 2, "rule": "lowest F5 loss", "embargo": GAP},
            "promotion": {"loss": 242039.768, "sequential": "PROMOTE_READY", "wins": 3, "pr_auc": 0.201642},
            "time_windows": 4,
            "neural": {
                "heads": 32,
                "hidden": 128,
                "blocks": 3,
                "batch": 4096,
                "optimizer": "AdamW",
                "lr": 0.002,
                "betas": [0.9, 0.95],
                "swa": 3,
            },
            "lr": 0.075,
            "te_strength": 20,
            "blocks": 12,
            "policy": "1.1",
            "bootstrap": [1000, 2000],
            "shap": 5000,
            "ulb": ["Tuned", "DepthWise", "LossGuide", "PLE"],
        },
        "sources": {p.name: sha(p) for p in Path(__file__).parent.glob("*.py") if p.name != "evaluate_v3_apex.py"},
        "artifacts": {p.relative_to(WORK).as_posix(): sha(p) for p in inputs},
    }
    token = digest(payload)
    with LOCK.open("x", encoding="utf-8") as out:
        json.dump({**payload, "validation_lock_sha256": token}, out, allow_nan=False, indent=2)
    with RECEIPT.open("x", encoding="utf-8") as out:
        out.write(token)
    print(final["proof"], token, flush=True)


if __name__ == "__main__":
    import sys

    if LOCK.exists() or RECEIPT.exists():
        raise FileExistsError("Validation frozen")
    {"select": select, "lock": lock}[sys.argv[1]]()
