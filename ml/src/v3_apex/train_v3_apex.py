"""Gate B training stages. All reads are development-only until the exclusive receipt."""

import gc
import hashlib
import itertools
import json
import sys
from time import perf_counter

import catboost as cb  # type: ignore[import-untyped]
import lightgbm as lgb
import numpy as np
import psutil
import torch
import xgboost as xgb
from sklearn.metrics import average_precision_score  # type: ignore[import-untyped]

from ml.src.v3_apex import tabm_model
from ml.src.v3_apex.calibrate_v3 import align
from ml.src.v3_apex.encoders_v3 import fit_encode
from ml.src.v3_apex.export_v3 import export, margins
from ml.src.v3_apex.features_v3 import APEX_COLUMNS, PACKS, WORK
from ml.src.v3_apex.prune_v3 import folds, realized, risk
from ml.src.v3_apex.runtime_bundle import branch, sigmoid
from ml.src.v3_apex.shootout import RESULT, data

LOCK = WORK / "validation_lock.json"
RECEIPT = WORK / "one_pass.receipt"
BUNDLE = WORK / "runtime_bundle"
KINDS = {
    "Tuned": "LGB",
    "PRAUC": "LGB",
    "HighReg": "LGB",
    "TimeDecay": "LGB",
    "SoftAmt": "LGB",
    "DepthWise": "XGB",
    "LossGuide": "XGB",
    "Oblivious": "CAT",
    "PLE": "PLE",
    "PBLD": "PBLD",
}
MAX_ROUNDS = 240
PATIENCE = 24
EPOCHS = 10


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, allow_nan=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def dataset():
    t, y, usd, x, m = data()
    names = PACKS[read(RESULT)["best"]]
    matrix = x[:, [APEX_COLUMNS.index(k) for k in names]].copy(order="C")
    return t, y, usd, matrix, names, m


def sweep_grid():
    grid: dict[str, list[dict]] = {
        "Tuned": [
            {
                "num_leaves": l,
                "min_child_samples": (40, 100, 200)[(i + j + 2 * k) % 3],
                "colsample_bytree": s,
                "reg_lambda": r,
            }
            for i, l in enumerate((24, 32, 48))
            for j, s in enumerate((0.5, 0.7))
            for k, r in enumerate((1.0, 10.0))
        ]
    }
    for name, growth in (("DepthWise", "depthwise"), ("LossGuide", "lossguide")):
        grid[name] = [
            {
                "grow_policy": growth,
                "max_depth": 6,
                "max_leaves": 32 if name == "LossGuide" else 0,
                "colsample_bytree": s,
                "reg_lambda": r,
            }
            for s, r in itertools.product((0.5, 0.7), (1.0, 10.0))
        ]
    return grid


def eligible(old, new, count, size):
    return (
        count <= 4
        and size <= 8000000
        and risk(old) - risk(new) >= 300
        and sum(a > b for a, b in zip(old, new, strict=True)) >= 3
    )


def median_iter(values):
    return int(np.median(values[-2:]))


def fresh(t, gap):
    start = np.searchsorted(t, t[len(t) * 9 // 10])
    return np.arange(np.searchsorted(t, t[start] - gap)), np.arange(start, len(t))


def clean():
    gc.collect()
    torch.cuda.empty_cache()
    ram = psutil.Process().memory_info()._asdict().get("peak_wset", 0)
    gpu = max(torch.cuda.max_memory_reserved(), torch.cuda.mem_get_info()[1] - torch.cuda.mem_get_info()[0])
    if ram >= 12e9 or gpu >= 6.5e9:
        raise MemoryError((ram, gpu))
    return [ram, gpu]


def fit(name, params, matrix, t, y, usd, tr, cal, fixed=None, ulb=False):
    kind = KINDS[name]
    x = branch(matrix, kind)
    rounds = fixed or MAX_ROUNDS
    if kind in ("PLE", "PBLD"):
        return tabm_model.train(x, y, tr, cal, kind, fixed or EPOCHS, fixed is not None, () if ulb else (14,))
    if kind == "XGB":
        options = {
            "objective": "binary:logistic",
            "eval_metric": "logloss",
            "device": "cuda",
            "tree_method": "hist",
            "seed": 42,
            "nthread": 4,
            "eta": 0.075,
            "base_score": 0.035,
            **params,
        }
        dm = xgb.DMatrix(x[tr], label=y[tr], nthread=4)
        watch = [] if fixed else [(xgb.DMatrix(x[cal], label=y[cal], nthread=4), "cal")]
        booster = xgb.train(
            options, dm, rounds, evals=watch, early_stopping_rounds=None if fixed else PATIENCE, verbose_eval=False
        )
        it = fixed or booster.best_iteration + 1
        return booster[:it], it
    if kind == "CAT":
        cat = cb.CatBoostClassifier(
            iterations=rounds,
            depth=6,
            learning_rate=0.075,
            random_seed=42,
            verbose=False,
            thread_count=4,
            allow_writing_files=False,
            loss_function="Logloss",
            grow_policy="SymmetricTree",
        )
        cat.fit(
            x[tr],
            y[tr],
            eval_set=None if fixed else (x[cal], y[cal]),
            early_stopping_rounds=None if fixed else PATIENCE,
        )
        return cat, int(cat.tree_count_)
    wt = None
    if name == "SoftAmt":
        wt = 1 + 0.2 * np.log1p(np.minimum(usd[tr], 2000.0))
    if name == "TimeDecay":
        wt = np.exp(-0.008 * (t[tr[-1]] - t[tr]) / 86400.0)
    args = {
        "objective": "binary",
        "metric": "average_precision" if name == "PRAUC" else "binary_logloss",
        "num_threads": 5,
        "verbosity": -1,
        "force_col_wise": True,
        "seed": 42,
        "deterministic": True,
        "max_depth": 7,
        "learning_rate": 0.075,
        **params,
    }
    if name == "HighReg":
        args.update(num_leaves=16, min_child_samples=350, reg_lambda=25.0, min_gain_to_split=0.3)
    train = lgb.Dataset(x[tr], label=y[tr], weight=wt)
    valid = [] if fixed else [lgb.Dataset(x[cal], label=y[cal], reference=train)]
    model = lgb.train(
        args, train, rounds, valid_sets=valid, callbacks=[] if fixed else [lgb.early_stopping(PATIENCE, verbose=False)]
    )
    return model, int(model.current_iteration())


def sweep():
    t, y, a, x, _, _ = dataset()
    grid = sweep_grid()
    board: dict[str, list[list[dict]]] = {k: [[] for _ in params] for k, params in grid.items()}
    for f, (tr, cal, check) in enumerate(list(folds(t))[2:], 3):
        _, mat = fit_encode(x, y, t, len(tr))
        for k, params in grid.items():
            for i, p in enumerate(params):
                model, it = fit(k, p, mat, t, y, a, tr, cal)
                z = margins(model, KINDS[k], branch(mat[check], KINDS[k]))
                loss = float(np.mean(np.logaddexp(0, z) - y[check] * z))
                board[k][i].append({"check_logloss": loss, "iteration": it})
                del model
                clean()
            print(f, k, flush=True)
    scores = {k: [risk([r["check_logloss"] for r in rows]) for rows in trials] for k, trials in board.items()}
    best = {k: grid[k][int(np.argmin(vals))] for k, vals in scores.items()}
    write(WORK / "sweep.json", {"scores": scores, "best": best, "trials": board, "grid": grid})
    print(best, flush=True)


def library():
    t, y, a, x, _, _ = dataset()
    best = read(WORK / "sweep.json")["best"]
    for f, (tr, cal, check) in enumerate(folds(t), 1):
        folder = WORK / f"F{f}"
        folder.mkdir(exist_ok=True)
        _, mat = fit_encode(x, y, t, len(tr))
        results = {}
        for k, kind in KINDS.items():
            start = perf_counter()
            model, it = fit(k, best.get(k, best["Tuned"]), mat, t, y, a, tr, cal)
            path = folder / (k + ".onnx")
            export(model, kind, mat if kind != "XGB" else branch(mat[:1], kind), path)
            cal_z = margins(model, kind, branch(mat[cal], kind))
            check_z = margins(model, kind, branch(mat[check], kind))
            slope, offset = align(cal_z, y[cal])
            p = sigmoid(slope * check_z + offset)
            loss = realized(p, y[check], a[check])
            np.savez(folder / (k + ".npz"), cal=cal_z, check=check_z)
            item = {
                "it": it,
                "alignment": [slope, offset],
                "loss": loss,
                "pr": float(average_precision_score(y[check], p)),
                "bytes": path.stat().st_size,
                "swa": getattr(model, "swa_epochs", []),
            }
            del model
            item["peak_bytes"] = clean()
            item["seconds"] = perf_counter() - start
            results[k] = item
            write(folder / "stats.json", results)
            print(f, k, it, round(loss, 2), item["bytes"], round(item["seconds"], 2), flush=True)


if __name__ == "__main__":
    if LOCK.exists() or RECEIPT.exists():
        raise FileExistsError("Validation frozen")
    if sys.argv[1] == "train":
        sweep()
        library()
