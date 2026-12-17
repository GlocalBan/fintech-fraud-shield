"""ULB recipe transfer. A constant product slot carries no entity information."""

import numpy as np

from ml.src import evaluate_policy_v1_1 as base
from ml.src.v3_apex.calibrate_v3 import align, fit_map
from ml.src.v3_apex.evaluate_v3_apex import describe
from ml.src.v3_apex.export_v3 import export, margins, session
from ml.src.v3_apex.features_v3 import WORK
from ml.src.v3_apex.runtime_bundle import blend, branch, calibrated
from ml.src.v3_apex.select_v3 import compare, verify_lock
from ml.src.v3_apex.train_v3_apex import KINDS, clean, fit, median_iter, write


def ulb_folds(t):
    gap = base.CONFIG["embargo_sec"]["ulb"]
    cuts = np.searchsorted(t, t[len(t) * np.arange(52, 100, 8) // 100]).tolist() + [len(t)]
    for lo, mid, end in zip(cuts[:-2], cuts[1:-1], cuts[2:], strict=True):
        tr = np.arange(np.searchsorted(t, t[lo] - gap))
        cal = np.arange(lo, np.searchsorted(t, t[mid] - gap))
        check = np.arange(mid, end)
        if not (t[tr[-1]] + gap < t[lo] and t[cal[-1]] + gap < t[mid] and t[check[-1]] + gap < base.BOUNDS["ulb"][-1]):
            raise ValueError("ULB embargo")
        yield tr, cal, check


def transfer():
    lock = verify_lock(WORK)
    best = lock["sweep"]["best"]
    names = lock["settings"]["ulb"]
    folder = WORK / "ulb"
    folder.mkdir(exist_ok=True)
    if (folder / "used").exists():
        raise FileExistsError("ULB already scored")
    features, y, a, t, *_ = base.partition("ulb", holdout=False)
    n = int(np.searchsorted(t, base.BOUNDS["ulb"][3], side="right"))
    x = np.column_stack([np.zeros(n, dtype="f"), features[:n]])
    y, a, t = y[:n], a[:n], t[:n]
    oof = []
    for i, (tr, cal, check) in enumerate(ulb_folds(t), 1):
        row = {
            "cy": y[cal],
            "ca": a[cal],
            "y": y[check],
            "a": a[check],
            "cal": {},
            "check": {},
            "raw": {},
            "size": {},
            "ms": {},
            "it": {},
        }
        for k in names:
            model, it = fit(k, best.get(k, {}), x, t, y, a, tr, cal, ulb=True)
            kind = KINDS[k]
            train_cal = branch(x[cal], kind)
            check_mat = branch(x[check], kind)
            path = folder / (k + ".onnx")
            export(model, kind, train_cal, path)
            raw = margins(model, kind, train_cal)
            u, b = align(raw, y[cal])
            row["raw"][k] = margins(model, kind, check_mat)
            row["check"][k] = u * row["raw"][k] + b
            row["cal"][k] = u * raw + b
            row["size"][k] = path.stat().st_size
            row["it"][k] = it
            row["ms"][k] = profile(path, check_mat)
            del model
            clean()
        oof.append(row)
        print("ULB fold", i, row["it"], flush=True)
    result = compare(oof)
    choice = result["chosen"]
    selected = choice["weights"]
    z = {}
    params = {}
    for k in selected:
        count = median_iter([f["it"][k] for f in oof])
        raw = np.concatenate([f["raw"][k] for f in oof[-2:]])
        slope, bias = align(raw, np.concatenate([f["y"] for f in oof[-2:]]))
        z[k] = slope * raw + bias
        params[k] = {"count": count, "alignment": [slope, bias]}
        model, _ = fit(k, best.get(k, {}), x, t, y, a, np.arange(n), np.array([], dtype=int), count, ulb=True)
        export(model, KINDS[k], branch(x[:1], KINDS[k]), folder / (k + ".onnx"))
        del model
        clean()
    yy, aa = [np.concatenate([f[key] for f in oof[-2:]]) for key in ("y", "a")]
    reg = fit_map(choice["method"], blend(z, selected, choice["mode"]), yy, aa)
    write(folder / "selection.json", {"validation": result, "refit": params, "calibration": reg})
    with (folder / "used").open("x", encoding="utf-8") as out:
        out.write(lock["validation_lock_sha256"])
    features, labels, usd, _, *_ = base.partition("ulb", holdout=True)
    assert len(labels) == 42724
    data = np.column_stack([np.zeros(len(labels), dtype="f"), features])
    test = {}
    for k in selected:
        u, b = params[k]["alignment"]
        test[k] = (
            u * session(folder / (k + ".onnx")).run(None, {"x": branch(data, KINDS[k])})[0].ravel().astype(float) + b
        )
    p = calibrated(reg, blend(test, selected, choice["mode"]), usd)
    metrics = describe(labels, p, usd, None)
    write(folder / "metrics.json", metrics)
    print(selected, choice["method"], metrics["ap"], metrics["loss"], flush=True)


def profile(path, x):
    from time import perf_counter

    model = session(path)
    times = []
    for row in x[:200]:
        start = perf_counter()
        model.run(None, {"x": row[None]})
        times.append((perf_counter() - start) * 1000)
    return float(np.percentile(times, 95))


if __name__ == "__main__":
    transfer()
