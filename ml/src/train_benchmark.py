"""Run from the project root with python -m ml.src.train_benchmark."""

import gc
import itertools
import json
import tempfile
import urllib.request
from pathlib import Path
from time import time

import duckdb
import joblib  # type: ignore[import-untyped]
import numpy as np
import psutil
import yaml
from sklearn.linear_model import LogisticRegression  # type: ignore[import-untyped]
from sklearn.metrics import average_precision_score, roc_curve  # type: ignore[import-untyped]
from sklearn.preprocessing import StandardScaler  # type: ignore[import-untyped]

from ml.src.calibrate_and_policy import calibrate, cost, optimize, reliability
from ml.src.offline_feature_store import compute_parquet
from ml.src.reference import write_reference
from shared.feature_spec import ROOT, load_feature_spec

ML = ROOT / "ml"
DATA = ML / "data/processed"
RAW = ML / "data/raw"
CONFIG = yaml.safe_load((ML / "configs/train_config.yaml").read_text(encoding="utf-8"))
SEED = CONFIG["seed"]


def feature_order():
    order = CONFIG["MODEL_FEATURE_ORDER"]
    if order != load_feature_spec(CONFIG["schema_hash"]).contract["x-model-feature-order"]:
        raise ValueError("Serving feature order mismatch")
    return order


def build_dataset():
    order = feature_order()
    DATA.mkdir(parents=True, exist_ok=True)
    target = DATA / "ieee_cis_features_v2.parquet"
    transactions = RAW / "ieee-cis/train_transaction.csv"
    identity = RAW / "ieee-cis/train_identity.csv"
    if target.exists() and target.stat().st_mtime > max(
        p.stat().st_mtime
        for p in (
            transactions,
            identity,
            ML / "src/offline_feature_store.py",
            ML / "configs/features.yaml",
            ML / "configs/train_config.yaml",
        )
    ):
        return target
    # Keep DuckDB spill and the atomic output staging area on the workspace drive.
    with (
        tempfile.TemporaryDirectory(dir=DATA) as tmp,
        duckdb.connect(config={"threads": 2, "memory_limit": "1GB", "temp_directory": tmp}) as db,
    ):
        base, history = (Path(tmp) / p for p in ("base.parquet", "history.parquet"))
        db.execute("SET preserve_insertion_order=false")
        db.sql(
            """
            SELECT t.TransactionID::VARCHAR AS external_tx_id, TransactionDT AS tx_ts,
                   isFraud AS label, TransactionAmt::DECIMAL(9,2) AS amount,
                   ProductCD, card1, addr1::BIGINT AS addr1, P_emaildomain,
                   'card_' || card1 || '_addr_' || coalesce(addr1::BIGINT::VARCHAR,'missing') AS card_uid,
                   sha256(nullif(DeviceInfo,'')) AS device_id
            FROM read_csv(?,encoding='utf-8',types={'TransactionAmt':'DECIMAL(12,4)'}) t
            LEFT JOIN read_csv(?,encoding='utf-8') i USING(TransactionID)
        """,
            params=[str(transactions), str(identity)],
        ).write_parquet(str(base))
        compute_parquet(base, history)
        db.read_parquet(str(base)).create_view("base")
        db.read_parquet(str(history)).create_view("history")
        cols = ", ".join(order[1:])
        result = Path(tmp) / "features.parquet"
        db.sql(f"""SELECT tx_ts, label, amount AS TransactionAmt, {cols}
          FROM base JOIN history USING(external_tx_id) ORDER BY tx_ts, external_tx_id""").write_parquet(str(result))
        result.replace(target)
    return target


def check_split(dataset, ts, y, parts):
    gap = CONFIG["embargo_sec"][dataset]
    if np.any(np.diff(ts) < 0) or not np.isfinite(ts).all() or not np.isin(y, [0, 1]).all():
        raise ValueError("Invalid chronological input")
    for p in parts:
        if len(np.unique(y[p])) != 2:
            raise ValueError("Every split needs fraud and legitimate observations")
    for a, b in itertools.pairwise(parts):
        if ts[a].max() + gap > ts[b].min():
            raise ValueError("Embargo violation")


def split_indices(dataset, ts, y):
    gap = CONFIG["embargo_sec"][dataset]
    first, second = ts[int(0.7 * len(ts))], ts[int(0.85 * len(ts))]
    parts = tuple(
        np.flatnonzero(mask) for mask in (ts < first - gap, (ts >= first) & (ts < second - gap), ts >= second)
    )
    check_split(dataset, ts, y, parts)
    return parts


def encode(frame, train):
    x = frame[feature_order()].copy()
    mapping = {}
    for key in ("ProductCD", "P_emaildomain"):
        values = sorted(x[key].iloc[train].dropna().unique())
        mapping[key] = {s: i for i, s in enumerate(values)}
        x[key] = x[key].map(mapping[key])
    x = x.fillna({"addr1": -1, "ProductCD": -1, "P_emaildomain": -1})
    matrix = x.to_numpy(dtype=np.float32)
    if not np.isfinite(matrix).all():
        raise ValueError("Invalid model input")
    return matrix, mapping


def load_dataset(dataset):
    with duckdb.connect(config={"threads": 2, "memory_limit": "1GB"}) as db:
        if dataset == "ieee-cis":
            frame = db.read_parquet(str(build_dataset())).df()
            ts, y = frame.tx_ts.to_numpy(), frame.label.to_numpy(dtype=int)
            parts = split_indices(dataset, ts, y)
            x, mapping = encode(frame, parts[0])
            amount = frame.TransactionAmt.to_numpy(dtype=float)
        else:
            frame = db.sql(
                """SELECT * FROM read_csv(?,encoding='utf-8') ORDER BY Time""", params=[str(RAW / "ulb/creditcard.csv")]
            ).df()
            ts, y = frame.Time.to_numpy(), frame.Class.to_numpy(dtype=int)
            parts = split_indices(dataset, ts, y)
            x = frame.drop(columns=["Time", "Class"]).to_numpy(dtype=np.float32)
            amount = frame.Amount.to_numpy(dtype=float)
            mapping = {}
        return x, y, amount, ts, parts, mapping


def anomaly(x, train, y):
    import torch
    from torch import nn

    torch.manual_seed(SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    normal = train[y[train] == 0]
    scaled = StandardScaler().fit(x[normal]).transform(x)
    inputs = torch.tensor(scaled, device=device)
    net = nn.Sequential(
        nn.Linear(x.shape[1], 8),
        nn.ReLU(),
        nn.Linear(8, 4),
        nn.ReLU(),
        nn.Linear(4, 8),
        nn.ReLU(),
        nn.Linear(8, x.shape[1]),
    ).to(device)
    optimizer = torch.optim.Adam(net.parameters(), lr=0.005)
    clean = inputs[normal]
    for _ in range(6):
        for batch in clean.split(2048):
            optimizer.zero_grad()
            nn.functional.mse_loss(net(batch), batch).backward()
            optimizer.step()
    with torch.no_grad():
        error = (net(inputs) - inputs).square().mean(1).cpu().numpy()
    return np.column_stack([x, error]), device


def fit_arm(
    arm, x, y, train, *, cpu_only=False, monotone=None, max_delta_step=None, sample_weight=None, unweighted=False
):
    from lightgbm import LGBMClassifier

    backend = "CPU"
    weight = 1.0 if unweighted else (y[train] == 0).sum() / y[train].sum()
    if arm == "Logistic":
        from sklearn.pipeline import make_pipeline  # type: ignore[import-untyped]

        model = make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=500))
    elif arm == "XGBoost":
        import xgboost as xgb

        cuda = False
        if not cpu_only:
            import torch

            cuda = torch.cuda.is_available() and bool(xgb.build_info().get("USE_CUDA"))
        model = xgb.XGBClassifier(
            n_estimators=160,
            learning_rate=0.08,
            max_depth=6,
            scale_pos_weight=weight,
            device="cuda" if cuda else "cpu",
            tree_method="hist",
            random_state=SEED,
            n_jobs=4,
            base_score=0.5,
        )
    elif arm == "CatBoost":
        from catboost import CatBoostClassifier  # type: ignore[import-untyped]
        from catboost.utils import get_gpu_device_count  # type: ignore[import-untyped]

        task = "GPU" if get_gpu_device_count() else "CPU"
        model = CatBoostClassifier(
            iterations=160,
            depth=6,
            learning_rate=0.08,
            scale_pos_weight=weight,
            random_seed=SEED,
            task_type=task,
            allow_writing_files=False,
            verbose=False,
            thread_count=4,
        )
        backend = task
    else:
        if arm == "AE-LightGBM":
            x, device = anomaly(x, train, y)
            backend = "AE " + device + " + CPU"
        if arm == "SMOTE-LightGBM":
            from imblearn.combine import SMOTETomek  # type: ignore[import-untyped]

            train = train[-CONFIG["smote_cap"] :]
            sampler = SMOTETomek(random_state=SEED, n_jobs=4)
            tx, ty = sampler.fit_resample(x[train], y[train])
            weight = 1.0
        model = LGBMClassifier(
            n_estimators=160,
            num_leaves=31,
            learning_rate=0.08,
            scale_pos_weight=weight,
            n_jobs=4,
            random_state=SEED,
            verbosity=-1,
        )
    if arm != "SMOTE-LightGBM":
        tx, ty = x[train], y[train]
    if max_delta_step is not None:
        model.set_params(max_delta_step=max_delta_step)
    if monotone is not None:
        if arm not in ("LightGBM", "XGBoost") or len(monotone) != tx.shape[1]:
            raise ValueError("Monotone constraints require a matching tree feature vector")
        model.set_params(monotone_constraints=tuple(monotone) if arm == "XGBoost" else list(monotone))
    if sample_weight is not None:
        if arm not in ("LightGBM", "XGBoost") or len(sample_weight) != len(train):
            raise ValueError("Expected one training weight per tree input")
        model.fit(tx, ty, sample_weight=sample_weight)
    else:
        model.fit(tx, ty)
    if arm == "XGBoost":
        backend = json.loads(model.get_booster().save_config())["learner"]["generic_param"]["device"]
        model.set_params(device="cpu")
    return model, x, backend, len(train), len(ty)


def evaluate(y, amount, ts, raw, p, r, b):
    fpr, tpr, _ = roc_curve(y, raw, drop_intermediate=False)
    brier, ece = reliability(y, p)
    losses = cost(y, p, amount, r, b)
    base = cost(y, raw, amount, 0.5, 0.5).sum()
    raw_brier, raw_ece = reliability(y, raw)
    weeks = (ts - ts.min()) // 604800
    weekly = []
    for w in np.unique(weeks):
        take = weeks == w
        weekly.append(
            {
                "week": int(w),
                "rows": int(take.sum()),
                "fraud": int(y[take].sum()),
                "pr_auc": float(average_precision_score(y[take], raw[take])) if y[take].sum() else None,
            }
        )
    metrics = {
        "pr_auc": float(average_precision_score(y, raw)),
        "recall_005": float(tpr[fpr <= 0.005].max()),
        "recall_01": float(tpr[fpr <= 0.01].max()),
        "brier": brier,
        "ece": ece,
        "loss": float(losses.sum()),
        "loss_05": float(base),
        "raw_brier": raw_brier,
        "raw_ece": raw_ece,
        "fraud_caught_05": int(y[raw >= 0.5].sum()),
        "fraud_caught_policy": int(y[p >= r].sum()),
        "false_alerts_05": int((1 - y[raw >= 0.5]).sum()),
        "false_alerts_policy": int((1 - y[p >= r]).sum()),
        "savings": float(base - losses.sum()),
        "calibrated_ap": float(average_precision_score(y, p)),
    }
    return metrics, weekly, losses


def log_run(dataset, arm, backend, params, metrics):
    def post(path, payload):
        req = urllib.request.Request(
            CONFIG["tracking_uri"] + "/api/2.0/mlflow/runs/" + path,
            data=json.dumps(payload, allow_nan=False).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=10) as response:
            return json.loads(response.read().decode("utf-8"))

    now = int(time() * 1000)
    try:
        run_id = post("create", {"experiment_id": "0", "start_time": now, "run_name": f"WAVE_03 {dataset} {arm}"})[
            "run"
        ]["info"]["run_id"]
        post(
            "log-batch",
            {
                "run_id": run_id,
                "metrics": [{"key": k, "value": v, "timestamp": now, "step": 0} for k, v in metrics.items()],
                "params": [
                    {"key": k, "value": str(v)}
                    for k, v in {**params, "dataset": dataset, "arm": arm, "backend": backend}.items()
                ],
            },
        )
        post("update", {"run_id": run_id, "status": "FINISHED", "end_time": int(time() * 1000)})
        return run_id
    except (OSError, ValueError, KeyError) as exc:
        print("MLflow NOT_VERIFIED", str(exc), flush=True)
        return None


def benchmark(dataset, arm, data):
    x, y, amount, ts, (train, val, test), _mapping = data
    model, matrix, backend, n_in, n_fit = fit_arm(arm, x, y, train)
    v = model.predict_proba(matrix[val])[:, 1].astype(float)
    cal, scores = calibrate(v, y[val], split="validation")
    r, b = optimize(y[val], cal.predict(v), amount[val])
    raw = model.predict_proba(matrix[test])[:, 1].astype(float)
    metrics, weekly, losses = evaluate(y[test], amount[test], ts[test], raw, cal.predict(raw), r, b)
    params = {
        "schema_hash": CONFIG["schema_hash"] if dataset == "ieee-cis" else "ULB-stress",
        "seed": SEED,
        "embargo": CONFIG["embargo_sec"][dataset],
        "train_input": n_in,
        "fit_rows": n_fit,
        "calibration": cal.name,
        "isotonic_max_slope": 10,
        "threshold_review": r,
        "threshold_block": b,
    }
    run = log_run(dataset, arm, backend, params, metrics)
    entry = {
        "dataset": dataset,
        "arm": arm,
        "backend": backend,
        "run_id": run,
        "metrics": metrics,
        "weekly": weekly,
        "validation": scores,
        **params,
    }
    print(arm, backend, run, metrics, flush=True)
    if dataset == "ieee-cis":
        if arm in ELIGIBLE:
            joblib.dump((model, cal), DATA / f"{arm}.joblib")
        np.savez(DATA / f"{arm}.npz", raw=raw, loss=losses)
    return entry


def bootstrap(y, champion):
    # Sort once. Multiplicity weights reproduce paired resampling, including ties.
    rng = np.random.default_rng(SEED)

    def prepare(arm):
        with np.load(DATA / f"{arm}.npz") as saved:
            p = saved["raw"]
            order = np.argsort(-p)
            ends = np.flatnonzero(np.r_[np.diff(p[order]) != 0, True])
            return order, ends, saved["loss"]

    a, b = prepare(champion), prepare("Logistic")

    def ap(weights, model):
        order, ends, _ = model
        total = np.cumsum(weights[order])[ends]
        tp = np.cumsum((weights * y)[order])[ends]
        return np.sum(np.diff(tp, prepend=0) * tp / np.maximum(total, 1)) / tp[-1]

    delta = []
    for _ in range(CONFIG["bootstrap_resamples"]):
        w = np.bincount(rng.integers(len(y), size=len(y)), minlength=len(y))
        delta.append((ap(w, a) - ap(w, b), np.sum(w * (b[2] - a[2]))))
    return np.quantile(delta, [0.025, 0.975], axis=0).T.tolist()


ELIGIBLE = ("LightGBM", "XGBoost", "CatBoost", "SMOTE-LightGBM")


def main():
    import torch

    results = []
    splits = {}
    for dataset in ("ieee-cis", "ulb"):
        data = load_dataset(dataset)
        x, y, _amount, ts, parts, mapping = data
        splits[dataset] = [
            {"rows": len(p), "fraud": int(y[p].sum()), "start": int(ts[p].min()), "end": int(ts[p].max())}
            for p in parts
        ]
        print(dataset, splits[dataset], flush=True)
        if dataset == "ieee-cis":
            test = parts[-1]
            labels = y[test]
            np.savez(DATA / "serving_samples.npz", test=x[test], background=x[parts[0][:32]])
            write_reference(ML / "artifacts", x[test])
            encoders = mapping
            arms = ["Logistic", *ELIGIBLE, "AE-LightGBM"]
        else:
            arms = ["LightGBM"]
        for arm in arms:
            print("Running", arm, flush=True)
            entry = benchmark(dataset, arm, data)
            results.append(entry)
            gc.collect()
            torch.cuda.empty_cache()
            memory = psutil.Process().memory_info()
            peak = getattr(memory, "peak_wset", memory.rss)
            if peak >= 10_000_000_000:
                raise MemoryError("Training exceeded memory budget")
            print("Peak RSS", peak, flush=True)
    candidates = sorted(
        [e for e in results if e["arm"] in ELIGIBLE and e["dataset"] == "ieee-cis"],
        key=lambda e: (e["metrics"]["pr_auc"], e["metrics"]["savings"]),
        reverse=True,
    )
    winner = candidates[0]["arm"]
    second = next(c["arm"] for c in candidates if c["arm"].split("-")[-1] != winner.split("-")[-1])
    ci = bootstrap(labels, winner)
    summary = {
        "results": results,
        "splits": splits,
        "encoders": encoders,
        "champion": winner,
        "challenger": second,
        "ci": ci,
        "peak_rss": peak,
    }
    (DATA / "benchmark.json").write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
    print(winner, second, ci, flush=True)


if __name__ == "__main__":
    main()
