"""CUDA training and standalone ONNX export. No dataset reader here can select the test partition."""

import hashlib
import os
from copy import deepcopy
from time import perf_counter

import numpy as np
import onnx
import onnxruntime as ort  # type: ignore[import-untyped]
import torch
from onnx import TensorProto, helper, numpy_helper
from torch import nn

from ml.src import evaluate_policy_v1_1 as base
from shared.feature_spec import ROOT, SCHEMA_HASH

REPORT = base.DATA / "tabresnet.validation.json"
# ULB has no card or velocity fields. Pre-declare its separate twelve-input research view.
ULB_COLUMNS = ["Amount", "V3", "V4", "V7", "V10", "V11", "V12", "V14", "V16", "V17", "V18", "V27"]


def view(dataset, x):
    if dataset == "ieee-cis":
        return x
    return np.ascontiguousarray(x[:, [28 if k == "Amount" else int(k[1:]) - 1 for k in ULB_COLUMNS]])


class TabResNet(nn.Module):
    lo: torch.Tensor
    hi: torch.Tensor
    mean: torch.Tensor
    scale: torch.Tensor

    def __init__(self, train):
        super().__init__()
        if train.ndim != 2 or train.shape[1] != 12 or not np.isfinite(train).all():
            raise ValueError("Expected twelve finite training features")
        transformed = np.sign(train) * np.log1p(np.abs(train))
        lo, hi = np.quantile(transformed, [0.001, 0.999], axis=0).astype(np.float32)
        clipped = np.clip(transformed, lo, hi)
        for key, arr in (
            ("lo", lo),
            ("hi", hi),
            ("mean", clipped.mean(0, dtype=float)),
            ("scale", np.maximum(clipped.std(0, dtype=float), 1e-5)),
        ):
            self.register_buffer(key, torch.as_tensor(arr, dtype=torch.float32))
        self.start = nn.Sequential(nn.Linear(12, 128), nn.LayerNorm(128), nn.SiLU())
        self.blocks = nn.ModuleList(
            [nn.Sequential(nn.LayerNorm(128), nn.SiLU(), nn.Dropout(0.2), nn.Linear(128, 128)) for _ in range(2)]
        )
        self.out = nn.Linear(128, 1)

    def forward(self, x):
        z = torch.sign(x) * torch.log1p(x.abs())
        z = (torch.clamp(z, self.lo, self.hi) - self.mean) / self.scale
        h = self.start(z.clamp(-8, 8))
        for block in self.blocks:
            h = h + block(h)
        return self.out(h).flatten()


def export(model, rows, target, dataset="ieee-cis"):
    """Emit standard ops directly from the eval state, without CUDA or custom runtime operators."""
    model = model.cpu().eval()
    params = {k: v.detach().numpy() for k, v in model.state_dict().items()}
    for name, value in (("one", 1), ("min", -8), ("max", 8)):
        params[name] = np.array(value, dtype=np.float32)
    nodes: list[onnx.NodeProto] = []

    def op(kind, *inputs, **attr):
        output = f"v{len(nodes)}"
        nodes.append(helper.make_node(kind, list(inputs), [output], **attr))
        return output

    def linear(x, key):
        return op("Gemm", x, key + ".weight", key + ".bias", transB=1)

    def activation(x, key):
        z = op("LayerNormalization", x, key + ".weight", key + ".bias", axis=-1, epsilon=1e-5)
        return op("Mul", z, op("Sigmoid", z))

    x = op("Mul", op("Sign", "features"), op("Log", op("Add", op("Abs", "features"), "one")))
    x = op("Min", op("Max", x, "lo"), "hi")
    z = op("Clip", op("Div", op("Sub", x, "mean"), "scale"), "min", "max")
    h = activation(linear(z, "start.0"), "start.1")
    for i in range(2):
        h = op("Add", h, linear(activation(h, f"blocks.{i}.0"), f"blocks.{i}.3"))
    nodes.append(helper.make_node("Flatten", [linear(h, "out")], ["logit"], axis=1))
    graph = helper.make_graph(
        nodes,
        "tabresnet",
        [helper.make_tensor_value_info("features", TensorProto.FLOAT, [None, 12])],
        [helper.make_tensor_value_info("logit", TensorProto.FLOAT, [None, 1])],
        [numpy_helper.from_array(v, k) for k, v in params.items()],
    )
    net = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=9)
    helper.set_model_props(
        net,
        {
            "schema_hash": SCHEMA_HASH if dataset == "ieee-cis" else "ulb-research",
            "family": "TabResNet",
            "dataset": dataset,
        },
    )
    onnx.checker.check_model(net)
    data = net.SerializeToString()
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    session = ort.InferenceSession(data, sess_options=opts, providers=["CPUExecutionProvider"])
    with torch.no_grad():
        ref = model(rows.cpu()).numpy()
    output = session.run(None, {"features": rows.cpu().numpy()})[0].ravel()
    diff = float(np.max(np.abs(output - ref)))
    if not diff < 1e-5 or len(data) >= 500000 or ref.shape != (1000,):
        raise ValueError(f"Invalid export: {diff=} bytes={len(data)}")
    target.write_bytes(data)
    return diff


def train(dataset, device):
    x, y, amount, ts, train_idx, val, _ = base.partition(dataset, holdout=False)
    x = view(dataset, x)
    boundary = ts[val[len(val) // 2]]
    early = val[ts[val] < boundary - base.CONFIG["embargo_sec"][dataset]]
    if len(early) < 1000 or ts[train_idx].max() + base.CONFIG["embargo_sec"][dataset] > ts[early].min():
        raise ValueError("Invalid validation window")
    torch.manual_seed(base.SEED)
    start = perf_counter()
    model = TabResNet(x[train_idx]).to(device)

    def tensor(v):
        return torch.as_tensor(v, dtype=torch.float32, device=device)

    features, target = tensor(x[train_idx]), tensor(y[train_idx])
    w = tensor(1 + np.log1p(amount[train_idx]))
    w = w / w.mean()
    vx, vy = tensor(x[early]), tensor(y[early])
    optim = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.001)
    epochs = 40
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optim, epochs)
    loss_fn = nn.BCEWithLogitsLoss(reduction="none")
    best = float("inf")
    best_epoch = 0
    state = None
    for epoch in range(1, epochs + 1):
        model.train()
        for idx in torch.randperm(len(target), device=device).split(4096):
            optim.zero_grad(set_to_none=True)
            loss = (loss_fn(model(features[idx]), target[idx]) * w[idx]).mean()
            loss.backward()
            optim.step()
        schedule.step()
        with torch.no_grad():
            model.eval()
            error = loss_fn(model(vx), vy).mean().item()
        if error < best - 1e-6:
            state = deepcopy(model.state_dict())
            best, best_epoch = error, epoch
        if epoch - best_epoch >= 6:
            break
    if state is None:
        raise ValueError("No finite validation score")
    model.load_state_dict(state)
    torch.cuda.synchronize()
    seconds = perf_counter() - start
    path = base.BUNDLE / "tabresnet.onnx" if dataset == "ieee-cis" else base.DATA / "ulb_tabresnet.onnx"
    diff = export(model, vx[:1000], path, dataset)
    result = {
        "device": device,
        "gpu": torch.cuda.get_device_name(device),
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "seconds": seconds,
        "seed": base.SEED,
        "train_n": len(train_idx),
        "early_n": len(early),
        "early_end": int(ts[early].max()),
        "epochs": epoch,
        "best_epoch": best_epoch,
        "bce": best,
        "columns": base.CONFIG["MODEL_FEATURE_ORDER"] if dataset == "ieee-cis" else ULB_COLUMNS,
        "parity_n": 1000,
        "max_abs_diff": diff,
        "bytes": path.stat().st_size,
        "path": path.relative_to(ROOT).as_posix(),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }
    print(dataset, result, flush=True)
    return result


if __name__ == "__main__":
    if REPORT.exists() or (base.DATA / "ceiling.lock.json").exists():
        raise FileExistsError("Existing GPU evidence")
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    torch.use_deterministic_algorithms(True)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    device = "cuda:1" if torch.cuda.device_count() > 1 else "cuda:0"
    torch.cuda.set_device(device)
    base.save_json(REPORT, {d: train(d, device) for d in base.BOUNDS})
