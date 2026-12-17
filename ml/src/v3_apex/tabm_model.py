"""Shared residual trunk, independent input scales and readouts for 32 mini heads."""

import math

import numpy as np
import torch
from scipy.special import ndtri  # type: ignore[import-untyped]
from sklearn.tree import DecisionTreeClassifier  # type: ignore[import-untyped]
from torch import nn


def bins(x, y, kind):
    med = []
    left = []
    width = []
    step = []
    shift = []
    for col in x.T:
        ok = np.isfinite(col)
        mid = float(np.median(col[ok])) if ok.any() else 0.0
        v = np.where(ok, col, mid)
        med.append(mid)
        if kind == "PLE":
            tree = (
                DecisionTreeClassifier(max_leaf_nodes=16, min_samples_leaf=500, random_state=42)
                .fit(v[:, None], y)
                .tree_
            )
            edges = np.unique([v.min(), *tree.threshold[tree.feature >= 0], v.max()])
        else:
            edges = np.unique(np.quantile(v, np.linspace(0.001, 0.999, 17)))
        if len(edges) == 1:
            edges = np.array([edges[0], edges[0] + 1.0])
        size = len(edges) - 1
        pad = (0, 16 - size)
        left.append(np.pad(edges[:-1], pad))
        width.append(np.pad(np.maximum(1e-6, np.diff(edges)), pad, constant_values=1))
        ranks = ndtri(np.linspace(0.001, 0.999, len(edges)))
        step.append(np.pad(np.ones(size) if kind == "PLE" else np.diff(ranks), pad))
        shift.append(ranks[0])
    return tuple(np.array(a, dtype="f") for a in (med, left, width, step, shift))


class Mini(nn.Module):
    med: torch.Tensor
    left: torch.Tensor
    width: torch.Tensor
    shift: torch.Tensor
    step: torch.Tensor
    swa_epochs: list[int]

    def __init__(self, x, y, kind, flags=(14,)):
        super().__init__()
        self.kind = kind
        self.flags = list(flags)
        self.cols = [j for j in range(1, x.shape[1]) if j not in self.flags]
        for name, arr in zip(("med", "left", "width", "step", "shift"), bins(x[:, self.cols], y, kind), strict=True):
            self.register_buffer(name, torch.from_numpy(arr))
        d = len(self.cols)
        if kind == "PBLD":
            self.freq = nn.Parameter(torch.full((d,), 0.25))
        self.emb = nn.Embedding(6, 4)
        self.stem = nn.Linear(d * (17 if kind == "PLE" else 4) + 4 + len(flags), 128)
        self.scale = nn.Parameter(torch.empty(32, 128).bernoulli_(0.5).mul_(2).sub_(1))
        self.layers = nn.ModuleList([nn.Linear(128, 128) for _ in range(3)])
        self.weights = nn.Parameter(torch.randn(32, 128) * 0.02)
        self.bias = nn.Parameter(torch.full((32,), -3.0))

    def forward(self, x):
        u = x[:, self.cols]
        miss = ~torch.isfinite(u)
        u = torch.where(miss, self.med, u)
        h = ((u.unsqueeze(-1) - self.left) / self.width).clamp(0, 1) * self.step
        if self.kind == "PLE":
            z = h.flatten(1)
        else:
            v = h.sum(2) + self.shift
            angle = v * (self.freq * (2 * math.pi))
            z = torch.cat([v, torch.sin(angle), torch.cos(angle)], 1)
        aux = [torch.nan_to_num(x[:, self.flags], posinf=0.0, neginf=0.0)] if self.flags else []
        prod = torch.nan_to_num(x[:, 0], posinf=0.0, neginf=0.0).long()
        base = self.stem(torch.cat([z, miss.float(), *aux, self.emb(prod)], 1))
        hidden = base[:, None, :] * self.scale
        for layer in self.layers:
            hidden = hidden + layer(torch.relu(hidden))
        return (hidden * self.weights).sum(2) + self.bias

    def export(self, path, n):
        # Mirror forward with standard ops. No tracing, exporter dependencies or custom domains.
        import onnx
        from onnx import helper as h
        from onnx import numpy_helper as nh

        nodes: list = []
        constants: list = []

        def const(a):
            if isinstance(a, torch.Tensor):
                a = a.detach().cpu().numpy()
            name = "c" + str(len(constants))
            constants.append(nh.from_array(np.asarray(a), name))
            return name

        def op(kind, *args, **attrs):
            out = "y" + str(len(nodes))
            nodes.append(h.make_node(kind, list(args), [out], **attrs))
            return out

        def finite(v, default):
            bad = op("Or", op("IsNaN", v), op("IsInf", v))
            return op("Where", bad, default, v), op("Cast", bad, to=1)

        def linear(v, layer):
            return op("Add", op("MatMul", v, const(layer.weight.T)), const(layer.bias))

        def gather(ids):
            return op("Gather", "x", const(np.array(ids, dtype=np.int64)), axis=1)

        zero = const(np.float32(0))
        u, miss = finite(gather(self.cols), const(self.med))
        a = op("Sub", op("Unsqueeze", u, const([2])), const(self.left))
        b = op("Clip", op("Div", a, const(self.width)), zero, const(np.float32(1)))
        z = op("Mul", b, const(self.step))
        if self.kind == "PLE":
            z = op("Flatten", z, axis=1)
        else:
            v = op("Add", op("ReduceSum", z, const([2]), keepdims=0), const(self.shift))
            arg = op("Mul", v, const(self.freq * (2 * math.pi)))
            z = op("Concat", v, op("Sin", arg), op("Cos", arg), axis=1)
        prod = op("Cast", finite(gather(0), zero)[0], to=7)
        aux = [finite(gather(self.flags), zero)[0]] if self.flags else []
        inputs = op("Concat", z, miss, *aux, op("Gather", const(self.emb.weight), prod, axis=0), axis=1)
        hidden = op("Mul", op("Unsqueeze", linear(inputs, self.stem), const([1])), const(self.scale))
        for layer in self.layers:
            hidden = op("Add", hidden, linear(op("Relu", hidden), layer))
        heads = op(
            "Add", op("ReduceSum", op("Mul", hidden, const(self.weights)), const([2]), keepdims=0), const(self.bias)
        )
        out = op("ReduceMean", heads, axes=[1], keepdims=1)
        graph = h.make_graph(
            nodes,
            self.kind,
            [h.make_tensor_value_info("x", 1, [None, n])],
            [h.make_tensor_value_info(out, 1, [None, 1])],
            constants,
        )
        proto = h.make_model(graph, opset_imports=[h.make_opsetid("", 17)], ir_version=9)
        onnx.checker.check_model(proto)
        if proto.ByteSize() >= 600000:
            raise ValueError("Mini exceeds 600 KB")
        onnx.save(proto, str(path))


def train(x, y, tr, cal, kind, epochs=10, refit=False, flags=(14,)):
    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32 = False
    model = Mini(x[tr], y[tr], kind, flags).cuda()
    inputs = torch.as_tensor(x, device="cuda", dtype=torch.float32)
    labels = torch.tensor(y.copy(), device="cuda", dtype=torch.float32)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002, betas=(0.9, 0.95), fused=True)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs, eta_min=0.00005)
    top = []
    loss_fn = nn.BCEWithLogitsLoss()
    for epoch in range(1, epochs + 1):
        model.train()
        for idx in torch.randperm(len(tr), device="cuda").split(4096):
            optimizer.zero_grad(set_to_none=True)
            logits = model(inputs[idx])
            loss = loss_fn(logits, labels[idx, None].expand_as(logits))
            loss.backward()
            optimizer.step()
        schedule.step()
        model.eval()
        with torch.no_grad():
            score = (
                -float(epoch)
                if refit
                else float(loss_fn(torch.cat([model(batch).mean(1) for batch in inputs[cal].split(2048)]), labels[cal]))
            )
        top.append((score, epoch, {k: v.detach().clone() for k, v in model.state_dict().items()}))
        top = sorted(top, key=lambda p: p[:2])[:3]
    model.load_state_dict(
        {
            k: torch.stack([state[k] for _, _, state in top]).mean(0) if k in dict(model.named_parameters()) else val
            for k, val in model.state_dict().items()
        }
    )
    model.swa_epochs = [epoch for _, epoch, _ in top]
    return model.eval(), max(model.swa_epochs)
