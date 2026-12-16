"""Fold-local GPU process. Only the caller's purged train and inference matrices cross the boundary."""

import os
import sys
from pathlib import Path

import numpy as np


def run(source):
    import torch

    from ml.src.train_tabresnet_gpu import TabResNet, export

    if sys.version_info[:2] != (3, 12) or "4070" not in torch.cuda.get_device_name(0):
        raise RuntimeError("Isolated Python 3.12 and RTX 4070 required")
    with np.load(source, allow_pickle=False) as data:
        train, labels, val = data["train"], data["labels"], data["val"]
        if train.shape != (len(labels), 16) or val.shape[1] != 16 or data["last"] + data["gap"] >= data["first"]:
            raise ValueError("Invalid training boundary")
    torch.cuda.set_device(0)
    torch.manual_seed(42)
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(4)
    model = TabResNet(train).to("cuda:0")
    features = torch.as_tensor(train, device="cuda:0")
    target = torch.as_tensor(labels, dtype=torch.float32, device="cuda:0")
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.001)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, 20)
    for _ in range(20):
        for i in torch.randperm(len(train), device="cuda:0").split(4096):
            optimizer.zero_grad(set_to_none=True)
            loss = torch.nn.functional.binary_cross_entropy_with_logits(model(features[i]), target[i])
            loss.backward()
            optimizer.step()
        scheduler.step()
    err = export(model, torch.as_tensor(val[:1000]), source.with_suffix(".onnx"))
    with torch.no_grad():
        raw = model(torch.as_tensor(val)).numpy().astype(float)
    np.savez(source.with_suffix(".pred.npz"), raw=raw, parity=err)
    print("cuda:0", torch.cuda.get_device_name(0), sys.version.split()[0], len(train), len(val), err, flush=True)


if __name__ == "__main__":
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    run(Path(sys.argv[1]))
