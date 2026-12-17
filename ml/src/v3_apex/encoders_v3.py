"""Expanding prefix TE with timestamp-atomic blocks. IDs follow first occurrence."""

import numpy as np

from ml.src.v3_apex.runtime_bundle import encode, keys, prepare


def fit_table(x, y):
    rows = []
    for j in range(1, 5):
        ids = keys(x[:, j])
        counts = np.bincount(ids)
        lookup = np.column_stack((counts, np.bincount(ids, weights=y))).astype("f")
        rows.append(
            {"lookup": np.vstack((lookup, np.zeros((1, 2)))).tolist(), "k": max(1, int(np.count_nonzero(counts)))}
        )
    return {"prior": float(np.float32(y.mean())) if len(y) else 0.03, "n": len(y), "rows": rows}


def fit_encode(x, y, t, n):
    if n <= 0 or n > len(x) or np.any(t[1:] < t[:-1]) or (n < len(t) and t[n - 1] >= t[n]):
        raise ValueError("Invalid chronological training boundary")
    out = np.empty((len(x), x.shape[1] + 6), dtype=np.float32)
    starts = np.unique(np.searchsorted(t, t[np.arange(12) * n // 12]))
    for start, end in zip(starts, [*starts[1:], n], strict=True):
        block = fit_table(x[:start], y[:start])
        out[start:end] = encode(x[start:end], block, prepare(block))
    table = fit_table(x[:n], y[:n])
    out[n:] = encode(x[n:], table, prepare(table))
    return table, out
