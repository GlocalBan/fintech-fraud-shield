"""Inductive Venn-Abers via pooled adjacent violators (PAV) on both sides of a probe."""

import numpy as np

from backend.app.ml.portable import IntervalMap


def fit(scores, labels, *, split):
    x, y = np.asarray(scores, dtype=float), np.asarray(labels)
    if (
        split != "validation"
        or x.ndim != 1
        or y.shape != x.shape
        or not np.isfinite(x).all()
        or not np.array_equal(np.unique(y), [0, 1])
    ):
        raise ValueError("Finite validation scores and both binary labels required")
    keys, inverse, counts = np.unique(x, return_inverse=True, return_counts=True)
    positives = np.bincount(inverse, weights=y).astype(int)
    groups = list(zip(positives.tolist(), counts.tolist(), strict=True))
    # Suffix PAV fits share unchanged tails. A node stores positives, weight and next index.
    n = len(keys)
    suffix = [(0, 0, n)] * (n + 1)
    for i in range(n - 1, -1, -1):
        a, w = groups[i]
        j = i + 1
        while j < n and a * suffix[j][1] >= suffix[j][0] * w:
            b, v, j = suffix[j]
            a, w = a + b, w + v
        suffix[i] = (a, w, j)

    prefix: list[tuple[int, int]] = []

    def augmented(i, label):
        # Only blocks touching the new singleton can change. Merge left violations,
        # then right violations, revisiting the left as the pooled mean falls.
        left = len(prefix)
        a, w = label, 1
        while True:
            if left and prefix[left - 1][0] * w > a * prefix[left - 1][1]:
                left -= 1
                b, v = prefix[left]
            elif i < n and a * suffix[i][1] > w * suffix[i][0]:
                b, v, i = suffix[i]
            else:
                return a / w
            a, w = a + b, w + v

    # Ties with label zero pool with the preceding equal score. Ties with
    # label one pool with the following equal score. Keep only change points.
    lk: list[float] = []
    lv: list[float] = []
    uk: list[float] = []
    uv: list[float] = []
    for i in range(n + 1):
        for label, points, levels in ((0, lk, lv), (1, uk, uv)):
            value = augmented(i, label)
            if not levels or value != levels[-1]:
                if levels:
                    points.append(float(keys[i - 1]))
                levels.append(value)
        if i < n:
            a, w = groups[i]
            while prefix and prefix[-1][0] * w >= a * prefix[-1][1]:
                b, v = prefix.pop()
                a, w = a + b, w + v
            prefix.append((a, w))
    return IntervalMap(lk, lv, uk, uv)
