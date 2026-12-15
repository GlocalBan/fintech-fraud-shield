"""Inference state for the pinned SHAP 0.54.1 extension and WAVE_03 isotonic calibrator."""

from dataclasses import dataclass

import numpy as np


@dataclass
class ProbabilityMap:
    """Identity or Platt scaling without importing training dependencies."""

    slope: float | None = None
    intercept: float = 0.0

    def predict(self, p):
        x = np.asarray(p, dtype=np.float64)
        if self.slope is None:
            return x
        return np.exp(-np.logaddexp(0.0, -(self.slope * x + self.intercept)))


@dataclass
class Isotonic:
    x: np.ndarray
    y: np.ndarray
    gain: float

    def predict(self, p):
        i = np.maximum(np.searchsorted(self.x, p, side="right") - 1, 0)
        ceiling = self.gain * p + np.minimum.accumulate(self.y - self.gain * self.x)[i]
        return np.minimum(np.interp(p, self.x, self.y), np.maximum(ceiling, self.y[0]))


@dataclass
class TreeShap:
    trees: tuple
    background: np.ndarray
    offset: np.ndarray

    def shap_values(self, row):
        from shap import _cext  # type: ignore[import-untyped]

        phi = np.zeros((len(row), row.shape[1] + 1, 1))
        # Interventional TreeSHAP, identity transform, no interaction matrix.
        _cext.dense_tree_shap(
            *self.trees,
            row,
            np.isnan(row),
            None,
            self.background,
            np.isnan(self.background),
            len(self.trees[0]),
            self.offset,
            phi,
            0,
            0,
            False,
        )
        return phi[:, :-1, 0]
