"""Global LightGBM quantile model: one booster per quantile, all store x SKUs."""

from __future__ import annotations

import lightgbm as lgb
import numpy as np

from perishable_save.forecast.features import CATEGORICAL, FEATURES

QUANTILES = (0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 0.975, 0.99)

PARAMS = {
    "objective": "quantile",
    "learning_rate": 0.05,
    "num_leaves": 31,
    "min_data_in_leaf": 40,
    "feature_fraction": 0.9,
    "bagging_fraction": 0.9,
    "bagging_freq": 1,
    "lambda_l2": 1.0,
    "verbose": -1,
    "num_threads": 0,
    "seed": 7,
    "deterministic": True,
    "force_row_wise": True,
}


def interp_grid(grid: np.ndarray, quantiles, tau) -> np.ndarray:
    """Linear interpolation of an (n, G) quantile grid at tau (scalar or (n,))."""
    qs = np.asarray(quantiles, dtype=float)
    n = grid.shape[0]
    tau = np.clip(np.broadcast_to(np.asarray(tau, dtype=float), (n,)), qs[0], qs[-1])
    j = np.clip(np.searchsorted(qs, tau, side="left"), 1, len(qs) - 1)
    w = (tau - qs[j - 1]) / (qs[j] - qs[j - 1])
    rows = np.arange(n)
    return (1 - w) * grid[rows, j - 1] + w * grid[rows, j]


class QuantileForecaster:
    """One LightGBM booster per quantile, made monotone afterwards so they never cross;
    any other quantile is interpolated between them."""
    def __init__(self, quantiles=QUANTILES, num_boost_round: int = 300):
        self.quantiles = tuple(sorted(quantiles))
        self.num_boost_round = num_boost_round
        self.boosters: list[lgb.Booster] = []

    def fit(self, X: np.ndarray, y: np.ndarray) -> QuantileForecaster:
        cat_idx = [FEATURES.index(c) for c in CATEGORICAL]
        self.boosters = []
        for q in self.quantiles:
            ds = lgb.Dataset(X, y, feature_name=FEATURES, categorical_feature=cat_idx,
                             free_raw_data=False)
            self.boosters.append(
                lgb.train({**PARAMS, "alpha": q}, ds, num_boost_round=self.num_boost_round)
            )
        return self

    def predict_grid(self, X: np.ndarray) -> np.ndarray:
        """(n, G) predictions at every trained quantile, forced non-decreasing."""
        grid = np.column_stack([b.predict(X) for b in self.boosters])
        grid = np.maximum(grid, 0.0)
        return np.maximum.accumulate(grid, axis=1)   # no quantile crossing

    def predict(self, X: np.ndarray, tau) -> np.ndarray:
        """(n,) prediction at any tau (scalar or one per row), interpolating the grid."""
        return interp_grid(self.predict_grid(X), self.quantiles, tau)

    def feature_importance(self, q: float = 0.9) -> dict[str, float]:
        b = self.boosters[int(np.argmin(np.abs(np.asarray(self.quantiles) - q)))]
        imp = b.feature_importance(importance_type="gain")
        return dict(sorted(zip(FEATURES, imp, strict=True), key=lambda kv: -kv[1]))
