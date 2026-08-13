from __future__ import annotations

import numpy as np
import pandas as pd

from config import VolatilityConfig
from .experts import EXPERT_NAMES


def qlike_loss(y: np.ndarray, f: np.ndarray, floor: float = 1e-8) -> np.ndarray:
    y = np.maximum(np.asarray(y, dtype=float), floor)
    f = np.maximum(np.asarray(f, dtype=float), floor)
    ratio = y / f
    return ratio - np.log(ratio) - 1.0


def maturity_safe_hedge(
    forecasts: pd.DataFrame,
    target: pd.Series,
    cfg: VolatilityConfig,
) -> tuple[pd.Series, pd.DataFrame]:
    """Aggregate experts using capped QLIKE losses that enter only at maturity.

    At forecast origin t, a loss from origin s can be used iff s+horizon <= t.
    We retain at most the most recent 504 mature losses. The learning rate is

        eta_t = sqrt(8 log K / (n_t L^2)),

    with K=6 and capped loss L=4.738868.
    """
    f = forecasts[EXPERT_NAMES].copy()
    y = target.reindex(f.index)
    n = len(f)
    k = len(EXPERT_NAMES)

    ensemble = np.full(n, np.nan)
    weight_mat = np.full((n, k), np.nan)

    for t in range(n):
        if f.iloc[t].isna().any():
            continue

        latest_mature = t - cfg.horizon
        if latest_mature < 0:
            weights = np.full(k, 1.0 / k)
        else:
            start = max(0, latest_mature - cfg.hedge_max_mature_losses + 1)
            hist_f = f.iloc[start:latest_mature + 1]
            hist_y = y.iloc[start:latest_mature + 1]

            valid = hist_y.notna() & hist_f.notna().all(axis=1)
            hist_f = hist_f.loc[valid]
            hist_y = hist_y.loc[valid]

            n_t = len(hist_y)
            if n_t == 0:
                weights = np.full(k, 1.0 / k)
            else:
                losses = qlike_loss(
                    hist_y.to_numpy()[:, None],
                    hist_f.to_numpy(),
                    cfg.variance_floor,
                )
                losses = np.minimum(losses, cfg.hedge_loss_cap)
                cumulative = losses.sum(axis=0)
                eta = np.sqrt(
                    8.0 * np.log(k) /
                    (n_t * cfg.hedge_loss_cap ** 2)
                )
                score = -eta * cumulative
                score -= score.max()
                weights = np.exp(score)
                weights /= weights.sum()

        weight_mat[t] = weights
        ensemble[t] = float(weights @ f.iloc[t].to_numpy())

    ensemble_s = pd.Series(ensemble, index=f.index, name="ensemble_variance")
    weights_df = pd.DataFrame(weight_mat, index=f.index, columns=EXPERT_NAMES)
    return ensemble_s, weights_df
