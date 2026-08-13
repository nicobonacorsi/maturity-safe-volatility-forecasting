from __future__ import annotations

import numpy as np
import pandas as pd

from config import VolatilityConfig


def trailing_realized_variance(r: pd.Series, h: int) -> pd.Series:
    return (252.0 / h) * r.pow(2).rolling(h, min_periods=h).sum()


def forward_realized_variance(r: pd.Series, h: int) -> pd.Series:
    """At origin t: (252/h) * sum_{j=1}^h r_{t+j}^2."""
    future_terms = pd.concat([r.pow(2).shift(-j) for j in range(1, h + 1)], axis=1)
    return (252.0 / h) * future_terms.sum(axis=1, min_count=h)


def ewma_variance(r: pd.Series, lam: float = 0.94) -> pd.Series:
    """RiskMetrics-style annualized EWMA variance."""
    x = r.fillna(0.0).to_numpy()
    out = np.full(len(x), np.nan)
    if len(x) == 0:
        return pd.Series(out, index=r.index)

    init_n = min(22, len(x))
    v = 252.0 * float(np.mean(x[:init_n] ** 2))
    for i in range(len(x)):
        v = lam * v + (1.0 - lam) * 252.0 * x[i] ** 2
        out[i] = v
    return pd.Series(out, index=r.index, name="ewma")


def make_feature_frame(market: pd.DataFrame, cfg: VolatilityConfig) -> pd.DataFrame:
    out = market.copy()
    out["ret"] = out["SPY"].pct_change()
    out["target_rv22"] = forward_realized_variance(out["ret"], cfg.horizon)

    out["vix_var"] = (out["VIX"] / 100.0) ** 2
    out["rv5"] = trailing_realized_variance(out["ret"], 5)
    out["rv22"] = trailing_realized_variance(out["ret"], 22)
    out["rv66"] = trailing_realized_variance(out["ret"], 66)
    out["ewma"] = ewma_variance(out["ret"], cfg.ewma_lambda)

    eps = cfg.variance_floor
    for col in ["vix_var", "rv5", "rv22", "rv66", "ewma"]:
        out[f"log_{col}"] = np.log(out[col].clip(lower=eps))

    # Expanded-state signals: VIX/HAR/EWMA levels plus relative spreads.
    out["log_vix_rv22_ratio"] = np.log(
        (out["vix_var"].clip(lower=eps) / out["rv22"].clip(lower=eps))
    )
    out["log_rv5_rv22_ratio"] = np.log(
        (out["rv5"].clip(lower=eps) / out["rv22"].clip(lower=eps))
    )
    return out
