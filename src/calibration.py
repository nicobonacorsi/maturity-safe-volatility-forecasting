from __future__ import annotations

import numpy as np
import pandas as pd

from config import VolatilityConfig


def maturity_safe_upper_forecast(
    point_forecast: pd.Series,
    target: pd.Series,
    cfg: VolatilityConfig,
) -> tuple[pd.Series, pd.Series]:
    """Calibrate a 90% upper variance forecast using 22 interlaced streams.

    Residual at origin s:
        e_s = log(target_s / point_forecast_s).

    At origin t, only residuals with s+horizon <= t are mature. Calibration
    additionally restricts to the same stream s mod 22 = t mod 22, so the
    underlying 22-day targets do not overlap within a stream. Up to the latest
    63 mature same-stream residuals are used.
    """
    p = point_forecast.copy()
    y = target.reindex(p.index)
    n = len(p)
    q = np.full(n, np.nan)
    upper = np.full(n, np.nan)

    residual = np.log(
        y.clip(lower=cfg.variance_floor) /
        p.clip(lower=cfg.variance_floor)
    )

    for t in range(n):
        if not np.isfinite(p.iloc[t]):
            continue

        latest_mature = t - cfg.horizon
        if latest_mature < 0:
            continue

        stream = t % cfg.n_streams
        candidates = [
            s for s in range(stream, latest_mature + 1, cfg.n_streams)
            if np.isfinite(residual.iloc[s])
        ]
        if not candidates:
            continue
        candidates = candidates[-cfg.residuals_per_stream:]
        vals = residual.iloc[candidates].to_numpy()

        q_t = float(np.quantile(vals, cfg.coverage_level))
        q[t] = q_t
        upper[t] = float(p.iloc[t] * np.exp(q_t))

    return (
        pd.Series(upper, index=p.index, name="upper_variance"),
        pd.Series(q, index=p.index, name="log_residual_quantile"),
    )
