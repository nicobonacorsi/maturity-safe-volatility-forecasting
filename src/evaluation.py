from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm

from config import VolatilityConfig
from .hedge import qlike_loss


def log_rmse(y: pd.Series, f: pd.Series, floor: float = 1e-8) -> float:
    pair = pd.concat([y, f], axis=1).dropna()
    a = np.log(pair.iloc[:, 0].clip(lower=floor))
    b = np.log(pair.iloc[:, 1].clip(lower=floor))
    return float(np.sqrt(np.mean((a - b) ** 2)))


def mean_qlike(y: pd.Series, f: pd.Series, floor: float = 1e-8) -> float:
    pair = pd.concat([y, f], axis=1).dropna()
    return float(np.mean(qlike_loss(pair.iloc[:, 0], pair.iloc[:, 1], floor)))


def upper_coverage(y: pd.Series, upper: pd.Series) -> float:
    pair = pd.concat([y, upper], axis=1).dropna()
    return float((pair.iloc[:, 0] <= pair.iloc[:, 1]).mean())


def hac_squared_log_error_test(
    y: pd.Series,
    candidate: pd.Series,
    benchmark: pd.Series,
    maxlags: int = 21,
    floor: float = 1e-8,
) -> dict[str, float]:
    """HAC test on candidate minus benchmark squared log errors.

    A negative mean difference favors the candidate.
    """
    df = pd.concat([y, candidate, benchmark], axis=1).dropna()
    ly = np.log(df.iloc[:, 0].clip(lower=floor))
    lc = np.log(df.iloc[:, 1].clip(lower=floor))
    lb = np.log(df.iloc[:, 2].clip(lower=floor))
    d = (ly - lc) ** 2 - (ly - lb) ** 2

    model = sm.OLS(d.to_numpy(), np.ones((len(d), 1))).fit(
        cov_type="HAC", cov_kwds={"maxlags": maxlags}
    )
    return {
        "mean_loss_difference": float(model.params[0]),
        "hac_t_stat": float(model.tvalues[0]),
        "hac_p_value": float(model.pvalues[0]),
    }


def forecast_report(
    target: pd.Series,
    ensemble: pd.Series,
    raw_vix: pd.Series,
    upper: pd.Series,
    cfg: VolatilityConfig,
) -> dict[str, float]:
    rmse_e = log_rmse(target, ensemble, cfg.variance_floor)
    rmse_v = log_rmse(target, raw_vix, cfg.variance_floor)
    q_e = mean_qlike(target, ensemble, cfg.variance_floor)
    q_v = mean_qlike(target, raw_vix, cfg.variance_floor)
    hac = hac_squared_log_error_test(
        target, ensemble, raw_vix, maxlags=cfg.horizon - 1,
        floor=cfg.variance_floor
    )
    out = {
        "ensemble_log_RMSE": rmse_e,
        "vix_log_RMSE": rmse_v,
        "relative_log_RMSE_improvement": 1.0 - rmse_e / rmse_v,
        "ensemble_QLIKE": q_e,
        "vix_QLIKE": q_v,
        "relative_QLIKE_improvement": 1.0 - q_e / q_v,
        "upper_forecast_coverage": upper_coverage(target, upper),
    }
    out.update(hac)
    return out
