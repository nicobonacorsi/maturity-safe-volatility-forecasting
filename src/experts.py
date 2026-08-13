from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from config import VolatilityConfig


EXPERT_NAMES = [
    "ridge_vix",
    "ridge_har",
    "expanded_ridge",
    "raw_vix",
    "trailing_rv22",
    "ewma",
]

FEATURE_SETS = {
    "ridge_vix": ["log_vix_var"],
    "ridge_har": ["log_rv5", "log_rv22", "log_rv66"],
    "expanded_ridge": [
        "log_vix_var",
        "log_rv5",
        "log_rv22",
        "log_rv66",
        "log_ewma",
        "log_vix_rv22_ratio",
        "log_rv5_rv22_ratio",
    ],
}


@dataclass(frozen=True)
class ExpertForecasts:
    forecasts: pd.DataFrame
    target: pd.Series


def _ridge_forecast(
    frame: pd.DataFrame,
    origin_pos: int,
    features: list[str],
    cfg: VolatilityConfig,
) -> float:
    """Maturity-safe rolling ridge forecast with Duan smearing.

    At origin position t, only labels from origins s <= t-horizon are eligible.
    """
    latest_mature_origin = origin_pos - cfg.horizon
    if latest_mature_origin < 0:
        return np.nan

    start = max(0, latest_mature_origin - cfg.ridge_window + 1)
    train = frame.iloc[start:latest_mature_origin + 1].dropna(
        subset=features + ["target_rv22"]
    )
    if len(train) < cfg.ridge_min_train:
        return np.nan

    x = train[features].to_numpy()
    y = np.log(train["target_rv22"].clip(lower=cfg.variance_floor).to_numpy())

    model = Ridge(alpha=cfg.ridge_alpha, fit_intercept=True)
    model.fit(x, y)

    residual = y - model.predict(x)
    smearing = float(np.mean(np.exp(residual)))

    x_t = frame.iloc[[origin_pos]][features]
    if x_t.isna().any(axis=None):
        return np.nan
    log_pred = float(model.predict(x_t.to_numpy())[0])
    return max(cfg.variance_floor, smearing * np.exp(log_pred))


def generate_six_expert_forecasts(
    frame: pd.DataFrame,
    cfg: VolatilityConfig,
) -> ExpertForecasts:
    """Generate all six forecasts with maturity-safe ridge refits."""
    rows = []
    for i, (date, row) in enumerate(frame.iterrows()):
        vals = {}
        for name, feats in FEATURE_SETS.items():
            vals[name] = _ridge_forecast(frame, i, feats, cfg)
        vals["raw_vix"] = row.get("vix_var", np.nan)
        vals["trailing_rv22"] = row.get("rv22", np.nan)
        vals["ewma"] = row.get("ewma", np.nan)
        rows.append((date, *[vals[n] for n in EXPERT_NAMES]))

    forecasts = pd.DataFrame(
        rows, columns=["date"] + EXPERT_NAMES
    ).set_index("date")
    return ExpertForecasts(
        forecasts=forecasts,
        target=frame["target_rv22"].copy(),
    )
