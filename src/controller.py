from __future__ import annotations

import numpy as np
import pandas as pd

from config import VolatilityConfig

TRADING_DAYS = 252


def run_volatility_controller(
    spy_return: pd.Series,
    upper_variance: pd.Series,
    cfg: VolatilityConfig,
) -> pd.DataFrame:
    """Next-day SPY volatility targeting using the calibrated upper forecast.

    Origin-t leverage:
        ell_t = clip(target_vol / sqrt(U_t), 0.2, 1.5)

    It is applied to the next observed SPY return. Costs are 1 bp times the
    absolute change in leverage.
    """
    idx = spy_return.index
    raw_leverage = cfg.target_volatility / np.sqrt(
        upper_variance.clip(lower=cfg.variance_floor)
    )
    leverage_signal = raw_leverage.clip(cfg.min_leverage, cfg.max_leverage)

    # Signal formed at t, exposure applied at t+1.
    leverage = leverage_signal.shift(1)
    delta = leverage.diff().abs().fillna(0.0)
    cost = delta * cfg.transaction_cost_bps * 1e-4
    strategy = leverage * spy_return - cost

    return pd.DataFrame({
        "spy_return": spy_return,
        "leverage_signal": leverage_signal,
        "applied_leverage": leverage,
        "transaction_cost": cost,
        "strategy_return": strategy,
    }, index=idx)


def controller_metrics(strategy_return: pd.Series) -> dict[str, float]:
    r = strategy_return.dropna()
    vol = float(r.std(ddof=1) * np.sqrt(TRADING_DAYS))
    sharpe = float(np.sqrt(TRADING_DAYS) * r.mean() / r.std(ddof=1))

    wealth = (1.0 + r).cumprod()
    dd = wealth / wealth.cummax() - 1.0
    mdd = float(-dd.min())

    return {
        "annualized_volatility": vol,
        "excess_return_Sharpe_assuming_zero_cash_rate": sharpe,
        "max_drawdown": mdd,
    }
