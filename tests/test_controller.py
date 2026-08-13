import numpy as np
import pandas as pd

from config import VolatilityConfig
from src.controller import run_volatility_controller


def test_controller_applies_signal_next_day():
    idx = pd.bdate_range("2020-01-01", periods=5)
    r = pd.Series([0.0, 0.01, 0.01, 0.01, 0.01], index=idx)
    u = pd.Series([0.04, 0.01, 0.01, 0.01, 0.01], index=idx)
    cfg = VolatilityConfig(transaction_cost_bps=0.0)

    out = run_volatility_controller(r, u, cfg)
    # First day's signal is 0.12 / 0.20 = 0.6 and must appear as next day's exposure.
    assert abs(out["applied_leverage"].iloc[1] - 0.6) < 1e-12
