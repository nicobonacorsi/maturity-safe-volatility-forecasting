import numpy as np
import pandas as pd

from config import VolatilityConfig
from src.calibration import maturity_safe_upper_forecast


def test_unmatured_residual_does_not_change_current_upper_forecast():
    n = 200
    idx = pd.bdate_range("2020-01-01", periods=n)
    p = pd.Series(0.03, index=idx)
    y1 = pd.Series(0.03 * np.exp(np.sin(np.arange(n)/10)), index=idx)
    y2 = y1.copy()
    cfg = VolatilityConfig(horizon=22, n_streams=22, residuals_per_stream=63)

    t = 150
    upper1, _ = maturity_safe_upper_forecast(p, y1, cfg)
    # Change a same-stream observation that is not mature at t.
    s = t
    y2.iloc[s] *= 1000
    upper2, _ = maturity_safe_upper_forecast(p, y2, cfg)
    assert upper1.iloc[t] == upper2.iloc[t]
