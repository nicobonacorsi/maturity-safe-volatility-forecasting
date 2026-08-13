import numpy as np
import pandas as pd

from src.features import forward_realized_variance


def test_forward_target_uses_next_22_returns_only():
    idx = pd.bdate_range("2020-01-01", periods=40)
    r = pd.Series(np.arange(40, dtype=float) / 1000.0, index=idx)
    y = forward_realized_variance(r, 22)

    expected = (252/22) * np.sum((np.arange(1, 23) / 1000.0) ** 2)
    assert abs(y.iloc[0] - expected) < 1e-14
