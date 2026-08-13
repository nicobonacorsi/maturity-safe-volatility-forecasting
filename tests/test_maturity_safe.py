import numpy as np
import pandas as pd

from config import VolatilityConfig
from src.hedge import maturity_safe_hedge
from src.experts import EXPERT_NAMES


def test_future_target_changes_do_not_change_current_hedge_weights():
    n = 100
    idx = pd.bdate_range("2020-01-01", periods=n)
    f = pd.DataFrame(
        {name: np.linspace(0.02, 0.04, n) * (1 + 0.02*j)
         for j, name in enumerate(EXPERT_NAMES)},
        index=idx,
    )
    y1 = pd.Series(np.linspace(0.02, 0.05, n), index=idx)
    y2 = y1.copy()

    cfg = VolatilityConfig(horizon=22)
    _, w1 = maturity_safe_hedge(f, y1, cfg)

    t = 60
    # At origin t, labels with origin > t-22 are not mature.
    y2.iloc[t-21:] *= 100.0
    _, w2 = maturity_safe_hedge(f, y2, cfg)

    np.testing.assert_allclose(w1.iloc[t], w2.iloc[t], atol=1e-14)
