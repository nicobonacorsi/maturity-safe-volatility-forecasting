from dataclasses import dataclass

@dataclass(frozen=True)
class VolatilityConfig:
    # Horizon / chronology
    horizon: int = 22
    data_start: str = "2004-01-01"
    oos_start: str = "2013-01-01"
    oos_end: str = "2026-07-31"

    # Six-expert library
    ewma_lambda: float = 0.94
    ridge_alpha: float = 1.0
    ridge_window: int = 1008
    ridge_min_train: int = 252

    # Maturity-safe Hedge
    hedge_loss_cap: float = 4.738868
    hedge_max_mature_losses: int = 504

    # Distributional calibration
    coverage_level: float = 0.90
    residuals_per_stream: int = 63
    n_streams: int = 22

    # Risk controller
    target_volatility: float = 0.12
    min_leverage: float = 0.20
    max_leverage: float = 1.50
    transaction_cost_bps: float = 1.0

    # Numerical guard
    variance_floor: float = 1e-8

DEFAULT = VolatilityConfig()
