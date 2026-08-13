from __future__ import annotations

import argparse
import json
from pathlib import Path

from config import DEFAULT
from src.data import download_spy_vix, load_local_market_data
from src.features import make_feature_frame
from src.experts import generate_six_expert_forecasts
from src.hedge import maturity_safe_hedge
from src.calibration import maturity_safe_upper_forecast
from src.evaluation import forecast_report
from src.controller import run_volatility_controller, controller_metrics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=str, default=None, help="Optional CSV with SPY,VIX.")
    args = parser.parse_args()

    cfg = DEFAULT
    market = (
        load_local_market_data(args.data)
        if args.data
        else download_spy_vix(cfg.data_start, cfg.oos_end)
    )
    frame = make_feature_frame(market, cfg)

    six = generate_six_expert_forecasts(frame, cfg)
    ensemble, hedge_weights = maturity_safe_hedge(
        six.forecasts, six.target, cfg
    )
    upper, residual_q = maturity_safe_upper_forecast(
        ensemble, six.target, cfg
    )

    oos = slice(cfg.oos_start, cfg.oos_end)
    report = forecast_report(
        six.target.loc[oos],
        ensemble.loc[oos],
        six.forecasts.loc[oos, "raw_vix"],
        upper.loc[oos],
        cfg,
    )

    controller = run_volatility_controller(
        frame["ret"].loc[oos],
        upper.loc[oos],
        cfg,
    )
    report["controller"] = controller_metrics(controller["strategy_return"])

    out = Path("results")
    out.mkdir(exist_ok=True)
    six.forecasts.loc[oos].assign(
        target=six.target.loc[oos],
        ensemble=ensemble.loc[oos],
        upper=upper.loc[oos],
        residual_quantile=residual_q.loc[oos],
    ).to_csv(out / "oos_forecasts.csv")
    hedge_weights.loc[oos].to_csv(out / "hedge_weights.csv")
    controller.to_csv(out / "spy_controller.csv")
    (out / "metrics.json").write_text(json.dumps(report, indent=2))

    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
