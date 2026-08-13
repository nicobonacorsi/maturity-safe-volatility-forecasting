from __future__ import annotations

from pathlib import Path
import pandas as pd


def download_spy_vix(
    start: str = "2004-01-01",
    end: str | None = None,
    cache_path: str | Path = "data/spy_vix.csv",
    force: bool = False,
) -> pd.DataFrame:
    """Download daily SPY adjusted prices and VIX closes with yfinance."""
    cache_path = Path(cache_path)
    if cache_path.exists() and not force:
        return pd.read_csv(cache_path, index_col=0, parse_dates=True)

    import yfinance as yf

    spy = yf.download(
        "SPY", start=start, end=end, auto_adjust=True,
        progress=False, actions=False
    )
    vix = yf.download(
        "^VIX", start=start, end=end, auto_adjust=False,
        progress=False, actions=False
    )
    if spy.empty or vix.empty:
        raise RuntimeError("SPY/VIX download returned no data.")

    def close_col(frame: pd.DataFrame) -> pd.Series:
        if isinstance(frame.columns, pd.MultiIndex):
            # yfinance may return (Price, Ticker) columns.
            close = frame["Close"]
            if isinstance(close, pd.DataFrame):
                close = close.iloc[:, 0]
            return close
        return frame["Close"]

    out = pd.concat(
        [close_col(spy).rename("SPY"), close_col(vix).rename("VIX")],
        axis=1,
        join="inner",
    ).dropna()
    out.index = pd.to_datetime(out.index).tz_localize(None)
    out.index.name = "date"

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(cache_path)
    return out


def load_local_market_data(path: str | Path) -> pd.DataFrame:
    """Load a date-indexed CSV containing columns SPY and VIX."""
    out = pd.read_csv(path, index_col=0, parse_dates=True)
    missing = {"SPY", "VIX"} - set(out.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    return out[["SPY", "VIX"]].dropna().sort_index()
