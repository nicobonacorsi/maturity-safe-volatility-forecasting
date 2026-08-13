# Data

By default the experiment downloads:

- **SPY** adjusted daily prices;
- **CBOE VIX** daily closes (`^VIX`);

through `yfinance`, then caches the merged series in `data/spy_vix.csv`.

You can instead provide your own date-indexed CSV:

```text
date,SPY,VIX
...
```

and run:

```bash
python run_experiment.py --data data/my_spy_vix.csv
```

Third-party raw market data are intentionally not committed.
