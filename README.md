# Maturity-Safe Distributional Volatility Forecasting

**Nicolò Bonacorsi — Independent Quantitative Research**

A distributional volatility-forecasting and risk-control pipeline designed
around a simple constraint that is easy to violate in overlapping-horizon
problems:

> a 22-day forecast error does not exist until its 22-day target has matured.

The project combines six variance experts, online Hedge aggregation, an
interlaced residual calibration scheme for a 90% upper variance forecast, and a
next-day SPY volatility controller.

## Target

At forecast origin \(t\),
\[
RV^{(22)}_{t,+}
=
\frac{252}{22}\sum_{j=1}^{22} r_{t+j}^2.
\]

This target is deliberately **forward** 22 trading days. Therefore, at origin
\(t\), the newest legally observable training loss comes from origin \(t-22\).

## Six experts

The library contains:

1. **ridge VIX** — ridge regression for log forward variance using log VIX
   implied variance;
2. **ridge HAR** — ridge regression using
   \(\log RV^{(5)}_t,\log RV^{(22)}_t,\log RV^{(66)}_t\);
3. **expanded ridge** — VIX + HAR + EWMA + relative volatility-spread state
   variables;
4. **raw VIX variance**
   \[
   v_t^{\rm VIX}=(VIX_t/100)^2;
   \]
5. **trailing 22-day realized variance**;
6. **EWMA variance**
   \[
   \hat v_t
   =
   \lambda\hat v_{t-1}
   +(1-\lambda)252r_t^2,\qquad \lambda=0.94.
   \]

The three ridge experts forecast on the log scale and use **Duan smearing** to
return to variance units.

## Maturity-safe Hedge

Expert loss is QLIKE,
\[
\ell(y,\hat y)
=
\frac{y}{\hat y}
-\log\!\frac{y}{\hat y}
-1,
\]
capped at
\[
L=4.738868.
\]

Only **mature** 22-day outcomes update the expert scores. With \(K=6\) experts
and at most the latest \(n_t\le504\) mature losses,
\[
\eta_t
=
\sqrt{\frac{8\log K}{n_tL^2}},
\qquad
\pi_{k,t}
=
\frac{\exp(-\eta_t C_{k,t})}
{\sum_m\exp(-\eta_t C_{m,t})}.
\]

The point forecast is the Hedge-weighted variance forecast.

## 90% upper variance forecast

Define the log residual
\[
e_s=\log\frac{RV^{(22)}_{s,+}}{\widehat v_s}.
\]

Origins are partitioned into **22 interlaced streams** by \(s\bmod22\). Within
one stream, 22-day targets do not overlap. At origin \(t\), calibration uses
only the latest **63 mature residuals from the same stream**, computes
\[
q_t=Q_{0.90}(e_s),
\]
and reports
\[
U_t=\widehat v_t e^{q_t}.
\]

This is the distributional forecast used by the controller.

## SPY controller

The origin-\(t\) signal is
\[
\ell_t
=
{\rm clip}
\left(
\frac{0.12}{\sqrt{U_t}},
0.2,
1.5
\right),
\]
and is applied to the **next trading day's** SPY return. Turnover costs are
charged at **1 bp** per absolute unit change in leverage.

## Archived research-run results

Out-of-sample, 2013–2026:

| Metric | Result |
|---|---:|
| Forecast origins | **3,381** |
| log-RMSE vs VIX-implied variance | **14.9% lower** |
| QLIKE vs VIX-implied variance | **3.3% lower** |
| HAC test on squared log-error differential | **p < 0.001** |
| 90% upper-forecast coverage | **89.0%** |
| SPY controller annualized volatility | **8.3%** |
| Controller excess-return Sharpe | **0.84** |
| Maximum drawdown | **11.6%** |
| Transaction costs | **1 bp** |

Reference values are stored in `results/reference_results.json`. Exact reruns
can differ with historical data revisions and development-period model
specification.

## Repository structure

```text
.
├── config.py
├── run_experiment.py
├── src/
│   ├── data.py
│   ├── features.py
│   ├── experts.py
│   ├── hedge.py
│   ├── calibration.py
│   ├── evaluation.py
│   └── controller.py
├── tests/
├── data/
└── results/
```

## Run

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python run_experiment.py
```

Or use a local `SPY,VIX` CSV:

```bash
python run_experiment.py --data data/my_spy_vix.csv
```

## Tests

```bash
pytest -q
```

The tests directly audit the two main leakage risks: future 22-day targets
cannot alter today's Hedge weights, and unmatured residuals cannot alter
today's upper-forecast calibration. A separate test checks that the controller
uses the forecast only on the next day.

This repository is research code, not investment advice.
