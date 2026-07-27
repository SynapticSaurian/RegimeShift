# RegimeShift: Tactical Asset Allocation via Hidden Markov Models

## What This Is

Most portfolios pick weights once and never change them. 60% stocks, 40%
bonds, rebalance yearly, hope for the best. This project builds something
different: a system that watches market data, infers what "mood" the market
is in, and shifts the portfolio accordingly. When markets are calm, go heavy
on equities. When volatility spikes and gold starts outperforming, rotate to
safety.

The two core components are a Hidden Markov Model that detects market regimes,
and a convex optimiser (CVXPY) that picks the best weights for whatever regime
we're currently in. The hard part — and where most implementations fail — is
making sure the system never peeks at future data when making past decisions.

---

## Results

| Metric | HMM Gross | HMM Net | 60/40 | Equal Weight |
|---|---|---|---|---|
| Ann. Return | 4.14% | 3.95% | 4.17% | 4.87% |
| Ann. Volatility | 11.01% | 11.02% | 13.49% | 10.53% |
| Sharpe Ratio | -0.08 | -0.10 | -0.06 | -0.01 |
| Sortino Ratio | -0.11 | -0.13 | -0.08 | -0.02 |
| Max Drawdown | -26.93% | -26.99% | -24.05% | -21.23% |
| Calmar Ratio | 0.15 | 0.15 | 0.17 | 0.23 |
| Ann. Turnover | 251.1% | 251.1% | N/A | N/A |

**Test period:** 2017-04-05 → 2024-05-31

The test window covers two brutal events — the COVID crash (2020) and the
Fed rate hike cycle (2022), where bonds and equities fell simultaneously and
eliminated the usual diversification benefit. The clearest win is on
volatility: 11% vs 13.5% for 60/40 with similar returns. The regime system
is reducing risk during stress periods even when it can't fully escape them.

---

## How It Works

**Features** — six trailing-window signals fed into the HMM: realised
volatility (vol_21d), momentum at two horizons (mom_21d, mom_63d), VIX
level, gold-vs-equity return spread, and bond-vs-equity return spread. The
cross-asset spreads were critical — without them the HMM couldn't separate
Bull from Bear.

**Regime detection** — Gaussian HMM with 3 hidden states. States are labelled
Bull/Bear/Crisis by mean volatility rank after each fit. Five random seeds per
fit, best log-likelihood kept, to avoid state collapse from bad initialisation.

**Walk-forward validation** — HMM refitted every 21 days on an expanding
window. The scaler is also fit on training data only. Regime label on day t
never uses data from day t+1 onward. Weights shifted forward one day before
computing returns — decision today, execution tomorrow.

**Optimisation** — per-regime CVXPY problem:
- Bull: maximise risk-adjusted return
- Bear: minimise variance, equity ≤ 40%
- Crisis: minimise variance, equity ≤ 10%, gold ≥ 30%

Transaction costs (7.5 bps one-way) penalised inside the objective.

---

## Regime Breakdown (OOS)

| Regime | Days | % of time |
|---|---|---|
| Bear | 1213 | 67.4% |
| Crisis | 336 | 18.7% |
| Bull | 252 | 14.0% |

Transition matrix diagonals all above 0.96 — regimes are sticky, as expected.

---

## Assets

| Ticker | Description |
|---|---|
| INDY | iShares MSCI India ETF — NSE large-cap proxy |
| GLD | SPDR Gold ETF — safe haven |
| TLT | iShares 20yr Treasury ETF — risk-off bonds |
| ^VIX | CBOE VIX — feature input only, not traded |

---

## Running the Code

```bash
pip install numpy pandas matplotlib yfinance scipy hmmlearn cvxpy scikit-learn
git clone https://github.com/SynapticSaurian/regime-shift.git
cd regime-shift
jupyter notebook regime_shift.ipynb
```

Run cells top to bottom. Walk-forward loop takes 5–10 minutes. A pre-saved
`regime_series.csv` is included so Phase 5 loads instantly. To regenerate
from scratch, delete `regime_series.csv` and re-run Phase 3.

---

## Key Parameters

| Parameter | Value |
|---|---|
| Data | Yahoo Finance, 2015-01-01 to 2024-06-01 |
| Min training window | 504 days |
| Refit frequency | 21 trading days |
| HMM states | 3 (full covariance) |
| Seeds per refit | 5 |
| Transaction cost | 7.5 bps one-way |
| Risk-free rate | 5% annualised |

---

## Files

```
regime-shift/
├── Code.ipynb     # Full pipeline
├── regime_series.csv      # Saved regime labels
└── README.md
```
