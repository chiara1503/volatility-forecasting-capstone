# Forecasting Equity Volatility with Machine Learning
### Economic value for a volatility-targeting S&P 500 portfolio — AI for Finance Capstone (Type A)

This project tests whether machine-learning forecasts of SPY volatility (random forest, LightGBM with and without monotonic constraints, LSTM, forecast ensemble) beat classical models (Naive, EWMA, HAR, HAR-X, GJR-GARCH). It measures the gain both statistically and in economic terms, through a volatility-targeting portfolio.

## How to reproduce
**Google Colab (recommended):** [Open the notebook in Colab](https://colab.research.google.com/github/chiara1503/volatility-forecasting-capstone/blob/main/AI_Finance_Capstone_Volatility.ipynb), then choose *Runtime → Run all*. It takes about 15–30 minutes on a free Colab CPU (`FAST_MODE = True`, the setting used for the manuscript).

**Locally:**
```bash
git clone https://github.com/chiara1503/volatility-forecasting-capstone.git
cd volatility-forecasting-capstone
pip install -r requirements.txt
jupyter nbconvert --to notebook --execute AI_Finance_Capstone_Volatility.ipynb
```

**Data.** The exact data used in the manuscript (SPY, ^VIX and ^IRX from Yahoo Finance, 2000-01-03 to 2025-11-28) is saved in `data/raw_spy_vix_irx.csv`. The notebook loads this file, from the local folder or directly from this repository when opened in Colab, so every run reproduces the reported numbers even if Yahoo revises its history. All random seeds are fixed.

The notebook in this repository already contains the outputs of the run reported in the manuscript, so the results can be read without running it.

## Map from manuscript to code
Each table and figure in the manuscript is written by one notebook section:

| Manuscript item | File | Notebook section |
|---|---|---|
| Table 1 – Forecast accuracy (QLIKE, RMSE, MZ R², DM tests vs HAR and HAR-X) | `results/table1_forecast_accuracy.csv` | 6 |
| Table 2 – Economic value (Sharpe, drawdown, turnover, risk tracking, ΔCE) | `results/table2_economic_value.csv` | 7 |
| Table 3 – Block-bootstrap CIs for Sharpe differences | `results/table3_sharpe_bootstrap.csv` | 7.1 |
| Table 4 – Loss by VIX regime | `results/table4_qlike_by_regime_vs_har.csv` | 8.1 |
| Table 5 – Sensitivity to leverage cap and costs | `results/table5_sensitivity.csv` | 9 |
| Table 6 – Performance by market episode | `results/table6_episodes.csv` | 9.1 |
| Table 7 – Scorecard against pre-specified success criteria | `results/table7_success_scorecard.csv` | 10.1 |
| Annex – Hyperparameters chosen by time-series CV each year | `results/training_diagnostics.csv` | 5 |
| Annex – ADF stationarity tests; software versions | `results/adf_tests.csv`, `results/environment_versions.csv` | 3.1, 0 |
| Figures 1–5 – EDA, backtest, loss by year, 2008/2020 episodes, SHAP | `figures/fig1…fig5.png` | 3.1, 7, 8 |

Runtime: about 5–10 minutes on a Colab CPU. Set `RUN_LSTM = False` for a quick run of about 2 minutes.

## Repository structure
```
├── AI_Finance_Capstone_Volatility.ipynb   # full pipeline, run top to bottom
├── requirements.txt
├── data/raw_spy_vix_irx.csv               # cached raw data (created on first run)
├── results/                               # tables used in the manuscript
└── figures/                               # figures used in the manuscript
```

## Methodology in one paragraph
Daily variance is estimated from OHLC prices (Garman–Klass plus the squared overnight return). The target is the log of the average variance over the next 5 trading days. Seven models are evaluated in an expanding-window walk-forward design: they are refitted each January from 2008 to 2025, with a 5-day embargo between training and test data. Hyperparameters are re-tuned at every refit on training data only, using purged time-series CV for LightGBM and an embargoed validation block for the LSTM. Forecast accuracy is assessed with QLIKE and Diebold–Mariano tests. Economic value is assessed with a 15%-target volatility-targeting strategy that includes 2 bps transaction costs and financing at the T-bill rate. Results are reported as Sharpe ratio, risk-tracking error and certainty-equivalent return (γ = 5).

## Use of generative AI
I used Claude to help me write and debug the code, draft the manuscript and slides. I ran the analysis myself and reviewed all results.
