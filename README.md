# Stock Risk Analyzer

A Streamlit app that analyzes portfolio risk using historical stock returns from Yahoo Finance.

## Features

- **Portfolio holdings** — editable table with weight % per ticker
- **CSV import** — weights (`ticker,weight_pct`) or shares (`ticker,shares`)
- **Portfolio metrics** — VaR (95%), Max Drawdown, Sharpe Ratio, Beta vs a chosen benchmark
- **Charts** — cumulative returns, rolling volatility, correlation heatmap
- **Cached data** — market data refreshes hourly, not on every widget change

## Quick start

```bash
pip install -r requirements.txt
streamlit run app.py
```

Open http://localhost:8501 in your browser.

## CSV formats

**Weights:**

```csv
ticker,weight_pct
AAPL,40
MSFT,30
GOOGL,30
```

**Shares** (weights computed from latest prices at import):

```csv
ticker,shares
AAPL,50
MSFT,30
VTI,100
```

Accepted column aliases: `symbol`, `weight`, `allocation`, `quantity`, `qty`.

## Metrics

| Metric | Meaning |
|--------|---------|
| **VaR (95%)** | Typical bad-day loss (5th percentile of daily returns) |
| **Max Drawdown** | Largest peak-to-trough decline in the period |
| **Sharpe Ratio** | Risk-adjusted return (annualized, vs 4.5% risk-free rate) |
| **Beta** | Sensitivity vs benchmark (SPY, QQQ, etc.) |

## Running tests

```bash
pip install pytest
pytest tests/ -v
```

## Deploy (Streamlit Community Cloud)

1. Push this repo to GitHub
2. Go to [share.streamlit.io](https://share.streamlit.io)
3. Connect the repo and set **Main file path** to `app.py`

## Disclaimer

Historical risk metrics only — not financial advice. Past performance does not guarantee future results.
