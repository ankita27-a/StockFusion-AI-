# StockFusion AI
**Hybrid Stock Trend Prediction, Financial News Sentiment Analysis, Portfolio Risk Intelligence, Mutual Funds & IPO Tracker**

## Architecture & Project Structure
```text
stockfusion-ai/
├── app.py                      # Auth, dedicated Logout screen, 13-item sidebar, scrolling market ticker
├── views.py                    # All 12 analytical pages with multi-layer caching
├── requirements.txt            # Python dependencies
├── README.md                   # Setup, usage & architecture documentation
├── .env.example                # Optional Finnhub API key template
├── stockfusion.db              # SQLite database (users, holdings, watchlist, settings, model_runs)
├── .streamlit/
│   └── config.toml             # Streamlit UI theme configuration
├── core/
│   ├── __init__.py
│   ├── utils.py                # Env loader, logger, retry helper, Indian/International symbol catalogs
│   ├── data.py                 # Live Yahoo Finance & Finnhub fetchers + backend CSV store (data/)
│   ├── db.py                   # SQLite persistence & safe schema migrations
│   ├── features.py             # SMA/EMA, Bollinger Bands, ATR, VWAP, Pivot Points, Technical Consensus
│   ├── models.py               # Baseline, Linear Regression, Random Forest & Hybrid sentiment models
│   ├── portfolio.py            # Live valuation (Day P&L, Return %, Weights) & historical risk (VaR, Sharpe, MDD)
│   ├── sentiment.py            # FinBERT (lazy cached) + Financial Lexicon fallback, daily & company aggregation
│   ├── mutual_funds.py         # AMFI / MFapi.in live & historical NAVs, category comparison, SIP & Lump-Sum
│   └── ipo.py                  # NSE India public IPO feed & verified IPO archive
├── data/
│   ├── market_history/         # 38 verified 3Y historical OHLCV CSVs (Indian + US stocks & indices)
│   ├── news_history/           # Verified financial headlines CSV archive
│   ├── mutual_funds/           # AMFI schemes snapshot, historical NAVs & flagship performance summary CSVs
│   ├── ipo/                    # Verified Indian IPO records from NSE India Public API
│   └── reference/              # Tracked stock & index directory (symbols.csv)
└── tests/
    └── test_core.py            # Automated unit & edge-case tests
```

## Setup & Run Instructions

### Windows PowerShell
```powershell
cd stockfusion-ai
python -m venv .venv
.venv\Scripts\Activate.ps1        # If blocked: Set-ExecutionPolicy -Scope Process Bypass
pip install -r requirements.txt
streamlit run app.py
```

### Linux / macOS
```bash
cd stockfusion-ai
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

### Optional API Key Configuration
Yahoo Finance market prices, Yahoo Finance news, AMFI/MFapi mutual funds, and NSE IPO feeds work out of the box **without any API keys**.
To optionally enrich live company news with Finnhub:
1. Copy `.env.example` to `.env`
2. Set `FINNHUB_API_KEY=your_actual_key`

## Automated Tests
```powershell
python tests/test_core.py
```
