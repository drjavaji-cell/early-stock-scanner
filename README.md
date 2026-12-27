# Early Trend Scanner — NSE

A mobile-friendly Streamlit web app that scans NSE stocks for *possible early trend development* before a confirmed breakout.

## Run locally
1. Install Python 3.10 or newer.
2. Open a terminal in this folder.
3. Run:
   ```bash
   pip install -r requirements.txt
   streamlit run app.py
   ```
4. Open the URL shown by Streamlit. On an Android phone, you can use the same URL if the phone and computer are on the same Wi-Fi, or deploy it to Streamlit Community Cloud for access from anywhere.

## What it checks
- Price relative to 20/50/200-day moving averages
- Whether the 20-day moving average is rising
- RSI momentum zone
- Recent volume expansion
- Proximity to 20/55-day highs without being too extended
- 20/60-session price momentum
- Relative strength versus Nifty 50
- Liquidity penalty and ATR-based illustrative risk levels

## Important limitations
- This is a screening heuristic, not a trained or validated prediction model.
- It does not know the future and cannot guarantee which stock will rise or fall.
- Yahoo Finance data may be delayed, incomplete, rate-limited, or unavailable for some NSE symbols.
- The all-NSE list is fetched from a public NSE CSV endpoint; if unavailable, the app falls back to a Nifty 500 list.
- Corporate actions, results, block deals, pledging, governance, and news are not yet included.
- Validate the strategy with historical out-of-sample backtests and paper trading before risking money.

## Suggested next development phase
Add a point-in-time backtesting engine with transaction costs, survivorship-bias controls, benchmark comparison, and walk-forward validation. Only after this should score bands be calibrated into empirical probabilities.
