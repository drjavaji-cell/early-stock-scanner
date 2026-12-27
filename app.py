import io
import time
import warnings
from datetime import datetime

import numpy as np
import pandas as pd
import requests
import streamlit as st
import yfinance as yf

warnings.filterwarnings("ignore")

st.set_page_config(page_title="Early Trend Scanner | NSE", page_icon="📈", layout="wide")
st.title("📈 Early Trend Scanner — NSE")
st.caption("Finds stocks showing possible accumulation and early momentum before a confirmed breakout. Research tool only; not a buy/sell guarantee.")

NSE_LIST_URL = "https://archives.nseindia.com/content/equities/EQUITY_L.csv"
NIFTY500_URL = "https://raw.githubusercontent.com/wnsgl/indian-stock-market-data/main/NIFTY500.csv"

@st.cache_data(ttl=86400, show_spinner=False)
def get_symbols(universe):
    headers = {"User-Agent": "Mozilla/5.0", "Accept": "text/csv,*/*"}
    if universe == "All NSE stocks":
        try:
            r = requests.get(NSE_LIST_URL, headers=headers, timeout=20)
            r.raise_for_status()
            df = pd.read_csv(io.BytesIO(r.content))
            col = next((c for c in df.columns if c.strip().upper() == "SYMBOL"), None)
            if col:
                return sorted(set(df[col].dropna().astype(str).str.strip() + ".NS"))
        except Exception:
            pass
        st.warning("NSE's public symbol file could not be reached. Falling back to the Nifty 500 list.")
    try:
        r = requests.get(NIFTY500_URL, headers=headers, timeout=20)
        r.raise_for_status()
        df = pd.read_csv(io.BytesIO(r.content))
        col = next((c for c in df.columns if "symbol" in c.lower() or "ticker" in c.lower()), df.columns[0])
        vals = df[col].dropna().astype(str).str.strip()
        vals = vals.apply(lambda x: x if x.endswith(".NS") else x + ".NS")
        return sorted(set(vals))
    except Exception:
        return ["RELIANCE.NS","HDFCBANK.NS","ICICIBANK.NS","INFY.NS","TCS.NS",
                "BHARTIARTL.NS","LT.NS","SBIN.NS","TATAMOTORS.NS","JIOFIN.NS",
                "HFCL.NS","M&M.NS","SUNPHARMA.NS","TRENT.NS","BEL.NS"]

def flatten_columns(df):
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    return df

@st.cache_data(ttl=1800, show_spinner=False)
def download_data(symbols, period="1y"):
    chunks = []
    batch_size = 60
    for i in range(0, len(symbols), batch_size):
        batch = symbols[i:i+batch_size]
        try:
            raw = yf.download(batch, period=period, interval="1d", group_by="ticker",
                              auto_adjust=True, progress=False, threads=True)
            if raw is None or raw.empty:
                continue
            if isinstance(raw.columns, pd.MultiIndex):
                for sym in batch:
                    try:
                        d = raw[sym].dropna(how="all").copy()
                        if not d.empty:
                            d.columns = [str(c).title() for c in d.columns]
                            d["Symbol"] = sym.replace(".NS","")
                            chunks.append(d.reset_index())
                    except Exception:
                        continue
            elif len(batch) == 1:
                d = raw.dropna(how="all").copy()
                d["Symbol"] = batch[0].replace(".NS","")
                chunks.append(d.reset_index())
        except Exception:
            continue
    return chunks

def compute_indicators(d, nifty_close):
    d = d.copy().sort_values("Date")
    if len(d) < 100:
        return None
    c = pd.to_numeric(d["Close"], errors="coerce")
    h = pd.to_numeric(d["High"], errors="coerce")
    l = pd.to_numeric(d["Low"], errors="coerce")
    v = pd.to_numeric(d["Volume"], errors="coerce")
    d["SMA20"] = c.rolling(20).mean()
    d["SMA50"] = c.rolling(50).mean()
    d["SMA200"] = c.rolling(200).mean()
    delta = c.diff()
    gain = delta.clip(lower=0).ewm(alpha=1/14, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1/14, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    d["RSI"] = 100 - 100/(1+rs)
    tr = pd.concat([(h-l), (h-c.shift()).abs(), (l-c.shift()).abs()], axis=1).max(axis=1)
    d["ATR"] = tr.rolling(14).mean()
    d["Vol20"] = v.rolling(20).mean()
    d["Vol5"] = v.rolling(5).mean()
    d["High20"] = h.rolling(20).max()
    d["High55"] = h.rolling(55).max()
    d["Low20"] = l.rolling(20).min()
    d["SMA20_prev5"] = d["SMA20"].shift(5)
    d["Return20"] = c.pct_change(20)
    d["Return60"] = c.pct_change(60)
    d["RangePct"] = (d["High20"] - d["Low20"]) / c
    last = d.iloc[-1]
    if pd.isna(last["SMA50"]) or pd.isna(last["RSI"]) or pd.isna(last["ATR"]):
        return None

    score = 0
    reasons = []
    # Trend is improving, but price has not already broken far above resistance.
    if last["Close"] > last["SMA20"] > last["SMA50"]:
        score += 20; reasons.append("Price above rising 20/50 DMA")
    if last["SMA20"] > last["SMA20_prev5"]:
        score += 10; reasons.append("20 DMA rising")
    if 48 <= last["RSI"] <= 66:
        score += 15; reasons.append("RSI in early-momentum zone")
    elif 43 <= last["RSI"] < 48:
        score += 7
    if last["Vol5"] > last["Vol20"] * 1.15:
        score += 15; reasons.append("Recent volume expansion")
    if last["Close"] >= last["High20"] * 0.94 and last["Close"] < last["High20"] * 1.005:
        score += 15; reasons.append("Near 20-day resistance, not extended")
    elif last["Close"] >= last["High55"] * 0.94 and last["Close"] < last["High55"] * 1.005:
        score += 10; reasons.append("Approaching 55-day resistance")
    if last["Return20"] > 0 and last["Return60"] > 0:
        score += 10; reasons.append("Positive 1–3 month momentum")
    if last["Close"] > last["SMA200"]:
        score += 5; reasons.append("Above 200 DMA")
    # Penalise overheated / extended price action and weak liquidity.
    if last["RSI"] > 72:
        score -= 15; reasons.append("Overbought — penalty")
    if last["Close"] > last["SMA20"] + 2.5*last["ATR"]:
        score -= 15; reasons.append("Too extended from 20 DMA")
    avg_turnover = (c*v).rolling(20).mean().iloc[-1]
    if pd.isna(avg_turnover) or avg_turnover < 2_00_00_000:
        score -= 15; reasons.append("Low average traded value — liquidity penalty")
    if last["Close"] < last["SMA50"]:
        score -= 20
    # Relative strength vs Nifty (approximate matched-date comparison).
    rs_label = "N/A"
    if nifty_close is not None and len(nifty_close) > 60:
        try:
            nd = nifty_close.reindex(d["Date"]).ffill()
            nr20 = nd.pct_change(20).iloc[-1]
            if pd.notna(nr20) and pd.notna(last["Return20"]):
                if last["Return20"] > nr20:
                    score += 10; reasons.append("Outperforming Nifty over 20 sessions")
                    rs_label = "Outperforming"
                else:
                    rs_label = "Underperforming"
        except Exception:
            pass

    score = int(max(0, min(100, score)))
    entry = float(last["Close"])
    stop = max(0.0, entry - 1.5*float(last["ATR"]))
    target = entry + 2.5*float(last["ATR"])
    dist = (float(last["High20"])-entry)/entry*100
    return {
        "Stock": str(last["Symbol"]), "Score": score, "Last close": round(entry,2),
        "RSI": round(float(last["RSI"]),1), "Volume ratio": round(float(last["Vol5"]/last["Vol20"]),2) if last["Vol20"] else np.nan,
        "20 DMA": round(float(last["SMA20"]),2), "50 DMA": round(float(last["SMA50"]),2),
        "Distance to 20D high %": round(max(0,dist),2),
        "Relative strength": rs_label, "Indicative stop": round(stop,2),
        "Indicative target": round(target,2), "Reasons": "; ".join(reasons)
    }

with st.sidebar:
    st.header("Scanner settings")
    universe = st.selectbox("Stock universe", ["All NSE stocks", "Nifty 500"])
    min_score = st.slider("Minimum early-trend score", 30, 90, 60, 5)
    max_stocks = st.selectbox("Maximum results", [25, 50, 100, 200], index=1)
    st.caption("Daily candles; data is delayed and may be incomplete. Avoid illiquid stocks.")

if st.button("🔍 Scan for early movers", type="primary", use_container_width=True):
    with st.spinner("Loading stock universe and market data. A broad NSE scan can take several minutes..."):
        symbols = get_symbols(universe)
        nifty = yf.download("^NSEI", period="1y", interval="1d", auto_adjust=True, progress=False)
        nifty_close = nifty["Close"].dropna() if not nifty.empty else None
        all_data = download_data(symbols)
        results = []
        progress = st.progress(0)
        for i, d in enumerate(all_data):
            try:
                row = compute_indicators(d, nifty_close)
                if row:
                    results.append(row)
            except Exception:
                pass
            if i % 10 == 0:
                progress.progress(min(1.0, (i+1)/max(1,len(all_data))))
        progress.progress(1.0)
    if not results:
        st.error("No usable data returned. Check your internet connection or try again later.")
    else:
        out = pd.DataFrame(results).sort_values("Score", ascending=False)
        candidates = out[out["Score"] >= min_score].head(max_stocks)
        st.subheader(f"Potential early movers — {len(candidates)} candidates")
        st.caption(f"Scanned data for {len(all_data)} symbols. Updated: {datetime.now().strftime('%d %b %Y, %H:%M')}")
        if candidates.empty:
            st.info("No stocks met this score threshold today. That is a valid result—do not lower the threshold just to force trades.")
        else:
            st.dataframe(candidates, use_container_width=True, hide_index=True)
            st.download_button("Download candidate report (CSV)", candidates.to_csv(index=False).encode("utf-8"),
                               "early_trend_candidates.csv", "text/csv")
            st.markdown("### Why these stocks appeared")
            for _, r in candidates.head(10).iterrows():
                st.markdown(f"**{r['Stock']} — score {r['Score']}/100**  \n{r['Reasons']}")
        with st.expander("Show all scanned stocks"):
            st.dataframe(out, use_container_width=True, hide_index=True)
        st.warning("A high score means the chart currently matches the scanner's early-trend pattern. It is not a statistically validated probability of rising. Confirm fundamentals, corporate announcements, liquidity and broad-market conditions before acting.")

st.divider()
st.markdown("**How the early-mover score works:** improving 20/50-day trend, rising 20 DMA, RSI in a constructive zone, recent volume expansion, proximity to resistance without a large breakout, positive 1–3 month momentum, and relative strength versus Nifty. Overbought, extended or illiquid stocks are penalised.")
st.caption("Version 1.0 • Educational research tool • Not investment advice")
