import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

# ── PAGE CONFIG ──────────────────────────────────────────────
st.set_page_config(page_title="Stock Market Analyzer", page_icon="📈", layout="wide")

st.title("📈 Stock Market Analyzer")
st.caption("Live data from Yahoo Finance  ·  Linear Regression Prediction  ·  RSI Analysis")
st.divider()

# ── SIDEBAR: USER INPUTS ─────────────────────────────────────
with st.sidebar:
    st.header("⚙️ Settings")
    ticker    = st.text_input("Ticker Symbol", value="AAPL").upper().strip()
    period    = st.selectbox("Time Period", ["1mo", "3mo", "6mo", "1y", "2y", "5y"], index=2)
    price_col = st.selectbox("Price Type", ["Close", "Open", "High", "Low"], index=0)
    fetch     = st.button("🔄 Fetch Data", use_container_width=True)
    st.divider()
    st.caption("Enter any valid stock ticker e.g. AAPL, TSLA, MSFT, AMZN")

# ── NEW CACHED DATA FETCHING ─────────────────────────────────
@st.cache_data(ttl=3600)  # Saves data for 1 hour to prevent IP blocks
def get_clean_data(ticker, period):
    stock = yf.Ticker(ticker)
    df = stock.history(period=period).reset_index()
    
    # Fix for 2026 yfinance Multi-Index columns
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
        
    return df, stock.info

# ── UPDATED FETCH LOGIC ──────────────────────────────────────
if fetch or "data" not in st.session_state:
    with st.spinner(f"Fetching {ticker} data..."):
        try:
            df, info = get_clean_data(ticker, period)
            
            if df.empty:
                st.error(f"No data found for '{ticker}'. Yahoo is currently blocking this request.")
                st.stop()
            
            st.session_state.data   = df
            st.session_state.info   = info
            st.session_state.ticker = ticker
            st.session_state.period = period
            st.session_state.pcol   = price_col
        except Exception as e:
            if "Too Many Requests" in str(e) or "429" in str(e):
                st.error("🚨 Yahoo Finance is temporarily blocking the Streamlit server.")
                st.info("💡 **FIX:** Wait 5-10 minutes for the block to reset, or try a different ticker.")
            else:
                st.error(f"Error: {e}")
            st.stop()

# Assign variables from session state
df   = st.session_state.data
info = st.session_state.info
pcol = st.session_state.pcol
sym  = st.session_state.ticker

# ── CALCULATIONS ─────────────────────────────────────────────
prices          = df[pcol]
df["MA20"]      = prices.rolling(20).mean()
df["MA50"]      = prices.rolling(50).mean()
df["Change"]    = prices.diff()
df["PctChange"] = prices.pct_change() * 100
df["RSI"]       = 100 - (100 / (1 + (
                    prices.diff().clip(lower=0).rolling(14).mean() /
                    (-prices.diff().clip(upper=0)).rolling(14).mean()
                  )))

volatility  = prices.std()
avg_change  = df["Change"].mean()
last_price  = prices.iloc[-1]
daily_chg   = df["Change"].iloc[-1]

# Linear Regression
x        = np.arange(len(prices)).reshape(-1, 1)
model    = LinearRegression().fit(x, prices)
future_x = np.arange(len(prices), len(prices) + 30).reshape(-1, 1)
pred     = model.predict(future_x)
std_err  = np.std(prices - model.predict(x))

# ── COMPANY NAME + METRICS ───────────────────────────────────
st.subheader(f"{sym}  —  {info.get('longName', sym)}")

m1, m2, m3, m4, m5 = st.columns(5)
m1.metric("Current Price",  f"${last_price:.2f}",  f"${daily_chg:+.2f} today")
m2.metric("Volatility",     f"{volatility:.2f}")
m3.metric("Avg Daily Chg",  f"{avg_change:+.2f}")
m4.metric("Period High",    f"${prices.max():.2f}")
m5.metric("Period Low",     f"${prices.min():.2f}")

st.divider()

# ── CANDLESTICK CHART + MOVING AVERAGES ──────────────────────
st.subheader("🕯️ Price Chart  —  Candlestick + Moving Averages")
fig_candle, ax = plt.subplots(figsize=(12, 4))
dates = np.arange(len(df))
for i, (_, row) in enumerate(df.iterrows()):
    color = "green" if row["Close"] >= row["Open"] else "red"
    ax.plot([i, i], [row["Low"], row["High"]], color=color, linewidth=0.8)
    ax.bar(i, abs(row["Close"] - row["Open"]),
           bottom=min(row["Open"], row["Close"]),
           color=color, width=0.6)
ax.plot(dates, df["MA20"], color="blue",   linewidth=1.5, label="20-Day MA")
ax.plot(dates, df["MA50"], color="orange", linewidth=1.5, label="50-Day MA")
ax.legend()
plt.tight_layout()
st.pyplot(fig_candle)
plt.close(fig_candle)

# ── DAILY CHANGE + PERCENT CHANGE ────────────────────────────
col1, col2 = st.columns(2)
with col1:
    st.subheader("📊 Daily Price Change")
    colors = ["green" if v >= 0 else "red" for v in df["Change"]]
    fig_chg, ax = plt.subplots(figsize=(6, 3))
    ax.bar(dates, df["Change"], color=colors)
    plt.tight_layout()
    st.pyplot(fig_chg)
    plt.close(fig_chg)

with col2:
    st.subheader("📊 Daily % Change")
    colors2 = ["green" if v >= 0 else "red" for v in df["PctChange"]]
    fig_pct, ax = plt.subplots(figsize=(6, 3))
    ax.bar(dates, df["PctChange"], color=colors2)
    plt.tight_layout()
    st.pyplot(fig_pct)
    plt.close(fig_pct)

# ── RSI CHART ────────────────────────────────────────────────
st.subheader("📉 RSI  —  Relative Strength Index  (14-Day)")
fig_rsi, ax = plt.subplots(figsize=(12, 2.8))
ax.plot(dates, df["RSI"], color="purple", linewidth=2, label="RSI")
ax.axhline(70, color="red",   linestyle="--", linewidth=1)
ax.axhline(30, color="green", linestyle="--", linewidth=1)
ax.set_ylim(0, 100)
plt.tight_layout()
st.pyplot(fig_rsi)
plt.close(fig_rsi)
st.caption("🔴 Above 70 = possibly overbought  ·  🟢 Below 30 = possibly oversold")

# ── LINEAR REGRESSION PREDICTION ─────────────────────────────
st.subheader("🔮 Linear Regression  —  30-Day Price Prediction")
future_dates  = pd.date_range(df["Date"].iloc[-1], periods=31, freq="B")[1:]
future_x_plot = np.arange(len(df), len(df) + 30)

fig_pred, ax = plt.subplots(figsize=(12, 3.8))
ax.plot(dates, prices, color="blue", linewidth=2, label="Historical Price")
ax.plot(future_x_plot, pred, color="green", linewidth=2, linestyle="dotted", label="Prediction")
ax.fill_between(future_x_plot, pred - std_err, pred + std_err,
                color="green", alpha=0.1, label="Confidence Band")
ax.legend()
plt.tight_layout()
st.pyplot(fig_pred)
plt.close(fig_pred)

trend = "▲ Upward" if pred[-1] > last_price else "▼ Downward"
st.markdown(f"**Predicted Trend:** {trend}  ·  "
            f"Predicted price in 30 days: **${pred[-1]:.2f}** ·  "
            f"Current: **${last_price:.2f}**")

# ── PREDICTION TABLE ─────────────────────────────────────────
st.divider()
st.subheader("📋 Predicted Values  —  Next 30 Trading Days")
pred_df = pd.DataFrame({
    "Date":            future_dates.strftime("%b %d, %Y"),
    "Predicted Price": [f"${v:.2f}" for v in pred],
    "Δ vs Current":    [f"{'▲' if v > last_price else '▼'} ${abs(v - last_price):.2f}"
                        for v in pred]
})
st.dataframe(pred_df, use_container_width=True, hide_index=True)
