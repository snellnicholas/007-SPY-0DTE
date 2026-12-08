import streamlit as st
import yfinance as yf
import pandas as pd
from streamlit_autorefresh import st_autorefresh

st.set_page_config(page_title="0DTE Key Levels", layout="wide")

st_autorefresh(interval=60000, key="datarefresh")

st.markdown("""
<style>
    .stApp { background-color: #0e1117; color: #fafafa; }
    h1, h2, h3, p, .stMarkdown { color: #fafafa !important; }
</style>
""", unsafe_allow_html=True)

# Ticker dropdown
ticker = st.selectbox("Select Ticker", ["SPY", "QQQ", "IWM", "XSP"], index=0)

st.title(f"{ticker} 0DTE Key Levels")

@st.cache_data(ttl=30)
def fetch_data(symbol):
    data = yf.download(symbol, period="1d", interval="5m", progress=False, prepost=False)
    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)
    return data.dropna()

data = fetch_data(ticker)
if data.empty:
    st.error("Failed to fetch data.")
    st.stop()

data['EMA_Fast'] = data['Close'].ewm(span=9, adjust=False).mean()
data['EMA_Slow'] = data['Close'].ewm(span=21, adjust=False).mean()
typical = (data['High'] + data['Low'] + data['Close']) / 3
data['VWAP'] = (typical * data['Volume']).cumsum() / data['Volume'].cumsum()

data['Date'] = data.index.date
daily = data.groupby('Date').agg({'High': 'max', 'Low': 'min'})
pdh = pdl = None
if len(daily) > 1:
    prev = daily.iloc[-2]
    pdh, pdl = prev['High'], prev['Low']

last_close = data['Close'].iloc[-1]
last_ema_fast = data['EMA_Fast'].iloc[-1]
last_ema_slow = data['EMA_Slow'].iloc[-1]
last_vwap = data['VWAP'].iloc[-1]

bullish = last_close > last_ema_fast > last_ema_slow and last_close > last_vwap
bias = "BULLISH" if bullish else "BEARISH" if last_close < last_ema_slow else "NEUTRAL"
bias_color = {"BULLISH": "#00ff88", "BEARISH": "#ff4444", "NEUTRAL": "#ffaa00"}[bias]

col1, col2, col3, col4 = st.columns(4)
col1.metric("Last Price", f"${last_close:.2f}")
col2.metric("Bias", bias)
col3.metric("vs VWAP", "Above" if last_close > last_vwap else "Below")
col4.metric("EMA Cross", "Fast > Slow" if last_ema_fast > last_ema_slow else "Fast < Slow")

st.markdown(f"<h2 style='color:{bias_color}; text-align:center;'>Short-term Bias: {bias}</h2>", unsafe_allow_html=True)

st.subheader("Key Levels")
levels = []
if pdh:
    levels.append({"Level": "Previous Day High (PDH)", "Price": f"${pdh:.2f}", "Type": "Resistance"})
    levels.append({"Level": "Previous Day Low (PDL)", "Price": f"${pdl:.2f}", "Type": "Support"})
levels.append({"Level": "VWAP", "Price": f"${last_vwap:.2f}", "Type": "Dynamic"})
levels.append({"Level": "EMA 9", "Price": f"${last_ema_fast:.2f}", "Type": "Dynamic"})
levels.append({"Level": "EMA 21", "Price": f"${last_ema_slow:.2f}", "Type": "Dynamic"})

st.dataframe(pd.DataFrame(levels), use_container_width=True)

# Suggested entry prices
bullish_entry = min(last_vwap, last_ema_fast, pdl if pdl else last_vwap)
bearish_entry = max(last_vwap, last_ema_fast, pdh if pdh else last_vwap)

st.subheader("Entry Guidance for 0DTE")
st.markdown(f"""
- **Bias:** {bias}
- **Bullish Entry Zone:** Near ${bullish_entry:.2f} (support / VWAP / EMA area). Look for bounce with volume.
- **Bearish Entry Zone:** Near ${bearish_entry:.2f} (resistance / VWAP / EMA area). Look for rejection with volume.
- **Strong Bullish Setup:** Price holding above VWAP and both EMAs.
- **Strong Bearish Setup:** Price holding below VWAP and both EMAs.
- **Risk Management:** 0DTE decays fast. Use tight stops just beyond the entry zone.
""")

st.caption(f"Last update: {data.index[-1]} | Auto-refreshes every 60 seconds | Not financial advice.")