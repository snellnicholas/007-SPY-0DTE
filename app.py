import streamlit as st
import yfinance as yf
import pandas as pd
from streamlit_autorefresh import st_autorefresh
import numpy as np

st.set_page_config(page_title="The Hedge - Commodities", layout="wide")

st_autorefresh(interval=60000, key="datarefresh")

st.markdown("""
<style>
    .stApp { background-color: #0e1117; color: #fafafa; }
    h1, h2, h3, p, .stMarkdown { color: #fafafa !important; }
    .header-container {
        background: linear-gradient(90deg, #0e1117 0%, #1a1f2e 100%);
        padding: 20px 10px 10px 10px;
        border-bottom: 2px solid #00ff88;
        margin-bottom: 10px;
        text-align: center;
    }
    .header-title {
        font-size: 2.4rem;
        font-weight: 700;
        margin: 0;
        letter-spacing: 1px;
    }
    .header-title span { color: #00ff88; }
    .header-tagline { font-size: 0.95rem; color: #aaa; margin-top: 4px; margin-bottom: 0; }
    .ticker-wrapper { overflow: hidden; background-color: #1a1a1a; border-radius: 8px; margin: 12px 0 15px 0; padding: 8px 0; }
    .ticker-bar { display: inline-block; white-space: nowrap; animation: scroll 40s linear infinite; font-size: 14px; }
    .ticker-item { display: inline-block; margin-right: 30px; }
    @keyframes scroll { 0% { transform: translateX(0); } 100% { transform: translateX(-50%); } }
    .price-card { background-color: #1a1f2e; border-radius: 12px; padding: 20px; margin: 10px 0 20px 0; text-align: center; }
    .big-price { font-size: 3rem; font-weight: 700; margin: 0; }
    .price-change { font-size: 1.3rem; font-weight: 600; margin-top: 4px; }
    .catalyst-alert { background-color: #2a1a1a; border-left: 4px solid #ffaa00; padding: 8px 12px; margin: 6px 0; border-radius: 4px; }
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="header-container">
    <div class="header-title">The <span>Hedge</span> Commodities</div>
    <div class="header-tagline">Grains • Levels • WASDE Bias • Relative Value</div>
</div>
""", unsafe_allow_html=True)

# Scrolling ticker - front months
ticker_map = {
    "Corn": "ZC=F",
    "Soybeans": "ZS=F",
    "Soy Meal": "ZM=F",
    "Soy Oil": "ZL=F",
    "Wheat": "ZW=F",
    "Ethanol": "ZE=F"
}

@st.cache_data(ttl=60)
def get_ticker_data(symbols):
    results = {}
    for name, symbol in symbols.items():
        try:
            ticker = yf.Ticker(symbol)
            info = ticker.fast_info
            price = info.last_price
            prev = info.previous_close
            change = price - prev if prev else 0
            pct = (change / prev * 100) if prev else 0
            results[name] = {"price": price, "change": change, "pct": pct}
        except:
            results[name] = {"price": None, "change": 0, "pct": 0}
    return results

ticker_data = get_ticker_data(ticker_map)

ticker_content = ""
for name, data in ticker_data.items():
    if data["price"] is None:
        ticker_content += f'<span class="ticker-item">{name}: N/A</span>'
        continue
    color = "#00ff88" if data["change"] >= 0 else "#ff4444"
    sign = "+" if data["change"] >= 0 else ""
    ticker_content += f'<span class="ticker-item" style="color:{color};">{name}: ${data["price"]:.2f} ({sign}{data["pct"]:.2f}%)</span>'

st.markdown(f'''
<div class="ticker-wrapper">
    <div class="ticker-bar">{ticker_content}{ticker_content}</div>
</div>
''', unsafe_allow_html=True)

# Selectors
col1, col2 = st.columns(2)
with col1:
    commodity = st.selectbox("Commodity", ["Corn", "Soybeans", "Soybean Meal", "Soybean Oil", "Wheat", "Ethanol"])
with col2:
    month_code = st.selectbox("Contract Month", ["Z", "H", "K", "N", "U", "X"], index=0)

# Map to yfinance symbol (approximate front or selected month)
symbol_map = {
    "Corn": "ZC",
    "Soybeans": "ZS",
    "Soybean Meal": "ZM",
    "Soybean Oil": "ZL",
    "Wheat": "ZW",
    "Ethanol": "ZE"
}
base = symbol_map[commodity]
# Simple front-month style for demo (expand with real month codes later)
yf_symbol = f"{base}=F"

# Fetch data
@st.cache_data(ttl=30)
def fetch_data(symbol):
    data = yf.download(symbol, period="1d", interval="5m", progress=False, prepost=False)
    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)
    return data.dropna()

data = fetch_data(yf_symbol)
if data.empty:
    st.error("Failed to fetch data for this contract.")
    st.stop()

# Price card
try:
    info = yf.Ticker(yf_symbol).fast_info
    current_price = info.last_price
    prev_close = info.previous_close
    day_change = current_price - prev_close
    day_pct = (day_change / prev_close * 100) if prev_close else 0
except:
    current_price = data['Close'].iloc[-1]
    prev_close = data['Open'].iloc[0]
    day_change = current_price - prev_close
    day_pct = (day_change / prev_close * 100) if prev_close else 0

change_color = "#00ff88" if day_change >= 0 else "#ff4444"
change_sign = "+" if day_change >= 0 else ""
arrow = "▲" if day_change >= 0 else "▼"

st.markdown(f"""
<div class="price-card">
    <div class="big-price">${current_price:.2f}</div>
    <div class="price-change" style="color:{change_color};">{change_sign}{day_change:.2f} ({change_sign}{day_pct:.2f}%) {arrow} today</div>
</div>
""", unsafe_allow_html=True)

# Technicals
data['EMA_Fast'] = data['Close'].ewm(span=9, adjust=False).mean()
data['EMA_Slow'] = data['Close'].ewm(span=21, adjust=False).mean()
typical = (data['High'] + data['Low'] + data['Close']) / 3
data['VWAP'] = (typical * data['Volume']).cumsum() / data['Volume'].cumsum()

or_bars = min(6, len(data))
or_high = data['High'].iloc[:or_bars].max()
or_low = data['Low'].iloc[:or_bars].min()

avg_volume = data['Volume'].mean()
rvol = data['Volume'].iloc[-1] / avg_volume if avg_volume > 0 else 1

poc_idx = data['Volume'].idxmax()
poc_price = data.loc[poc_idx, 'Close']

data['TR'] = np.maximum(data['High'] - data['Low'], 
                        np.maximum(abs(data['High'] - data['Close'].shift(1)), 
                                   abs(data['Low'] - data['Close'].shift(1))))
atr = data['TR'].rolling(14).mean().iloc[-1] if len(data) > 14 else data['TR'].mean()
supertrend_upper = current_price + (atr * 2)
supertrend_lower = current_price - (atr * 2)

last_close = data['Close'].iloc[-1]
last_ema_fast = data['EMA_Fast'].iloc[-1]
last_ema_slow = data['EMA_Slow'].iloc[-1]
last_vwap = data['VWAP'].iloc[-1]

bullish = last_close > last_ema_fast > last_ema_slow and last_close > last_vwap
bias = "BULLISH" if bullish else "BEARISH" if last_close < last_ema_slow else "NEUTRAL"
bias_color = {"BULLISH": "#00ff88", "BEARISH": "#ff4444", "NEUTRAL": "#ffaa00"}[bias]

st.markdown(f"<h2 style='color:{bias_color}; text-align:center;'>Short-term Bias: {bias}</h2>", unsafe_allow_html=True)

st.subheader("Key Levels")
levels = [
    {"Level": "Opening Range High", "Price": f"${or_high:.2f}", "Type": "Resistance"},
    {"Level": "Opening Range Low", "Price": f"${or_low:.2f}", "Type": "Support"},
    {"Level": "VWAP", "Price": f"${last_vwap:.2f}", "Type": "Dynamic"},
    {"Level": "EMA 9", "Price": f"${last_ema_fast:.2f}", "Type": "Dynamic"},
    {"Level": "EMA 21", "Price": f"${last_ema_slow:.2f}", "Type": "Dynamic"},
    {"Level": "Point of Control (POC)", "Price": f"${poc_price:.2f}", "Type": "Volume"},
    {"Level": "Supertrend Upper", "Price": f"${supertrend_upper:.2f}", "Type": "ATR"},
    {"Level": "Supertrend Lower", "Price": f"${supertrend_lower:.2f}", "Type": "ATR"},
]
st.dataframe(pd.DataFrame(levels), use_container_width=True)
st.metric("Relative Volume", f"{rvol:.2f}x")

# WASDE Bias placeholder
st.subheader("WASDE Bias (Placeholder)")
st.info("WASDE data integration coming. Latest report bias will appear here once CSV parsing is added.")

# Relative Value tool
st.subheader("Relative Value Tool")
st.caption("Enter the price of a non-exchange traded commodity to compare against the selected CME contract.")
user_price = st.number_input("Non-exchange price ($/unit)", min_value=0.0, value=0.0, step=1.0)
if user_price > 0:
    ratio = user_price / current_price if current_price > 0 else 0
    st.write(f"**Ratio vs {commodity}:** {ratio:.2f}x")
    st.write(f"**Difference:** ${user_price - current_price:.2f}")

# News
st.subheader("Recent News & Catalysts")
catalyst_keywords = ["weather", "drought", "flood", "hurricane", "rain", "export", "tariff", "china", "brazil", "ukraine", "trade", "wasde", "usda", "crop"]

@st.cache_data(ttl=300)
def get_news(symbol):
    try:
        return yf.Ticker(symbol).news[:8] if yf.Ticker(symbol).news else []
    except:
        return []

news_items = get_news(yf_symbol)
if news_items:
    for item in news_items:
        title = item.get("title") or (item.get("content") or {}).get("title") or "No title"
        publisher = item.get("publisher") or ((item.get("content") or {}).get("provider") or {}).get("displayName", "")
        link = item.get("link") or ((item.get("content") or {}).get("clickThroughUrl") or {}).get("url", "#")
        title_lower = str(title).lower()
        is_catalyst = any(kw in title_lower for kw in catalyst_keywords)
        if is_catalyst:
            st.markdown(f'<div class="catalyst-alert"><strong>⚠️ {title}</strong><br><small>{publisher}</small></div>', unsafe_allow_html=True)
        else:
            st.markdown(f"- [{title}]({link}) — {publisher}")
else:
    st.info("No recent news available.")

st.caption(f"Last update: {data.index[-1]} | Auto-refreshes every 60 seconds | Not financial advice.")