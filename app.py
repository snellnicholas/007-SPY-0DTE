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
    .header-container {
        background: linear-gradient(90deg, #0e1117 0%, #1a1f2e 100%);
        padding: 20px 10px 10px 10px;
        border-bottom: 2px solid #00ff88;
        margin-bottom: 10px;
        text-align: center;
    }
    .header-title {
        font-size: 2.2rem;
        font-weight: 700;
        margin: 0;
        letter-spacing: 1px;
    }
    .header-title span {
        color: #00ff88;
    }
    .header-tagline {
        font-size: 0.95rem;
        color: #aaa;
        margin-top: 4px;
        margin-bottom: 0;
    }
    .ticker-wrapper {
        overflow: hidden;
        background-color: #1a1a1a;
        border-radius: 8px;
        margin: 12px 0 15px 0;
        padding: 8px 0;
    }
    .ticker-bar {
        display: inline-block;
        white-space: nowrap;
        animation: scroll 40s linear infinite;
        font-size: 14px;
    }
    .ticker-item {
        display: inline-block;
        margin-right: 30px;
    }
    @keyframes scroll {
        0% { transform: translateX(0); }
        100% { transform: translateX(-50%); }
    }
    .price-card {
        background-color: #1a1f2e;
        border-radius: 12px;
        padding: 20px;
        margin: 10px 0 20px 0;
        text-align: center;
    }
    .big-price {
        font-size: 3rem;
        font-weight: 700;
        margin: 0;
    }
    .price-change {
        font-size: 1.3rem;
        font-weight: 600;
        margin-top: 4px;
    }
    .catalyst-alert {
        background-color: #2a1a1a;
        border-left: 4px solid #ffaa00;
        padding: 8px 12px;
        margin: 6px 0;
        border-radius: 4px;
    }
</style>
""", unsafe_allow_html=True)

# Custom header
st.markdown("""
<div class="header-container">
    <div class="header-title">0DTE <span>LEVELS</span></div>
    <div class="header-tagline">Key Levels • Bias • Entry Zones • Catalysts</div>
</div>
""", unsafe_allow_html=True)

# Top 10 SPY holdings + Bitcoin
ticker_map = {
    "Bitcoin": "BTC-USD",
    "Apple": "AAPL",
    "Microsoft": "MSFT",
    "Nvidia": "NVDA",
    "Amazon": "AMZN",
    "Meta": "META",
    "Google": "GOOGL",
    "Berkshire": "BRK-B",
    "Broadcom": "AVGO",
    "JPMorgan": "JPM",
    "Tesla": "TSLA"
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
            results[name] = {"price": price, "change": change, "pct": pct, "symbol": symbol}
        except:
            results[name] = {"price": None, "change": 0, "pct": 0, "symbol": symbol}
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

ticker_html = f'''
<div class="ticker-wrapper">
    <div class="ticker-bar">{ticker_content}{ticker_content}</div>
</div>
'''

st.markdown(ticker_html, unsafe_allow_html=True)

# Main ticker selection (Bitcoin added)
main_ticker = st.selectbox("Select Ticker for Levels", ["SPY", "QQQ", "IWM", "XSP", "STRL", "BTBT", "BTC-USD"], index=0)

# Fetch main data
@st.cache_data(ttl=30)
def fetch_data(symbol):
    data = yf.download(symbol, period="1d", interval="5m", progress=False, prepost=False)
    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)
    return data.dropna()

data = fetch_data(main_ticker)
if data.empty:
    st.error("Failed to fetch data.")
    st.stop()

# Calculate daily change for the main ticker
try:
    main_info = yf.Ticker(main_ticker).fast_info
    current_price = main_info.last_price
    prev_close = main_info.previous_close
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

# Big price card
st.markdown(f"""
<div class="price-card">
    <div class="big-price">${current_price:.2f}</div>
    <div class="price-change" style="color:{change_color};">{change_sign}{day_change:.2f} ({change_sign}{day_pct:.2f}%) {arrow} today</div>
</div>
""", unsafe_allow_html=True)

# Indicators and levels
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

col1, col2, col3 = st.columns(3)
col1.metric("Bias", bias)
col2.metric("vs VWAP", "Above" if last_close > last_vwap else "Below")
col3.metric("EMA Cross", "Fast > Slow" if last_ema_fast > last_ema_slow else "Fast < Slow")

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

# Different guidance for Bitcoin vs stocks/ETFs
if main_ticker == "BTC-USD":
    st.subheader("Bitcoin / Perps Guidance")
    bullish_entry = min(last_vwap, last_ema_fast, pdl if pdl else last_vwap)
    bearish_entry = max(last_vwap, last_ema_fast, pdh if pdh else last_vwap)
    st.markdown(f"""
    - **Bias:** {bias}
    - **Long / Buy Zone (Spot or Long Perp):** Near ${bullish_entry:.2f} (support / VWAP / EMA). Look for bounce with volume.
    - **Short / Sell Zone (Short Perp):** Near ${bearish_entry:.2f} (resistance / VWAP / EMA). Look for rejection with volume.
    - **Strong Long Setup:** Price holding above VWAP and both EMAs.
    - **Strong Short Setup:** Price holding below VWAP and both EMAs.
    - **Perps Note:** Watch funding rates. High positive funding can favor shorts on strength; high negative funding can favor longs on weakness.
    - **Risk Management:** Use tight stops just beyond the entry zone. Perps have no expiration but funding and liquidation risk apply.
    """)
else:
    # Standard 0DTE options guidance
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

# News / Catalysts section
st.subheader("Recent News & Catalysts")

catalyst_keywords = ["fed", "rate", "inflation", "cpi", "war", "geopolitical", "earnings", "guidance", "jobs", "unemployment", "recession", "stimulus"]

@st.cache_data(ttl=300)
def get_news(symbol):
    try:
        news = yf.Ticker(symbol).news
        return news[:8] if news else []
    except:
        return []

news_items = get_news(main_ticker)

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
    st.info("No recent news available for this ticker.")

st.caption(f"Last update: {data.index[-1]} | Auto-refreshes every 60 seconds | Not financial advice.")