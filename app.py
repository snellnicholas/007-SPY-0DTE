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
    .watermark-bull {
        position: fixed;
        top: 10%;
        right: 2%;
        width: 320px;
        opacity: 0.07;
        pointer-events: none;
        z-index: -1;
    }
    .watermark-bear {
        position: fixed;
        bottom: 5%;
        left: 2%;
        width: 320px;
        opacity: 0.07;
        pointer-events: none;
        z-index: -1;
    }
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

# Watermarks
st.markdown('<img src="grok_1796742854991.jpg" class="watermark-bull">', unsafe_allow_html=True)
st.markdown('<img src="grok_1796742858615.jpg" class="watermark-bear">', unsafe_allow_html=True)

# Custom header
st.markdown("""
<div class="header-container">
    <div class="header-title">0DTE <span>LEVELS</span></div>
    <div class="header-tagline">Key Levels • Bias • Entry Zones • Catalysts</div>
</div>
""", unsafe_allow_html=True)

# Top 10 SPY holdings
ticker_map = {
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

# Main ticker selection
main_ticker = st.selectbox("Select Ticker for Levels", ["SPY", "QQQ", "IWM",