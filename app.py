import html
import math
import re
from datetime import date
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import streamlit as st
import yfinance as yf
from streamlit_autorefresh import st_autorefresh

try:
    import plotly.graph_objects as go
except ImportError:  # chart is optional
    go = None

st.set_page_config(page_title="The Hedge", layout="wide")

# ----------------------------------------------------------------------------
# Sidebar settings
# ----------------------------------------------------------------------------
OPTIONS_MODE = "Options (0DTE / intraday)"
STOCK_MODE = "Stocks (3+ month holds)"

st.sidebar.header("Settings")
# Mode is chosen by the radio under the page header (key="mode"); read last run's value here.
mode = st.session_state.get("mode", OPTIONS_MODE)
if mode == OPTIONS_MODE:
    refresh_s = st.sidebar.slider("Auto-refresh (seconds)", 15, 300, 60, step=15)
    interval = st.sidebar.selectbox("Bar interval", ["1m", "5m", "15m"], index=1)
    or_minutes = st.sidebar.selectbox("Opening range (minutes)", [15, 30, 60], index=1)
    atr_mult = st.sidebar.number_input("ATR band multiple", 0.5, 5.0, 2.0, step=0.5)
    stop_mult = st.sidebar.number_input("Stop distance (x ATR beyond level)", 0.1, 2.0, 0.5, step=0.1)
    risk_dollars = st.sidebar.number_input("Max risk per trade ($)", 10, 100000, 100, step=10)
    opt_delta = st.sidebar.number_input("Option delta (for sizing)", 0.05, 1.0, 0.5, step=0.05)
else:
    refresh_s, interval, or_minutes = 300, "5m", 30
    atr_mult, stop_mult, risk_dollars, opt_delta = 2.0, 0.5, 100, 0.5

st_autorefresh(interval=refresh_s * 1000, key="datarefresh")

INTERVAL_MIN = {"1m": 1, "5m": 5, "15m": 15}[interval]

# ----------------------------------------------------------------------------
# Styling
# ----------------------------------------------------------------------------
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
    .header-title { font-size: 2.4rem; font-weight: 700; margin: 0; letter-spacing: 1px; }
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
    .news-item { margin: 6px 0; }
    .conviction { border-radius: 10px; padding: 14px 16px; margin: 12px 0; line-height: 1.5; }
    .conviction.bull { background: #0f2a1c; border: 2px solid #00ff88; }
    .conviction.bear { background: #2a1214; border: 2px solid #ff4444; }
    .conviction .cv-head { display: flex; align-items: center; gap: 12px; }
    .conviction .cv-arrow { font-size: 3rem; line-height: 1; font-weight: 800; }
    .conviction.bull .cv-arrow, .conviction.bull .cv-title { color: #00ff88 !important; }
    .conviction.bear .cv-arrow, .conviction.bear .cv-title { color: #ff4444 !important; }
    .conviction .cv-title { font-size: 1.3rem; font-weight: 800; }
    .conviction .cv-sub { color: #cfd6e6 !important; font-size: 0.85rem; }
    .conviction ul { margin: 8px 0 0 0; padding-left: 20px; }
    .conviction li { color: #fafafa !important; margin: 3px 0; }
    .conviction .cv-caution { color: #ffcc66 !important; font-size: 0.85rem; margin-top: 8px; }
    a { color: #00ff88 !important; }
    /* Alerts: set both background and text so they look the same in any theme */
    div[data-testid="stAlert"] {
        background-color: #2a2414 !important;
        border-left: 4px solid #ffaa00;
        border-radius: 8px;
    }
    div[data-testid="stAlert"] p,
    div[data-testid="stAlert"] div,
    div[data-testid="stAlert"] span { color: #ffe9b0 !important; }
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="header-container">
    <div class="header-title">The <span>Hedge</span></div>
    <div class="header-tagline">Levels • Bias • Entries • Catalysts</div>
</div>
""", unsafe_allow_html=True)

st.radio("Mode", [OPTIONS_MODE, STOCK_MODE], key="mode", horizontal=True,
         label_visibility="collapsed")

# ----------------------------------------------------------------------------
# Data helpers
# ----------------------------------------------------------------------------
# Top SPY holdings (display name -> symbol). Edit this one dict to change both
# the scrolling strip and the dropdown.
TOP_SPY_HOLDINGS = {
    "Apple": "AAPL", "Microsoft": "MSFT", "Nvidia": "NVDA", "Amazon": "AMZN",
    "Meta": "META", "Google": "GOOGL", "Berkshire": "BRK-B", "Broadcom": "AVGO",
    "JPMorgan": "JPM", "Tesla": "TSLA",
}
TICKER_MAP = {"Bitcoin": "BTC-USD", **TOP_SPY_HOLDINGS}

CORE_TICKERS = ["SPY", "QQQ", "IWM", "XSP", "STRL", "BTBT", "BTC-USD"]
SYMBOL_NAMES = {sym: name for name, sym in TOP_SPY_HOLDINGS.items()}
DROPDOWN_OPTIONS = CORE_TICKERS + list(TOP_SPY_HOLDINGS.values())

# Yahoo uses a caret for index symbols
YF_SYMBOL = {"XSP": "^XSP"}


def _fetch_quote(symbol):
    """Plain function (no Streamlit calls) so it is safe to run in threads."""
    try:
        fi = yf.Ticker(symbol).fast_info
        price, prev = fi.last_price, fi.previous_close
        if price is None or prev is None or pd.isna(price) or pd.isna(prev):
            return None
        return {"price": float(price), "prev": float(prev)}
    except Exception:
        return None


@st.cache_data(ttl=60)
def get_ticker_strip(items):
    names = [n for n, _ in items]
    symbols = [s for _, s in items]
    with ThreadPoolExecutor(max_workers=8) as ex:
        quotes = list(ex.map(_fetch_quote, symbols))
    return dict(zip(names, quotes))


@st.cache_data(ttl=15)
def get_quote(symbol):
    return _fetch_quote(symbol)


@st.cache_data(ttl=30)
def fetch_bars(symbol, bar_interval):
    # 5 days so we always have the previous session for PDH/PDL/fibs and
    # time-of-day relative volume.
    df = yf.download(symbol, period="5d", interval=bar_interval,
                     progress=False, prepost=False, auto_adjust=False)
    if df is None or df.empty:
        return pd.DataFrame()
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    return df.dropna(subset=["Open", "High", "Low", "Close"])


@st.cache_data(ttl=120)
def get_options_snapshot(symbol):
    try:
        t = yf.Ticker(symbol)
        expiries = t.options
        if not expiries:
            return None
        chain = t.option_chain(expiries[0])
        return {"expiry": expiries[0], "calls": chain.calls, "puts": chain.puts}
    except Exception:
        return None


@st.cache_data(ttl=300)
def get_news(symbol):
    try:
        news = yf.Ticker(symbol).news
        return news[:8] if news else []
    except Exception:
        return []


CATALYST_RE = re.compile(
    r"\b(fed|fomc|rates?|inflation|cpi|ppi|tariffs?|war|geopolitic\w*|earnings|guidance|"
    r"jobs|payrolls|unemployment|recession|stimulus)\b", re.IGNORECASE)


def render_news(symbol):
    st.subheader("Recent News & Catalysts")
    news_items = get_news(symbol)
    if news_items:
        for item in news_items:
            content = item.get("content") or {}
            title = item.get("title") or content.get("title") or "No title"
            publisher = item.get("publisher") or (content.get("provider") or {}).get("displayName", "")
            link = item.get("link") or (content.get("clickThroughUrl") or {}).get("url") \
                or (content.get("canonicalUrl") or {}).get("url") or ""
            safe_title, safe_pub = html.escape(str(title)), html.escape(str(publisher))
            if link.startswith(("http://", "https://")):
                safe_title = f'<a href="{html.escape(link, quote=True)}" target="_blank" rel="noopener">{safe_title}</a>'
            if CATALYST_RE.search(str(title)):
                st.markdown(f'<div class="catalyst-alert"><strong>⚠️ {safe_title}</strong><br><small>{safe_pub}</small></div>',
                            unsafe_allow_html=True)
            else:
                st.markdown(f'<div class="news-item">{safe_title} — <small>{safe_pub}</small></div>',
                            unsafe_allow_html=True)
    else:
        st.info("No recent news available for this ticker.")


# ----------------------------------------------------------------------------
# Stock mode (position trades, 3+ month holds, daily bars)
# ----------------------------------------------------------------------------
def _num(x):
    try:
        v = float(x)
        return v if np.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def _f2(v):
    return "n/a" if v is None or pd.isna(v) else f"{v:,.2f}"


def _fmt_big(x):
    x = _num(x)
    if x is None:
        return "n/a"
    for unit, div in (("T", 1e12), ("B", 1e9), ("M", 1e6)):
        if abs(x) >= div:
            return f"${x / div:.2f}{unit}"
    return f"${x:,.0f}"


def _fmt_pct(x):
    x = _num(x)
    return "n/a" if x is None else f"{x * 100:.1f}%"


def _fmt_x(x):
    x = _num(x)
    return "n/a" if x is None else f"{x:.1f}"


def render_conviction(direction, title, drivers, cautions, fine_print):
    """Highlighted high-conviction box. direction: 'bull' or 'bear'."""
    arrow = "▲" if direction == "bull" else "▼"
    li = "".join(f"<li>{html.escape(d)}</li>" for d in drivers)
    caut = "".join(f"<div class='cv-caution'>⚠️ {html.escape(c)}</div>" for c in cautions)
    st.markdown(
        f"<div class='conviction {direction}'>"
        f"<div class='cv-head'><div class='cv-arrow'>{arrow}</div>"
        f"<div><div class='cv-title'>{html.escape(title)}</div>"
        f"<div class='cv-sub'>Why this alert fired:</div></div></div>"
        f"<ul>{li}</ul>{caut}"
        f"<div class='cv-sub' style='margin-top:8px;'>{html.escape(fine_print)}</div></div>",
        unsafe_allow_html=True)


def show_table(df):
    try:
        st.dataframe(df, width="stretch", hide_index=True)
    except TypeError:  # older Streamlit
        st.dataframe(df, use_container_width=True, hide_index=True)


def show_plotly(fig):
    try:
        st.plotly_chart(fig, width="stretch")
    except TypeError:  # older Streamlit
        st.plotly_chart(fig, use_container_width=True)


@st.cache_data(ttl=600)
def fetch_daily(symbol):
    df = yf.download(symbol, period="2y", interval="1d", progress=False, auto_adjust=False)
    if df is None or df.empty:
        return pd.DataFrame()
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    return df.dropna(subset=["Open", "High", "Low", "Close"])


@st.cache_data(ttl=3600)
def get_stock_info(symbol):
    out = {}
    try:
        info = yf.Ticker(symbol).info or {}
        for k in ("longName", "sector", "industry", "marketCap", "trailingPE", "forwardPE",
                  "revenueGrowth", "profitMargins", "earningsGrowth", "targetMeanPrice",
                  "targetLowPrice", "targetHighPrice", "recommendationKey",
                  "numberOfAnalystOpinions"):
            out[k] = info.get(k)
    except Exception:
        pass
    try:
        cal = yf.Ticker(symbol).calendar
        if isinstance(cal, dict):
            dates = [pd.Timestamp(x).date() for x in (cal.get("Earnings Date") or [])]
            dates = [x for x in dates if x >= date.today()]
            if dates:
                out["next_earnings"] = min(dates)
    except Exception:
        pass
    return out


def compute_stock_indicators(df):
    d = df.copy()
    d["EMA21"] = d["Close"].ewm(span=21, adjust=False).mean()
    d["SMA50"] = d["Close"].rolling(50).mean()
    d["SMA200"] = d["Close"].rolling(200).mean()

    delta = d["Close"].diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    d["RSI"] = 100 - 100 / (1 + rs)

    macd = d["Close"].ewm(span=12, adjust=False).mean() - d["Close"].ewm(span=26, adjust=False).mean()
    d["MACD_Hist"] = macd - macd.ewm(span=9, adjust=False).mean()

    prev_c = d["Close"].shift(1)
    tr = pd.concat([d["High"] - d["Low"], (d["High"] - prev_c).abs(), (d["Low"] - prev_c).abs()], axis=1).max(axis=1)
    d["ATR"] = tr.ewm(alpha=1 / 14, adjust=False).mean()
    return d


def size_position(entry, stop, risk_budget, account):
    rps = entry - stop
    if rps <= 0 or entry <= 0:
        return None
    shares = math.floor(risk_budget / rps)
    max_shares = math.floor(account / entry)
    capped = shares > max_shares
    shares = max(0, min(shares, max_shares))
    return {"shares": shares, "value": shares * entry, "pct": shares * entry / account * 100,
            "loss": shares * rps, "capped": capped}


def render_stock_mode(symbol, account_size, risk_pct, stop_atr):
    daily = fetch_daily(symbol)
    if daily.empty or len(daily) < 60:
        st.error("Not enough daily price history for this ticker (need at least ~60 trading days).")
        return
    d = compute_stock_indicators(daily)
    last = d.iloc[-1]
    is_crypto_sym = symbol.endswith("-USD")
    info = {} if is_crypto_sym else get_stock_info(symbol)

    # Price card
    quote = get_quote(symbol)
    price = quote["price"] if quote else float(last["Close"])
    prev_close = quote["prev"] if quote else float(d["Close"].iloc[-2])
    chg = price - prev_close
    pct = chg / prev_close * 100 if prev_close else 0
    color = "#00ff88" if chg >= 0 else "#ff4444"
    sg = "+" if chg >= 0 else ""
    arrow = "▲" if chg >= 0 else "▼"
    name = info.get("longName") or symbol
    st.markdown(f"""
<div class="price-card">
    <div style="color:#aaa;">{html.escape(str(name))}</div>
    <div class="big-price">${price:.2f}</div>
    <div class="price-change" style="color:{color};">{sg}{chg:.2f} ({sg}{pct:.2f}%) {arrow} today</div>
</div>
""", unsafe_allow_html=True)

    # Indicators
    ema21 = float(last["EMA21"])
    sma50, sma200 = float(last["SMA50"]), float(last["SMA200"])
    sma200_prev = float(d["SMA200"].iloc[-21]) if len(d) > 21 else np.nan
    rsi, hist = float(last["RSI"]), float(last["MACD_Hist"])
    atr = float(last["ATR"])
    if not np.isfinite(atr) or atr <= 0:
        atr = float((d["High"] - d["Low"]).tail(14).mean())
    hi52, lo52 = float(d["High"].tail(252).max()), float(d["Low"].tail(252).min())
    off_high = price / hi52 - 1
    swing_low = float(d["Low"].tail(20).min())

    # Relative strength vs SPY (6 months)
    rs6 = None
    if symbol != "SPY":
        bench = fetch_daily("SPY")
        if len(bench) > 130 and len(d) > 130:
            rs6 = float(d["Close"].iloc[-1] / d["Close"].iloc[-127]
                        - bench["Close"].iloc[-1] / bench["Close"].iloc[-127])

    # Accumulation: volume on up days vs down days (last 50 bars)
    t = d.tail(50)
    chg50 = t["Close"].diff()
    up_v, dn_v = t.loc[chg50 > 0, "Volume"].sum(), t.loc[chg50 < 0, "Volume"].sum()
    vol_ratio = float(up_v / dn_v) if dn_v > 0 and up_v > 0 else None

    def na(*vals):
        return any(v is None or pd.isna(v) for v in vals)

    checks = [
        ("Price above 200-day SMA", None if na(sma200) else price > sma200,
         f"${price:.2f} vs ${_f2(sma200)}"),
        ("50-day SMA above 200-day SMA", None if na(sma50, sma200) else sma50 > sma200,
         f"${_f2(sma50)} vs ${_f2(sma200)}"),
        ("200-day SMA rising (vs 1 month ago)", None if na(sma200, sma200_prev) else sma200 > sma200_prev,
         f"${_f2(sma200)} vs ${_f2(sma200_prev)}"),
        ("Price above 50-day SMA", None if na(sma50) else price > sma50, f"${price:.2f} vs ${_f2(sma50)}"),
        ("Within 15% of 52-week high", off_high >= -0.15, f"{off_high * 100:.1f}% from high"),
        ("Beating SPY over 6 months", None if rs6 is None else rs6 > 0,
         "n/a" if rs6 is None else f"{rs6 * 100:+.1f} pts vs SPY"),
        ("MACD histogram positive", None if na(hist) else hist > 0, f"{hist:.2f}"),
        ("RSI(14) between 45 and 70", None if na(rsi) else 45 <= rsi <= 70, f"{_f2(rsi)}"),
        ("More volume on up days than down days", None if vol_ratio is None else vol_ratio > 1,
         "n/a" if vol_ratio is None else f"{vol_ratio:.2f}x (50 days)"),
    ]
    total = sum(1 for c in checks if c[1] is not None)
    score = sum(1 for c in checks if c[1] is True)
    ratio = score / total if total else 0
    uptrend_ok = checks[0][1] is True and checks[1][1] is True

    if uptrend_ok and ratio >= 0.75:
        rating = "STRONG SETUP"
    elif ratio >= 0.55:
        rating = "DEVELOPING"
    else:
        rating = "WEAK"
    rating_color = {"STRONG SETUP": "#00ff88", "DEVELOPING": "#ffaa00", "WEAK": "#ff4444"}[rating]

    ext50 = price / sma50 - 1 if not na(sma50) else 0
    near_support = min(abs(price - ema21), abs(price - sma50) if not na(sma50) else np.inf) <= 1.5 * atr
    if not uptrend_ok:
        setup = "NO CLEAN UPTREND – avoid or wait"
    elif (not na(rsi) and rsi > 70) or ext50 > 0.15:
        setup = "EXTENDED – wait for a pullback"
    elif price >= 0.98 * hi52:
        setup = "BREAKOUT ZONE – at or near 52-week high"
    elif near_support:
        setup = "PULLBACK – price near trend support"
    else:
        setup = "TREND INTACT – between support levels"

    # ---- Two strategies: trend following (buy strength) and buy the discount ----
    min_gap = 0.25 * atr
    hi60_prior = float(d["High"].iloc[-61:-1].max())  # recent breakout level (excludes today)
    ext_flag = (not na(rsi) and rsi > 70) or ext50 > 0.15

    def _anchor_below(level):
        c = [(n, v) for n, v in (("21-day EMA", ema21), ("50-day SMA", sma50), ("200-day SMA", sma200))
             if not na(v) and v <= level - min_gap]
        return max(c, key=lambda x: x[1]) if c else ("20-day swing low", min(swing_low, level - atr))

    # Strategy 1: trend following. All four trend conditions must hold.
    s1_conds = [("Above 50-day", checks[3][1]), ("Above 200-day", checks[0][1]),
                ("50-day above 200-day", checks[1][1]), ("200-day rising", checks[2][1])]
    s1_ok = all(ok is True for _, ok in s1_conds)
    s1 = None
    if s1_ok:
        s1_entry, s1_kind = (price, "market") if price > hi60_prior else (hi60_prior, "trigger")
        a_name, a_lvl = _anchor_below(s1_entry)
        s1 = {"entry": s1_entry, "kind": s1_kind,
              "stop": max(a_lvl - stop_atr * atr, 0.01), "anchor": f"the {a_name}"}

    # Strategy 2: buy the discount. Two ways to qualify:
    #  (a) deep value: price is below the 200-day SMA
    #  (b) healthy pullback: still above a rising 200-day SMA but 10%+ below the 52-week high
    discount = None if na(sma200) else price / sma200 - 1
    below_200 = discount is not None and discount < 0
    healthy_pullback = (discount is not None and not below_200
                        and checks[2][1] is True and off_high <= -0.10)
    s2_ok = below_200 or healthy_pullback
    low10 = float(d["Low"].tail(10).min())
    low_prev = float(d["Low"].iloc[-30:-10].min())
    lows20 = d["Low"].tail(20).reset_index(drop=True)
    days_since_low = len(lows20) - 1 - int(lows20.idxmin())
    vol50 = float(d["Volume"].tail(50).mean())
    rvol5 = float(d["Volume"].tail(5).mean()) / vol50 if vol50 > 0 else None
    up5 = price > float(d["Close"].iloc[-6])
    stab = [
        ("Higher low (last 10 days vs prior 20)", low10 > low_prev),
        ("Holding above the 20-day low (set 3+ days ago)", days_since_low >= 3 and price > swing_low),
        ("Volume picking up on the bounce", None if rvol5 is None else (rvol5 >= 1.0 and up5)),
    ]
    stab_score = sum(1 for _, ok in stab if ok is True)
    stabilizing = stab_score >= 2
    s2 = None
    if s2_ok:
        if below_200:
            lvl_name, lvl = "20-day low", swing_low
        else:
            c = [(n, v) for n, v in (("21-day EMA", ema21), ("50-day SMA", sma50), ("200-day SMA", sma200))
                 if not na(v) and v <= price - min_gap]
            lvl_name, lvl = max(c, key=lambda x: x[1]) if c else ("20-day low", swing_low)
        z_hi = min(lvl + 0.5 * atr, price)
        s2 = {"zone": (lvl, z_hi), "entry": z_hi, "stop": max(lvl - stop_atr * atr, 0.01),
              "level_name": lvl_name}

    s1_txt = "✅ qualifies" if s1_ok else "⛔ not triggered"
    if not s2_ok:
        s2_txt = "⛔ not triggered"
    elif stabilizing:
        s2_txt = "✅ qualifies (stabilizing)"
    else:
        s2_txt = "⚠️ qualifies (not stabilizing yet)"
    status_line = f"Trend-following: {s1_txt} · Buy-the-discount: {s2_txt}"
    status_color = "#00ff88" if (s1_ok or (s2_ok and stabilizing)) else "#ffaa00" if s2_ok else "#ff4444"

    if na(sma200):
        st.caption("Less than 200 trading days of history, so the 200-day checks are skipped.")

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Setup score", f"{score}/{total}")
    c2.metric("RSI(14)", _f2(rsi))
    c3.metric("From 52-wk high", f"{off_high * 100:.1f}%")
    c4.metric("Daily ATR", f"${atr:.2f}", f"{atr / price * 100:.1f}% of price", delta_color="off")
    c5.metric("Vs 50-day SMA", "n/a" if na(sma50) else f"{ext50 * 100:+.1f}%")
    st.markdown(f"<h2 style='color:{rating_color}; text-align:center; margin-bottom:0;'>{rating}</h2>"
                f"<p style='text-align:center; color:#aaa !important;'>{html.escape(setup)}</p>",
                unsafe_allow_html=True)
    st.markdown(f"<p style='text-align:center; color:{status_color} !important; font-weight:600;'>"
                f"{html.escape(status_line)}</p>", unsafe_allow_html=True)

    # High-conviction alert
    bull_ok = (s1_ok and not na(hist) and hist > 0 and not na(rsi) and 50 <= rsi <= 70 and not ext_flag
               and rs6 is not False and (rs6 is None or rs6 > 0) and (vol_ratio is None or vol_ratio > 1))
    bear_ok = (checks[0][1] is False and checks[1][1] is False and checks[2][1] is False and checks[3][1] is False
               and not na(hist) and hist < 0 and not na(rsi) and rsi < 50)
    if bull_ok:
        drv = [f"Full uptrend: price ${price:.2f} is above the 50-day (${_f2(sma50)}) and 200-day (${_f2(sma200)}), "
               f"the 50-day is above the 200-day, and the 200-day is rising",
               f"Momentum is positive: MACD histogram {hist:.2f}, RSI {_f2(rsi)} (strong but not overbought)",
               "Not stretched: RSI is under 70 and price is less than 15% above the 50-day"]
        if rs6 is not None:
            drv.append(f"Leading the market: {rs6 * 100:+.1f} points vs SPY over 6 months")
        if vol_ratio is not None:
            drv.append(f"Accumulation: {vol_ratio:.2f}x more volume on up days than down days (50 days)")
        caut = []
        _ne = info.get("next_earnings")
        if _ne and 0 <= (_ne - date.today()).days <= 21:
            caut.append(f"Earnings are {(_ne - date.today()).days} days away ({_ne}), which adds gap risk.")
        render_conviction("bull", "HIGH CONVICTION: BULLISH TREND", drv, caut,
                          "Trend and momentum can still turn. Size your position and use your stop. Not financial advice.")
    elif bear_ok:
        drv = [f"Full downtrend: price ${price:.2f} is below the 50-day (${_f2(sma50)}) and 200-day (${_f2(sma200)}), "
               f"the 50-day is below the 200-day, and the 200-day is falling",
               f"Momentum is negative: MACD histogram {hist:.2f}, RSI {_f2(rsi)}"]
        if rs6 is not None and rs6 < 0:
            drv.append(f"Lagging the market: {rs6 * 100:+.1f} points vs SPY over 6 months")
        render_conviction("bear", "HIGH CONVICTION: BEARISH TREND", drv,
                          ["RSI is below 30 (oversold), when sharp bounces are common."] if rsi < 30 else [],
                          "A bearish alert means avoid new long entries, not that the stock must keep falling. Not financial advice.")

    # Chart
    if go is not None:
        view = d.tail(252)
        fig = go.Figure()
        fig.add_trace(go.Candlestick(x=view.index, open=view["Open"], high=view["High"],
                                     low=view["Low"], close=view["Close"], name="Price"))
        fig.add_trace(go.Scatter(x=view.index, y=view["EMA21"], name="21 EMA", line=dict(width=1, color="#00bfff")))
        fig.add_trace(go.Scatter(x=view.index, y=view["SMA50"], name="50 SMA", line=dict(width=1.5, color="#ff9900")))
        fig.add_trace(go.Scatter(x=view.index, y=view["SMA200"], name="200 SMA", line=dict(width=1.5, color="#ff4444")))
        fig.add_hline(y=hi52, line=dict(width=1, dash="dash", color="#888"),
                      annotation_text="52-wk high", annotation_position="right")
        fig.update_layout(template="plotly_dark", height=480, margin=dict(l=10, r=10, t=10, b=10),
                          xaxis_rangeslider_visible=False, legend=dict(orientation="h"))
        if not is_crypto_sym:
            fig.update_xaxes(rangebreaks=[dict(bounds=["sat", "mon"])])
        show_plotly(fig)

    # Checklist
    st.subheader("Setup Checklist")
    show_table(pd.DataFrame([
        {"Check": label, "Result": "—" if ok is None else "✅" if ok else "❌", "Detail": detail}
        for label, ok, detail in checks
    ]))
    st.caption("Strong = in a confirmed uptrend and at least 75% of checks pass. These are daily-chart rules of thumb.")

    # Levels
    st.subheader("Key Levels")
    analyst_target = _num(info.get("targetMeanPrice"))
    lv = [("52-week high", hi52, "Resistance"), ("52-week low", lo52, "Support"),
          ("21-day EMA", ema21, "Trend support"), ("50-day SMA", sma50, "Trend support"),
          ("200-day SMA", sma200, "Major trend"), ("20-day swing low", swing_low, "Support")]
    if analyst_target:
        lv.append(("Analyst mean target", analyst_target, "Target"))
    ladder = [{"Level": n, "Price": v, "Type": k} for n, v, k in lv if not na(v)]
    ladder.append({"Level": "▶ CURRENT PRICE", "Price": price, "Type": "—"})
    ladder.sort(key=lambda x: x["Price"], reverse=True)
    show_table(pd.DataFrame([{
        "Level": r["Level"], "Price": f"${r['Price']:.2f}",
        "Dist %": "" if r["Type"] == "—" else f"{(r['Price'] / price - 1) * 100:+.1f}%",
        "Type": r["Type"]} for r in ladder]))

    # Earnings risk
    ne = info.get("next_earnings")
    if ne:
        days_to = (ne - date.today()).days
        if days_to <= 21:
            st.warning(f"Earnings in {days_to} days ({ne}). Holding through earnings adds gap risk. "
                       f"Consider waiting until after the report or sizing smaller.")
        else:
            st.caption(f"Next earnings: {ne} ({days_to} days away).")

    # Recommendation: two separate strategies
    st.subheader("Stock Recommendation (3+ month hold)")
    risk_budget = account_size * risk_pct / 100

    failed = [label for label, ok, _ in checks if ok is False]
    if failed:
        st.info("Failed checks: " + ", ".join(failed[:6]) + ".")

    targets_base = []
    if hi52 > price * 1.01:
        targets_base.append(("52-week high", hi52))
    if analyst_target and analyst_target > price * 1.01:
        targets_base.append(("Analyst mean target", analyst_target))

    def pct_now(v):
        return f"{(v / price - 1) * 100:+.1f}%"

    def mark(ok):
        return "➖" if ok is None else "✅" if ok else "❌"

    def plan_block(entry_line, entry, stop, anchor, extra_targets=()):
        rps = entry - stop
        if rps <= 0:
            st.write("The stop would sit above the entry, so there is no valid plan here.")
            return
        lines = [entry_line,
                 f"- Stop: ${stop:.2f} ({stop_atr:g}x daily ATR below {anchor})",
                 f"- Risk per share: ${rps:.2f} ({rps / entry * 100:.1f}%)"]
        sz = size_position(entry, stop, risk_budget, account_size)
        if sz:
            lines.append(f"- Size: {sz['shares']} shares (~${sz['value']:,.0f}, {sz['pct']:.0f}% of account)")
            lines.append(f"- Max loss if stopped: ~${sz['loss']:,.0f}")
            if sz["capped"]:
                lines.append("- ⚠️ Capped by account size, so real risk is below your risk budget.")
        tlist = [x for x in list(targets_base) + list(extra_targets) if x[1] > entry * 1.01]
        tlist.append(("3R", entry + 3 * rps))
        tlist.sort(key=lambda x: x[1])
        for tname, tgt in tlist:
            lines.append(f"- Target ({tname}): ${tgt:.2f} ({(tgt / entry - 1) * 100:+.0f}%, {(tgt - entry) / rps:.1f}R)")
        st.markdown("\n".join(lines))

    colA, colB = st.columns(2)

    # ---- Strategy 1: trend following ----
    with colA:
        st.subheader("Trend-Following Recommendation")
        st.markdown(" · ".join(f"{mark(ok)} {name}" for name, ok in s1_conds))
        if s1_ok:
            st.markdown("✅ **Qualifies:** confirmed uptrend")
            if s1["kind"] == "market":
                entry_line = f"- Entry: ~${s1['entry']:.2f} (breaking out above the 60-day high, ${hi60_prior:.2f})"
            else:
                entry_line = (f"- Entry trigger: daily close above ${s1['entry']:.2f} "
                              f"(60-day high, {pct_now(s1['entry'])} from now). The 200-day SMA is already cleared.")
            plan_block(entry_line, s1["entry"], s1["stop"], s1["anchor"])
            if ext_flag:
                st.warning(f"Extended: RSI {_f2(rsi)}, {ext50 * 100:+.0f}% vs the 50-day. Breakouts from stretched "
                           f"levels fail more often, so consider a smaller size.")
        else:
            st.markdown("⛔ **Not currently triggered**")
            if not na(sma200) and price < sma200:
                need = (f"Needs a daily close above the 200-day SMA (${sma200:.2f}, {pct_now(sma200)} from now), "
                        f"with the 50-day above a rising 200-day.")
            elif not na(sma50) and price < sma50:
                need = f"Needs a close back above the 50-day SMA (${sma50:.2f}, {pct_now(sma50)} from now)."
            elif not na(sma50, sma200) and sma50 <= sma200:
                need = f"Needs the 50-day SMA to cross above the 200-day (${sma50:.2f} vs ${sma200:.2f})."
            elif checks[2][1] is False:
                need = "Needs the 200-day SMA to turn upward."
            else:
                need = "Not enough price history to confirm a trend."
            st.write(need)
        st.caption("This is a trend-following approach. It waits for confirmation of strength, "
                   "which can mean missing the early part of the move and paying a higher price.")

    # ---- Strategy 2: buy the discount ----
    with colB:
        st.subheader("Buy-the-Discount Recommendation")
        if na(sma200):
            st.markdown("⛔ **Not currently triggered**")
            st.write("Needs 200+ trading days of history to measure the discount.")
        elif not s2_ok:
            st.markdown("⛔ **Not currently triggered**")
            if checks[2][1] is not True:
                st.write(f"Price is {discount * 100:+.1f}% vs the 200-day SMA (${sma200:.2f}), and the 200-day "
                         f"isn't rising, so a pullback isn't treated as healthy. It triggers on a drop "
                         f"below the 200-day.")
            else:
                st.write(f"Price is {off_high * 100:.1f}% from its 52-week high and {discount * 100:+.1f}% vs the "
                         f"200-day (${sma200:.2f}). It triggers on a 10%+ pullback from the high (at or below "
                         f"${hi52 * 0.9:.2f}) while the 200-day is rising, or on a drop below the 200-day.")
        else:
            if below_200:
                depth = abs(discount) * 100
                zone_txt = ("deep discount, highest risk" if depth >= 20
                            else "in the 10–20% discount zone" if depth >= 10 else "shallow discount")
                st.markdown(f"✅ **Qualifies:** {depth:.1f}% below the 200-day SMA ({zone_txt})")
            else:
                pb = abs(off_high) * 100
                zone_txt = "in the 10–20% pullback zone" if pb <= 20 else "deeper than the usual zone, so trend support is at risk"
                st.markdown(f"✅ **Qualifies:** healthy pullback. {pb:.1f}% below the 52-week high "
                            f"({zone_txt}) and still above a rising 200-day SMA.")
            st.markdown("\n".join(f"- {mark(ok)} {name}" for name, ok in stab))
            if stabilizing:
                st.markdown(f"**Stabilizing:** {stab_score} of 3 signals present.")
            else:
                st.warning(f"Not stabilizing yet ({stab_score} of 3 signals). Waiting for at least 2 before "
                           f"buying lowers the chance of catching a falling knife.")
            z_lo, z_hi = s2["zone"]
            entry_line = (f"- Buy zone: ${z_lo:.2f}–${z_hi:.2f} near the {s2['level_name']} "
                          f"({pct_now(z_hi)} from now). Sizing assumes the top of the zone.")
            if below_200:
                ma_list = (("50-day SMA", sma50), ("200-day SMA", sma200))
            else:
                ma_list = (("21-day EMA", ema21), ("50-day SMA", sma50))
            ma_targets = [(f"back to the {n}", v) for n, v in ma_list if not na(v)]
            plan_block(entry_line, s2["entry"], s2["stop"], f"the {s2['level_name']}", ma_targets)
        st.caption("This is a buy-the-dip approach. It seeks a better price but carries higher risk "
                   "of further downside if the downtrend continues.")

    st.caption(f"Plans risk {risk_pct:g}% of a ${account_size:,} account (${risk_budget:,.0f}) per trade. "
               f"Use daily closes for stops, review weekly, and avoid concentrating in one stock. "
               f"Set a price alert near the entry and re-check before buying.")

    # Fundamentals
    if not is_crypto_sym:
        st.subheader("Fundamentals (Yahoo data, unaudited)")
        if any(info.get(k) is not None for k in ("trailingPE", "forwardPE", "marketCap")):
            f1, f2c, f3, f4 = st.columns(4)
            f1.metric("Market cap", _fmt_big(info.get("marketCap")))
            f2c.metric("P/E (trailing / forward)", f"{_fmt_x(info.get('trailingPE'))} / {_fmt_x(info.get('forwardPE'))}")
            f3.metric("Revenue growth (yoy)", _fmt_pct(info.get("revenueGrowth")))
            f4.metric("Profit margin", _fmt_pct(info.get("profitMargins")))
            if analyst_target:
                rec = str(info.get("recommendationKey") or "n/a").replace("_", " ").title()
                n_an = info.get("numberOfAnalystOpinions")
                st.caption(f"Analyst consensus: {rec}" + (f" ({n_an} analysts)" if n_an else "") +
                           f", mean target ${analyst_target:.2f} ({(analyst_target / price - 1) * 100:+.1f}% from here).")
        else:
            st.caption("Fundamentals aren't available for this symbol (common for ETFs and some tickers).")


# ----------------------------------------------------------------------------
# Ticker strip
# ----------------------------------------------------------------------------
strip = get_ticker_strip(tuple(TICKER_MAP.items()))
parts = []
for name, q in strip.items():
    if not q:
        parts.append(f'<span class="ticker-item">{html.escape(name)}: N/A</span>')
        continue
    chg = q["price"] - q["prev"]
    pct = chg / q["prev"] * 100 if q["prev"] else 0
    color = "#00ff88" if chg >= 0 else "#ff4444"
    sign = "+" if chg >= 0 else ""
    parts.append(f'<span class="ticker-item" style="color:{color};">{html.escape(name)}: '
                 f'${q["price"]:.2f} ({sign}{pct:.2f}%)</span>')
ticker_content = "".join(parts)
st.markdown(f'<div class="ticker-wrapper"><div class="ticker-bar">{ticker_content}{ticker_content}</div></div>',
            unsafe_allow_html=True)

# ----------------------------------------------------------------------------
# Main ticker + data
# ----------------------------------------------------------------------------
main_ticker = st.selectbox(
    "Select Ticker for Levels",
    DROPDOWN_OPTIONS,
    index=0,
    format_func=lambda s: f"{s} — {SYMBOL_NAMES[s]}" if s in SYMBOL_NAMES else s,
)
custom = st.text_input("Or type any ticker", "", placeholder="e.g. COST, AMD, SOFI").strip().upper()
if custom:
    if re.fullmatch(r"[A-Z0-9.\-\^=]{1,12}", custom):
        main_ticker = custom
    else:
        st.warning("That doesn't look like a valid ticker symbol, so the dropdown selection is being used.")
yf_symbol = YF_SYMBOL.get(main_ticker, main_ticker)
is_crypto = yf_symbol.endswith("-USD")

if mode == STOCK_MODE:
    st.sidebar.subheader("Stock settings")
    account_size = st.sidebar.number_input("Account size ($)", 1000, 100_000_000, 25000, step=1000)
    risk_pct = st.sidebar.number_input("Risk per trade (% of account)", 0.25, 5.0, 1.0, step=0.25)
    stop_atr = st.sidebar.number_input("Stop distance (x daily ATR below support)", 0.5, 5.0, 2.0, step=0.5)
    render_stock_mode(yf_symbol, account_size, risk_pct, stop_atr)
    render_news(yf_symbol)
    st.caption("Daily-chart rules of thumb from delayed public data. Not financial advice. "
               "Long-term investing involves risk, including loss of principal.")
    st.stop()

data = fetch_bars(yf_symbol, interval)
if data.empty:
    st.error("Failed to fetch data. The market may be closed, or Yahoo may be rate-limiting. Try again shortly.")
    st.stop()

data = data.copy()
data["Day"] = data.index.date
days = sorted(data["Day"].unique())
today_date = days[-1]
prev_date = days[-2] if len(days) > 1 else None
today = data[data["Day"] == today_date]
prev_day = data[data["Day"] == prev_date] if prev_date else None

# Staleness warning
try:
    age_min = (pd.Timestamp.now(tz=data.index.tz) - data.index[-1]).total_seconds() / 60
    if not is_crypto and age_min > max(3 * INTERVAL_MIN, 15):
        st.warning(f"Latest bar is {age_min:.0f} min old (market closed or data delayed). "
                   f"Levels reflect the last session.")
except Exception:
    pass

# Price and daily change
quote = get_quote(yf_symbol)
current_price = quote["price"] if quote else float(data["Close"].iloc[-1])
if quote:
    prev_close = quote["prev"]
elif prev_day is not None:
    prev_close = float(prev_day["Close"].iloc[-1])
else:
    prev_close = float(today["Open"].iloc[0])
day_change = current_price - prev_close
day_pct = day_change / prev_close * 100 if prev_close else 0
change_color = "#00ff88" if day_change >= 0 else "#ff4444"
sign = "+" if day_change >= 0 else ""
arrow = "▲" if day_change >= 0 else "▼"

st.markdown(f"""
<div class="price-card">
    <div class="big-price">${current_price:.2f}</div>
    <div class="price-change" style="color:{change_color};">{sign}{day_change:.2f} ({sign}{day_pct:.2f}%) {arrow} today</div>
</div>
""", unsafe_allow_html=True)

# ----------------------------------------------------------------------------
# Indicators
# ----------------------------------------------------------------------------
data["EMA_Fast"] = data["Close"].ewm(span=9, adjust=False).mean()
data["EMA_Slow"] = data["Close"].ewm(span=21, adjust=False).mean()

# VWAP resets each session
typical = (data["High"] + data["Low"] + data["Close"]) / 3
cum_pv = (typical * data["Volume"]).groupby(data["Day"]).cumsum()
cum_vol = data["Volume"].groupby(data["Day"]).cumsum().replace(0, np.nan)
data["VWAP"] = cum_pv / cum_vol  # NaN for index symbols with no volume

# ATR (Wilder smoothing)
prev_c = data["Close"].shift(1)
tr = pd.concat([data["High"] - data["Low"],
                (data["High"] - prev_c).abs(),
                (data["Low"] - prev_c).abs()], axis=1).max(axis=1)
data["ATR"] = tr.ewm(alpha=1 / 14, adjust=False).mean()
atr = float(data["ATR"].iloc[-1])
if not np.isfinite(atr) or atr <= 0:
    atr = float((data["High"] - data["Low"]).mean())

today = data[data["Day"] == today_date]
last = data.iloc[-1]
last_close = float(last["Close"])
last_fast, last_slow, last_vwap = float(last["EMA_Fast"]), float(last["EMA_Slow"]), last["VWAP"]
has_vwap = pd.notna(last_vwap)

# Opening range (today's first N minutes)
or_bars = max(1, or_minutes // INTERVAL_MIN)
or_slice = today.iloc[:or_bars]
or_high, or_low = float(or_slice["High"].max()), float(or_slice["Low"].min())
or_complete = len(today) >= or_bars

# Time-of-day relative volume: today's cumulative volume so far vs. the
# average cumulative volume of prior sessions at the same bar count.
def relative_volume(df, today_date):
    today_df = df[df["Day"] == today_date]
    n = len(today_df)
    prior = [g["Volume"].iloc[:n].sum() for d, g in df[df["Day"] < today_date].groupby("Day")]
    prior = [v for v in prior if v > 0]
    if not prior or today_df["Volume"].sum() <= 0:
        return None
    return float(today_df["Volume"].sum() / np.mean(prior))


rvol = relative_volume(data, today_date)


def rvol_label(x):
    if x is None:
        return "n/a"
    if x < 0.7:
        return "Low conviction (move may fade)"
    if x < 1.5:
        return "Normal conviction"
    if x < 2.0:
        return "High conviction"
    return "Very high conviction"


# Point of control from a volume-by-price histogram of today's bars
def point_of_control(df, bins=40):
    if df["Volume"].sum() <= 0:
        return None
    tp = (df["High"] + df["Low"] + df["Close"]) / 3
    if tp.max() <= tp.min():
        return None
    hist, edges = np.histogram(tp, bins=bins, weights=df["Volume"])
    i = int(hist.argmax())
    return float((edges[i] + edges[i + 1]) / 2)


poc_price = point_of_control(today)

# Previous-day levels and fibs
pdh = pdl = pdc = fib_382 = fib_50 = fib_618 = None
if prev_day is not None:
    pdh, pdl, pdc = float(prev_day["High"].max()), float(prev_day["Low"].min()), float(prev_day["Close"].iloc[-1])
    rng = pdh - pdl
    fib_382, fib_50, fib_618 = pdh - rng * 0.382, pdh - rng * 0.5, pdh - rng * 0.618

# ----------------------------------------------------------------------------
# Bias (symmetric: all signals must agree for BULLISH / BEARISH)
# ----------------------------------------------------------------------------
score = (1 if last_close > last_fast else -1) + (1 if last_fast > last_slow else -1)
max_score = 2
if has_vwap:
    score += 1 if last_close > last_vwap else -1
    max_score = 3
bias = "BULLISH" if score == max_score else "BEARISH" if score == -max_score else "NEUTRAL"
bias_color = {"BULLISH": "#00ff88", "BEARISH": "#ff4444", "NEUTRAL": "#ffaa00"}[bias]

# ----------------------------------------------------------------------------
# Options snapshot (non-crypto only): implied move + OI walls
# ----------------------------------------------------------------------------
opt = None if is_crypto else get_options_snapshot(yf_symbol)
straddle = call_wall = put_wall = pc_ratio = None
if opt:
    calls, puts = opt["calls"].copy(), opt["puts"].copy()

    def mid(row):
        b, a = row.get("bid", 0) or 0, row.get("ask", 0) or 0
        return (b + a) / 2 if b > 0 and a > 0 else float(row.get("lastPrice", 0) or 0)

    try:
        c_atm = calls.iloc[(calls["strike"] - current_price).abs().argsort().iloc[0]]
        p_atm = puts.iloc[(puts["strike"] - current_price).abs().argsort().iloc[0]]
        straddle = mid(c_atm) + mid(p_atm)
        above = calls[calls["strike"] > current_price]
        below = puts[puts["strike"] < current_price]
        if not above.empty and above["openInterest"].fillna(0).max() > 0:
            call_wall = float(above.loc[above["openInterest"].fillna(0).idxmax(), "strike"])
        if not below.empty and below["openInterest"].fillna(0).max() > 0:
            put_wall = float(below.loc[below["openInterest"].fillna(0).idxmax(), "strike"])
        cv, pv = calls["volume"].fillna(0).sum(), puts["volume"].fillna(0).sum()
        pc_ratio = pv / cv if cv > 0 else None
    except Exception:
        straddle = None

# ----------------------------------------------------------------------------
# Key levels
# ----------------------------------------------------------------------------
levels = []


def add_level(name, price, kind):
    if price is not None and pd.notna(price):
        levels.append({"name": name, "price": float(price), "type": kind})


add_level("Previous Day High (PDH)", pdh, "Resistance")
add_level("Previous Day Low (PDL)", pdl, "Support")
add_level("Previous Day Close", pdc, "Reference")
add_level(f"Opening Range High ({or_minutes}m)" + ("" if or_complete else " – forming"), or_high, "Resistance")
add_level(f"Opening Range Low ({or_minutes}m)" + ("" if or_complete else " – forming"), or_low, "Support")
add_level("VWAP", last_vwap if has_vwap else None, "Dynamic")
add_level("EMA 9", last_fast, "Dynamic")
add_level("EMA 21", last_slow, "Dynamic")
add_level("Point of Control (today)", poc_price, "Volume")
add_level("Fib 38.2% (prev day)", fib_382, "Retracement")
add_level("Fib 50% (prev day)", fib_50, "Retracement")
add_level("Fib 61.8% (prev day)", fib_618, "Retracement")
if opt:
    add_level(f"Call OI Wall ({opt['expiry']})", call_wall, "Options")
    add_level(f"Put OI Wall ({opt['expiry']})", put_wall, "Options")
add_level(f"ATR Band Upper (+{atr_mult:g}x)", current_price + atr * atr_mult, "ATR")
add_level(f"ATR Band Lower (-{atr_mult:g}x)", current_price - atr * atr_mult, "ATR")

# ----------------------------------------------------------------------------
# Top metrics
# ----------------------------------------------------------------------------
c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Bias", bias, f"score {score:+d}/{max_score}", delta_color="off")
c2.metric("vs VWAP", ("Above" if last_close > last_vwap else "Below") if has_vwap else "n/a")
c3.metric("EMA 9/21", "Fast > Slow" if last_fast > last_slow else "Fast < Slow")
c4.metric("Rel. Volume (time-of-day)", f"{rvol:.2f}x" if rvol is not None else "n/a")
c5.metric(f"ATR(14, {interval})", f"{atr:.2f}")

st.markdown(f"<h2 style='color:{bias_color}; text-align:center;'>Short-term Bias: {bias}</h2>",
            unsafe_allow_html=True)

if not has_vwap:
    st.caption("This symbol has no volume data, so VWAP, POC and RVOL are unavailable.")

# ----------------------------------------------------------------------------
# High-conviction alert (all core conditions must agree, plus at least one extra)
# ----------------------------------------------------------------------------
def _conviction_options(side):
    bull = side == "bull"
    word = "above" if bull else "below"
    core, extra, miss = [], [], []

    def chk(ok, text, bucket, label=None):
        if ok:
            bucket.append(text)
        elif label:
            miss.append(label)

    chk(bias == ("BULLISH" if bull else "BEARISH"),
        f"Trend aligned: price {word} VWAP and the 9 EMA, with the 9 EMA {word} the 21 EMA", core, "trend not fully aligned")
    chk(rvol is not None and rvol >= 1.5,
        f"Volume confirms: relative volume {rvol:.2f}x normal for this time of day" if rvol is not None else "", core,
        "relative volume under 1.5x")
    broke = or_complete and ((last_close > or_high) if bull else (last_close < or_low))
    chk(broke, f"Opening range ({or_minutes}m) broken {'up' if bull else 'down'}: price {last_close:.2f} vs "
               f"{'high' if bull else 'low'} {(or_high if bull else or_low):.2f}", core, "opening range not broken")
    lvl = pdh if bull else pdl
    if lvl is not None:
        chk((last_close > lvl) if bull else (last_close < lvl),
            f"Price {word} the previous day {'high' if bull else 'low'} ({lvl:.2f})", extra)
    if poc_price is not None:
        chk((last_close > poc_price) if bull else (last_close < poc_price),
            f"Price {word} today's point of control ({poc_price:.2f}), where most volume traded", extra)
    if pc_ratio is not None:
        chk((pc_ratio < 0.8) if bull else (pc_ratio > 1.2),
            f"Options flow leans {'calls' if bull else 'puts'}: put/call volume ratio {pc_ratio:.2f}", extra)
    fired = len(core) == 3 and len(extra) >= 1
    cautions = []
    if fired:
        if has_vwap and abs(last_close - float(last_vwap)) > 2 * atr:
            cautions.append(f"Price is already more than 2 ATR from VWAP ({abs(last_close - float(last_vwap)):.2f} away), so chasing carries more risk.")
        wall = call_wall if bull else put_wall
        if wall is not None and abs(wall - last_close) <= 0.5 * atr and ((wall > last_close) if bull else (wall < last_close)):
            cautions.append(f"The biggest open-interest {'call' if bull else 'put'} wall (${wall:.2f}) is within half an ATR, which can act as a ceiling or floor.")
    return fired, core + extra, cautions, miss


_cv = None
for _side in ("bull", "bear"):
    _fired, _drv, _caut, _miss = _conviction_options(_side)
    if _fired:
        _cv = (_side, _drv, _caut)
        break
if _cv:
    render_conviction(_cv[0], "HIGH CONVICTION: BULLISH RUN" if _cv[0] == "bull" else "HIGH CONVICTION: BEARISH RUN",
                      _cv[1], _cv[2],
                      "Based on the metrics above, so it can be wrong and reverse quickly. 0DTE options can lose their whole value. Not financial advice.")
else:
    _lean = "bull" if bias == "BULLISH" else "bear" if bias == "BEARISH" else None
    if _lean:
        _, _, _, _miss = _conviction_options(_lean)
        st.caption("No high-conviction alert yet. Still missing: " + ", ".join(_miss) + ".")
    else:
        st.caption("No high-conviction alert: the trend signals don't agree.")

# ----------------------------------------------------------------------------
# Chart
# ----------------------------------------------------------------------------
if go is not None:
    view = data[data["Day"] >= prev_date] if prev_date else data
    fig = go.Figure()
    fig.add_trace(go.Candlestick(x=view.index, open=view["Open"], high=view["High"],
                                 low=view["Low"], close=view["Close"], name="Price"))
    fig.add_trace(go.Scatter(x=view.index, y=view["EMA_Fast"], name="EMA 9", line=dict(width=1, color="#00bfff")))
    fig.add_trace(go.Scatter(x=view.index, y=view["EMA_Slow"], name="EMA 21", line=dict(width=1, color="#ff9900")))
    if has_vwap:
        fig.add_trace(go.Scatter(x=view.index, y=view["VWAP"], name="VWAP", line=dict(width=2, color="#ffffff", dash="dot")))
    for lv in levels:
        if lv["name"].startswith(("Previous Day High", "Previous Day Low", "Point of Control", "Call OI", "Put OI")):
            fig.add_hline(y=lv["price"], line=dict(width=1, dash="dash", color="#888"),
                          annotation_text=lv["name"].split(" (")[0], annotation_position="right")
    fig.update_layout(template="plotly_dark", height=520, margin=dict(l=10, r=10, t=10, b=10),
                      xaxis_rangeslider_visible=False, legend=dict(orientation="h"))
    if not is_crypto:
        fig.update_xaxes(rangebreaks=[dict(bounds=["sat", "mon"]), dict(bounds=[16, 9.5], pattern="hour")])
    try:
        st.plotly_chart(fig, width="stretch")
    except TypeError:  # older Streamlit
        st.plotly_chart(fig, use_container_width=True)

# ----------------------------------------------------------------------------
# Level ladder
# ----------------------------------------------------------------------------
st.subheader("Key Levels")
ladder = levels + [{"name": "▶ CURRENT PRICE", "price": current_price, "type": "—"}]
ladder.sort(key=lambda x: x["price"], reverse=True)
rows = [{"Level": l["name"], "Price": f"${l['price']:.2f}",
         "Dist %": f"{(l['price'] / current_price - 1) * 100:+.2f}%" if l["type"] != "—" else "",
         "Type": l["type"]} for l in ladder]


def show_df(df):
    try:
        st.dataframe(df, width="stretch", hide_index=True)
    except TypeError:  # older Streamlit
        st.dataframe(df, use_container_width=True, hide_index=True)


show_df(pd.DataFrame(rows))

# ----------------------------------------------------------------------------
# Options context
# ----------------------------------------------------------------------------
if opt and straddle:
    st.subheader(f"Options Context (nearest expiry {opt['expiry']})")
    o1, o2, o3 = st.columns(3)
    o1.metric("ATM straddle (implied move)", f"${straddle:.2f}", f"±{straddle / current_price * 100:.2f}%", delta_color="off")
    o2.metric("Implied range", f"${current_price - straddle:.2f} – ${current_price + straddle:.2f}")
    o3.metric("Put/Call volume", f"{pc_ratio:.2f}" if pc_ratio is not None else "n/a")
    st.caption("Straddle price is a rough market-implied move into that expiry, not a forecast. "
               "Yahoo option quotes can be delayed or stale; confirm in your broker.")
elif not is_crypto:
    st.caption("Options data unavailable for this symbol right now.")

# ----------------------------------------------------------------------------
# Entry guidance (nearest levels, not the most extreme ones)
# ----------------------------------------------------------------------------
st.subheader("Bitcoin / Perps Guidance" if is_crypto else "Entry Guidance for 0DTE")

sr_levels = [l for l in levels if l["type"] != "ATR"]
min_gap = 0.25 * atr  # ignore levels sitting right on top of price
supports = [l for l in sr_levels if l["price"] <= current_price - min_gap]
resists = [l for l in sr_levels if l["price"] >= current_price + min_gap]
support = max(supports, key=lambda l: l["price"]) if supports else None
resist = min(resists, key=lambda l: l["price"]) if resists else None


def build_setup(side):
    entry_lvl, target_lvl = (support, resist) if side == "long" else (resist, support)
    if entry_lvl is None:
        return None
    entry = entry_lvl["price"]
    stop = entry - stop_mult * atr if side == "long" else entry + stop_mult * atr
    risk = abs(entry - stop)
    target = target_lvl["price"] if target_lvl else None
    rr = abs(target - entry) / risk if target and risk > 0 else None
    contracts = None
    if not is_crypto and risk > 0:
        # Delta approximation only; gamma/theta on 0DTE can change this fast.
        contracts = math.floor(risk_dollars / (risk * opt_delta * 100))
    return {"entry_lvl": entry_lvl, "entry": entry, "stop": stop, "target": target,
            "target_name": target_lvl["name"] if target_lvl else None, "rr": rr, "contracts": contracts}


def render_setup(title, s, aligned):
    tag = " ✅ aligned with bias" if aligned else ""
    st.markdown(f"**{title}{tag}**")
    if s is None:
        st.write("No qualifying level found.")
        return
    lines = [f"- Entry zone: ~${s['entry']:.2f} ({s['entry_lvl']['name']})",
             f"- Stop: ${s['stop']:.2f} ({stop_mult:g}x ATR beyond the level)"]
    if s["target"]:
        lines.append(f"- First target: ${s['target']:.2f} ({s['target_name']})")
    if s["rr"] is not None:
        lines.append(f"- Reward/risk to first target: {s['rr']:.1f}R")
    if s["contracts"] is not None:
        lines.append(f"- Size at ${risk_dollars:,} risk (delta {opt_delta:g}): ~{s['contracts']} contract(s)")
    st.markdown("\n".join(lines))


long_setup, short_setup = build_setup("long"), build_setup("short")
colL, colS = st.columns(2)
with colL:
    render_setup("Long / Calls on a pullback" if not is_crypto else "Long on a pullback",
                 long_setup, bias == "BULLISH")
with colS:
    render_setup("Short / Puts on a rally" if not is_crypto else "Short on a rally",
                 short_setup, bias == "BEARISH")

st.markdown(f"""
- **Relative volume:** {f'{rvol:.2f}x' if rvol is not None else 'n/a'} → {rvol_label(rvol)}
- **Opening range:** {'price above OR high' if last_close > or_high else 'price below OR low' if last_close < or_low else 'price inside OR'}{'' if or_complete else ' (still forming)'}
""")
if is_crypto:
    st.markdown("- **Perps note:** Check funding rates; persistently high positive funding can mean crowded longs. "
                "Day boundaries here are UTC, so the opening range and previous-day levels are arbitrary for 24/7 markets.")
else:
    st.markdown("- **Risk:** 0DTE options decay fast and gamma makes P&L non-linear near the strike. "
                "The sizing above is a rough delta estimate, so check real option prices before entering.")
st.caption("These are rule-of-thumb levels from public delayed data, not signals. Backtest and paper trade first.")

# ----------------------------------------------------------------------------
# News / catalysts
# ----------------------------------------------------------------------------
render_news(yf_symbol)

st.caption(f"Last bar: {data.index[-1]} | Auto-refresh every {refresh_s}s | Not financial advice.")
