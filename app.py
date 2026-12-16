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
st.sidebar.checkbox("Show low-quality pattern matches", value=False, key="show_low_q",
                    help="Off by default. Low-quality matches are mostly noise.")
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
    .pattern-card { background-color: #1a1f2e; border-left: 5px solid #ffaa00; border-radius: 8px;
                    padding: 12px 14px; margin: 10px 0; line-height: 1.5; font-size: 0.95rem; }
    .pattern-card div { color: #fafafa; }
    .pattern-title { font-size: 1.15rem; font-weight: 700; margin-bottom: 2px; }
    .pattern-tf { font-size: 0.8rem; font-weight: 600; background: #2a3042; color: #cfd6e6;
                  padding: 2px 8px; border-radius: 10px; margin-left: 6px; white-space: nowrap; }
    .pattern-notes { color: #aab2c5 !important; font-size: 0.85rem; margin-top: 6px; }
    .pattern-note-small { color: #ffaa00 !important; font-size: 0.8rem; margin-top: 8px; }
    .window-banner { background: #1a1f2e; border-left: 5px solid #888; border-radius: 6px;
                     padding: 8px 12px; margin: 6px 0 10px 0; }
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

    # Chart patterns (daily and weekly)
    try:
        wk = d.resample("W").agg({"Open": "first", "High": "max", "Low": "min",
                                  "Close": "last", "Volume": "sum"}).dropna(subset=["Open", "High", "Low", "Close"])
    except Exception:
        wk = pd.DataFrame()
    pattern_results = scan_patterns([("Daily", d.tail(300), 40), ("Weekly", wk, 26)],
                                    show_low=st.session_state.get("show_low_q", False))
    pattern_ctx = {"mode": "stock", "rating": rating, "uptrend_ok": uptrend_ok,
                   "s1_ok": s1_ok, "s2_ok": s2_ok, "stabilizing": stabilizing, "rsi": rsi}
    pattern_levels = [(n_, v_) for n_, v_ in (("21-day EMA", ema21), ("50-day SMA", sma50), ("200-day SMA", sma200),
                                             ("52-week high", hi52), ("52-week low", lo52),
                                             ("20-day swing low", swing_low)) if not na(v_)]
    daily_pats = [p for r in pattern_results if r["label"] == "Daily" for p in r["pats"]]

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
        add_pattern_overlay(fig, daily_pats, x_min=view.index[0])
        fig.update_layout(template="plotly_dark", height=480, margin=dict(l=10, r=10, t=10, b=10),
                          xaxis_rangeslider_visible=False, legend=dict(orientation="h"))
        if not is_crypto_sym:
            fig.update_xaxes(rangebreaks=[dict(bounds=["sat", "mon"])])
        show_plotly(fig)

    render_patterns(pattern_results, pattern_ctx, pattern_levels)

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
# Chart pattern detection: head & shoulders (bearish) and inverse (bullish)
# ----------------------------------------------------------------------------
PATTERN_WARNING = (
    "Chart patterns are NOT reliable predictors. Textbook-looking patterns fail often, "
    "two traders can draw the same chart differently, and many only look obvious in hindsight. "
    "The app finds them with fixed geometric rules, so it will miss some and flag some a human wouldn't. "
    "Use a callout as extra context for your levels and bias, never as a signal on its own. "
    "Only a close through the pattern's trigger line counts as confirmation, and even confirmed patterns can fail."
)


@st.cache_data(ttl=300)
def fetch_hourly(symbol):
    df = yf.download(symbol, period="60d", interval="1h", progress=False, auto_adjust=False)
    if df is None or df.empty:
        return pd.DataFrame()
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    return df.dropna(subset=["Open", "High", "Low", "Close"])


def _wilder_atr(df, n=14):
    pc = df["Close"].shift(1)
    tr = pd.concat([df["High"] - df["Low"], (df["High"] - pc).abs(), (df["Low"] - pc).abs()], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1 / n, adjust=False).mean()
    return atr.fillna(tr.expanding().mean())


def _zigzag(hi, lo, thresh):
    """ATR-based zigzag. Returns confirmed pivots [(idx, 'H'|'L', price)] and the
    still-developing extreme (tail) that has not reversed by the threshold yet."""
    n = len(hi)
    piv = []
    trend = 0
    hi_i = lo_i = 0
    for i in range(1, n):
        t = thresh[i]
        if not np.isfinite(t) or t <= 0:
            t = max(hi[i] - lo[i], 1e-9)
        if trend == 0:
            if hi[i] > hi[hi_i]:
                hi_i = i
            if lo[i] < lo[lo_i]:
                lo_i = i
            if hi[i] - lo[lo_i] >= t and i > lo_i:
                piv.append((lo_i, "L", lo[lo_i]))
                trend, hi_i = 1, i
            elif hi[hi_i] - lo[i] >= t and i > hi_i:
                piv.append((hi_i, "H", hi[hi_i]))
                trend, lo_i = -1, i
        elif trend == 1:
            if hi[i] > hi[hi_i]:
                hi_i = i
            elif hi[hi_i] - lo[i] >= t:
                piv.append((hi_i, "H", hi[hi_i]))
                trend, lo_i = -1, i
        else:
            if lo[i] < lo[lo_i]:
                lo_i = i
            elif hi[i] - lo[lo_i] >= t:
                piv.append((lo_i, "L", lo[lo_i]))
                trend, hi_i = 1, i
    tail = None
    if trend == 1:
        tail = (hi_i, "H", hi[hi_i])
    elif trend == -1:
        tail = (lo_i, "L", lo[lo_i])
    return piv, tail


# Tunable thresholds, calibrated against random-noise charts and synthetic textbook shapes.
# "sig_*": a pattern's size must exceed k * ATR * sqrt(bars it spans), i.e. be bigger than random noise
# would typically produce over that many bars.
_CFG = {"sig_hs": 1.0, "sig_multi": 1.5, "sig_cons": 1.0, "sig_flag": 2.5,
        "multi_tol": 0.2, "multi_prior": 1.5, "multi_gap": 8,
        "cons_resid": 0.12, "cons_min_touch_wedge": 6, "flag_resid": 0.15}


def _prep(df, mirror, zz_mult):
    """Arrays for detection. With mirror=True prices are negated (highs/lows swapped) so
    every detector only has to look for one orientation; results convert back to real prices."""
    n = len(df)
    hi0 = df["High"].to_numpy(float)
    lo0 = df["Low"].to_numpy(float)
    cl0 = df["Close"].to_numpy(float)
    vol = np.nan_to_num(df["Volume"].to_numpy(float)) if "Volume" in df.columns else np.zeros(n)
    atr = _wilder_atr(df).to_numpy(float)
    if mirror:
        hi, lo, cl = -lo0, -hi0, -cl0
    else:
        hi, lo, cl = hi0, lo0, cl0
    piv, tail = _zigzag(hi, lo, zz_mult * atr)
    allp = list(piv)
    if tail is not None and allp and tail[0] > allp[-1][0]:
        allp.append(tail)
    return {"n": n, "hi": hi, "lo": lo, "cl": cl, "cl0": cl0, "vol": vol, "has_vol": bool(vol.sum() > 0),
            "atr": atr, "sign": -1.0 if mirror else 1.0, "mirror": mirror, "idx": df.index,
            "allp": allp, "tail_idx": tail[0] if tail is not None else -1}


class _Q:
    """Quality score accumulator."""
    def __init__(self):
        self.pts, self.mx, self.notes = 0.0, 0.0, []

    def add(self, weight, frac, note=None):
        self.pts += weight * float(max(0.0, min(1.0, frac)))
        self.mx += weight
        if note:
            self.notes.append(note)

    def score(self, cap=None):
        s = int(round(self.pts / self.mx * 100)) if self.mx else 0
        return min(s, cap) if cap else s


def _qlabel(score):
    return "High" if score >= 70 else "Medium" if score >= 55 else "Low"


def _q_break_volume(c, q, break_i, weight=10):
    if break_i is None or not c["has_vol"]:
        return
    vol = c["vol"]
    prev = vol[max(0, break_i - 20): break_i].mean()
    if prev <= 0:
        return
    rv = vol[break_i] / prev
    q.add(weight, 1.0 if rv >= 1.2 else 0.5 if rv >= 0.9 else 0.0,
          f"The break came on {rv:.1f}x average volume" + (" (supports it)." if rv >= 1.2 else " (not convincing)."))


def _fit(pts):
    """Least-squares line through [(x, y)...]. Returns slope, intercept, max residual."""
    xs = np.array([p[0] for p in pts], float)
    ys = np.array([p[1] for p in pts], float)
    if len(pts) == 2:
        slope = (ys[1] - ys[0]) / (xs[1] - xs[0])
        icpt = ys[0] - slope * xs[0]
    else:
        slope, icpt = np.polyfit(xs, ys, 1)
    return float(slope), float(icpt), float(np.abs(ys - (slope * xs + icpt)).max())


_KIND = {
    "hs": ("Head & Shoulders", "Inverse Head & Shoulders"),
    "double": ("Double Top", "Double Bottom"),
    "triple": ("Triple Top", "Triple Bottom"),
    "desc_tri": ("Descending Triangle", "Ascending Triangle"),
    "rise_wedge": ("Rising Wedge", "Falling Wedge"),
    "flag": ("Bull Flag", "Bear Flag"),
    "pennant": ("Bull Pennant", "Bear Pennant"),
    "sym_tri": ("Symmetrical Triangle", "Symmetrical Triangle"),
    "rect": ("Rectangle", "Rectangle"),
}
_FLIP = {"bullish": "bearish", "bearish": "bullish", "neutral": "neutral"}
_OPP = {"above": "below", "below": "above"}


def _build(c, kind, direction_t, status, points, lines, triggers, targets, invalids, facts, q, span,
           family, priority, confirmed_text, failed_text, break_i=None, cap=None):
    """Convert a detector's (transformed-space) finding into the common result dict, in real prices."""
    s, idx, n, mirror = c["sign"], c["idx"], c["n"], c["mirror"]
    a = float(c["atr"][-1])
    cur = float(c["cl0"][-1])

    def P(i, p):
        return (idx[i], s * float(p))

    def D(d):
        return d if s > 0 else _OPP[d]

    trig = []
    for lvl, d, name in triggers:
        L = s * float(lvl)
        diff = cur - L
        trig.append({"level": L, "dir": D(d), "name": name, "diff": diff,
                     "dist_atr": diff / a if a else 0.0,
                     "dist_pct": abs(diff) / abs(cur) * 100 if cur else 0.0})
    score = q.score(cap)
    return {
        "kind": _KIND[kind][1 if mirror else 0], "key": kind,
        "direction": _FLIP[direction_t] if mirror else direction_t,
        "family": family, "status": status,
        "points": [(lbl,) + P(i, p) for lbl, i, p in points],
        "lines": [(P(i1, p1), P(i2, p2), name) for i1, p1, i2, p2, name in lines],
        "triggers": trig,
        "targets": [(name, s * float(v)) for name, v in targets],
        "invalids": [(s * float(v), D(d), name) for v, d, name in invalids],
        "facts": facts, "score": score, "label": _qlabel(score), "notes": q.notes, "atr": a,
        "span": span, "end_i": span[1], "priority": priority,
        "break_ts": idx[break_i] if break_i is not None else None,
        "bars_since_break": (n - 1 - break_i) if break_i is not None else None,
        "confirmed_text": confirmed_text, "failed_text": failed_text,
    }


def _r(c, v):
    return c["sign"] * float(v)


# ---------------------------------------------------------------- head & shoulders
def _hs(c, max_age, min_height_atr=3.0, shoulder_tol=0.25, neck_tol=0.4, prior_adv=1.0, sh_lo=0.35, sh_hi=0.85):
    n, hi, lo, cl, atr, vol, allp = c["n"], c["hi"], c["lo"], c["cl"], c["atr"], c["vol"], c["allp"]
    best = None
    for s0 in range(len(allp) - 4):
        w = allp[s0:s0 + 5]
        if [p[1] for p in w] != ["H", "L", "H", "L", "H"]:
            continue
        (li, _, lp), (t1i, _, t1p), (hdi, _, hp), (t2i, _, t2p), (ri, _, rp) = w
        slope = (t2p - t1p) / (t2i - t1i)

        def nl(x, t1i=t1i, t1p=t1p, slope=slope):
            return t1p + slope * (x - t1i)

        head_h = hp - nl(hdi)
        a = atr[hdi]
        if not (head_h >= min_height_atr * a) or not (hp > lp and hp > rp):
            continue
        if head_h < _CFG["sig_hs"] * float(atr[li:ri + 1].mean()) * np.sqrt(ri - li):
            continue
        shL, shR = lp - nl(li), rp - nl(ri)
        if not (sh_lo * head_h <= shL <= sh_hi * head_h and sh_lo * head_h <= shR <= sh_hi * head_h):
            continue
        if abs(shL - shR) > shoulder_tol * head_h or abs(t2p - t1p) > neck_tol * head_h:
            continue
        left_span, right_span = hdi - li, ri - hdi
        if left_span < 3 or right_span < 3:
            continue
        ratio = right_span / left_span
        if not (0.4 <= ratio <= 2.5):
            continue
        lb = max(10, 2 * left_span)
        prior_low = lo[max(0, li - lb): li + 1].min()
        if lp - prior_low < prior_adv * head_h:
            continue
        if n - 1 - ri > max_age:
            continue
        after = cl[ri + 1:]
        if len(after) and after.max() > hp:
            continue
        break_i = next((j for j in range(ri + 1, n) if cl[j] < nl(j)), None)
        cur, nl_now = cl[-1], nl(n - 1)
        provisional = (ri == c["tail_idx"])
        tgt = (nl(break_i) if break_i is not None else nl_now) - head_h
        if break_i is None:
            status = "early" if provisional else "forming"
        elif cur > rp:
            status = "failed"
        elif lo[break_i:].min() <= tgt:
            status = "target_reached"
        else:
            status = "confirmed"

        q = _Q()
        diff_pct = abs(shL - shR) / head_h * 100
        q.add(25, 1 - abs(shL - shR) / (shoulder_tol * head_h),
              f"Shoulders differ by {diff_pct:.0f}% of the pattern height ({'well matched' if diff_pct < 12 else 'loosely matched'}).")
        q.add(15, 1 - abs(np.log(ratio)) / np.log(2.5))
        q.add(15, 1 - abs(t2p - t1p) / (neck_tol * head_h),
              "Neckline slopes slightly." if abs(t2p - t1p) > 0.1 * head_h else "Neckline is close to flat.")
        q.add(15, head_h / (4 * a))
        q.add(10, (lp - prior_low) / (1.5 * head_h), "Preceded by a clear " + ("decline." if c["mirror"] else "advance."))
        if c["has_vol"]:
            vl = lambda i: vol[max(0, i - 1): i + 2].mean()
            v_ls, v_hd, v_rs = vl(li), vl(hdi), vl(ri)
            vp = (0.5 if v_hd < v_ls else 0) + (0.5 if v_rs < v_hd else 0)
            q.add(15, vp, "Volume faded from left shoulder to head to right shoulder (classic)." if vp == 1
                  else "Volume did not fade across the pattern (a weaker signal)." if vp == 0
                  else "Volume partly faded across the pattern.")
            _q_break_volume(c, q, break_i, 15)
        if provisional:
            q.notes.append("The right shoulder is still developing, so this is an early watch only.")
        rank = (ri, q.score())
        if best is None or rank > best[0]:
            best = (rank, dict(
                kind="hs", direction_t="bearish", status=status,
                points=[("LS", li, lp), ("", t1i, t1p), ("H", hdi, hp), ("", t2i, t2p), ("RS", ri, rp)],
                lines=[(t1i, t1p, n - 1, nl_now, "Neckline")],
                triggers=[(nl_now, "below", "neckline")],
                targets=[("Measured-move target", tgt)],
                invalids=[(hp, "above", "the head")],
                facts=[f"Neckline ${_r(c, nl_now):.2f} · Head ${_r(c, hp):.2f} · Right shoulder ${_r(c, rp):.2f}"],
                q=q, span=(li, ri), family="reversal", priority=6,
                confirmed_text="Neckline broken, confirmed", failed_text="price reclaimed the right shoulder",
                break_i=break_i, cap=60 if provisional else None))
    return [_build(c, **best[1])] if best else []


# ---------------------------------------------------------------- double / triple tops (and bottoms)
def _multi_top(c, npk, max_age, min_height_atr=2.5, max_span=120):
    n, hi, lo, cl, atr, vol, allp = c["n"], c["hi"], c["lo"], c["cl"], c["atr"], c["vol"], c["allp"]
    tol, prior_adv, min_gap = _CFG["multi_tol"], _CFG["multi_prior"], _CFG["multi_gap"]
    size = 2 * npk - 1
    want = (["H", "L"] * npk)[:size]
    best = None
    for s0 in range(len(allp) - size + 1):
        w = allp[s0:s0 + size]
        if [p[1] for p in w] != want:
            continue
        peaks = [(p[0], p[2]) for p in w[0::2]]
        troughs = [(p[0], p[2]) for p in w[1::2]]
        pk, tr = [p for _, p in peaks], [p for _, p in troughs]
        support = min(tr)
        h = float(np.mean(pk)) - support
        li, ri = peaks[0][0], peaks[-1][0]
        a = atr[ri]
        if h < min_height_atr * a or max(pk) - min(pk) > tol * h:
            continue
        if npk == 3 and max(tr) - min(tr) > 0.2 * h:
            continue
        if any(peaks[k + 1][0] - peaks[k][0] < min_gap for k in range(npk - 1)) or ri - li > max_span:
            continue
        if h < _CFG["sig_multi"] * float(atr[li:ri + 1].mean()) * np.sqrt(ri - li):
            continue
        lb = max(15, 2 * (ri - li))
        prior_low = lo[max(0, li - lb): li + 1].min()
        if pk[0] - prior_low < prior_adv * h:
            continue
        if li > 0 and hi[max(0, li - lb): li].max() > max(pk) + 0.1 * h:
            continue  # a higher high just before: these peaks aren't the top
        if n - 1 - ri > max_age:
            continue
        peak_max = max(pk)
        after = cl[ri + 1:]
        if len(after) and after.max() > peak_max:
            continue
        break_i = next((j for j in range(ri + 1, n) if cl[j] < support), None)
        cur = cl[-1]
        tgt = support - h
        provisional = (ri == c["tail_idx"])
        if break_i is None:
            status = "early" if provisional else "forming"
        elif cur > support + 0.25 * atr[-1]:
            status = "failed"
        elif lo[break_i:].min() <= tgt:
            status = "target_reached"
        else:
            status = "confirmed"

        q = _Q()
        spread = (max(pk) - min(pk)) / h * 100
        q.add(30, 1 - (max(pk) - min(pk)) / (tol * h),
              f"The {npk} peaks are within {spread:.0f}% of the pattern height of each other "
              f"({'well matched' if spread < 8 else 'loosely matched'}).")
        q.add(20, h / (4 * a))
        q.add(15, (pk[0] - prior_low) / (1.5 * h), "Preceded by a clear " + ("decline." if c["mirror"] else "advance."))
        if npk == 3:
            q.add(10, 1 - (max(tr) - min(tr)) / (0.2 * h))
        if c["has_vol"]:
            vl = lambda i: vol[max(0, i - 1): i + 2].mean()
            fade = vl(peaks[-1][0]) < vl(peaks[0][0])
            q.add(15, 1.0 if fade else 0.0, "Volume was lighter on the last peak than the first (classic)."
                  if fade else "Volume did not fade on the last peak (a weaker signal).")
            _q_break_volume(c, q, break_i, 10)
        if provisional:
            q.notes.append("The last peak is still developing, so this is an early watch only.")
        rank = (ri, q.score())
        if best is None or rank > best[0]:
            top_mean = float(np.mean(pk))
            pts = []
            for k in range(npk):
                pts.append((f"P{k + 1}" if npk == 3 else str(k + 1), peaks[k][0], peaks[k][1]))
                if k < npk - 1:
                    pts.append(("", troughs[k][0], troughs[k][1]))
            best = (rank, dict(
                kind="triple" if npk == 3 else "double", direction_t="bearish", status=status, points=pts,
                lines=[(li, support, n - 1, support, "Support"), (li, top_mean, ri, top_mean, "Resistance")],
                triggers=[(support, "below", "support (the low between the peaks)")],
                targets=[("Measured-move target", tgt)],
                invalids=[(peak_max, "above", "the top")],
                facts=[f"Support ${_r(c, support):.2f} · Top ${_r(c, top_mean):.2f} · Pattern height ${h:.2f}"],
                q=q, span=(li, ri), family="reversal", priority=5 if npk == 3 else 3,
                confirmed_text="Support broken, confirmed", failed_text="price moved back above support",
                break_i=break_i, cap=60 if provisional else None))
    return [_build(c, **best[1])] if best else []


# ---------------------------------------------------------------- triangles, wedges, rectangles
def _consolidation(c, max_age, shapes):
    """Two converging (or flat) trendlines through alternating swing highs and lows."""
    n, cl, lo, atr, vol, allp = c["n"], c["cl"], c["lo"], c["atr"], c["vol"], c["allp"]
    mirror = c["mirror"]
    best = None
    m_all = len(allp)
    for end in range(m_all, max(m_all - 4, 4), -1):
        for m in (7, 6, 5):
            s0 = end - m
            if s0 < 0:
                continue
            w = allp[s0:end]
            highs = [(i, p) for i, t, p in w if t == "H"]
            lows = [(i, p) for i, t, p in w if t == "L"]
            if len(highs) < 2 or len(lows) < 2:
                continue
            i0, i1 = w[0][0], w[-1][0]
            span = i1 - i0
            if span < 15 or span > 150 or n - 1 - i1 > max_age:
                continue
            su, bu, ru = _fit(highs)
            sl, bl, rl = _fit(lows)
            U = lambda x, su=su, bu=bu: su * x + bu
            Lw = lambda x, sl=sl, bl=bl: sl * x + bl
            w0, w1 = U(i0) - Lw(i0), U(i1) - Lw(i1)
            a = float(atr[i0:i1 + 1].mean())
            if w0 < 3.0 * a or w1 <= 0:
                continue
            if max(ru, rl) > _CFG["cons_resid"] * w0:
                continue
            if w0 < _CFG["sig_cons"] * a * np.sqrt(span):
                continue
            nu, nl_ = (U(i1) - U(i0)) / w0, (Lw(i1) - Lw(i0)) / w0
            xs = np.arange(i0, i1 + 1)
            viol = float(((cl[i0:i1 + 1] > U(xs) + 0.3 * a) | (cl[i0:i1 + 1] < Lw(xs) - 0.3 * a)).mean())
            if viol > 0.05:
                continue
            shape = None
            if "desc_tri" in shapes and abs(nl_) <= 0.15 and nu <= -0.3 and w1 <= 0.7 * w0 and len(lows) >= 3:
                shape = "desc_tri"
            elif "rise_wedge" in shapes and nu >= 0.15 and nl_ >= 0.3 and nl_ > nu + 0.1 and w1 <= 0.7 * w0:
                shape = "rise_wedge"
            elif "sym_tri" in shapes and nu <= -0.25 and nl_ >= 0.25 and w1 <= 0.7 * w0:
                shape = "sym_tri"
            elif "rect" in shapes and abs(nu) <= 0.12 and abs(nl_) <= 0.12 and abs(w1 - w0) <= 0.2 * w0:
                shape = "rect"
            if shape is None or len(highs) + len(lows) < 5:
                continue
            if shape in ("rise_wedge", "sym_tri") and len(highs) + len(lows) < _CFG["cons_min_touch_wedge"]:
                continue
            if shape == "rect" and max(len(highs), len(lows)) < 3:
                continue
            apex = (bl - bu) / (su - sl) if abs(su - sl) > 1e-12 else None
            ax = np.arange(i1 + 1, n)
            up_hit = np.where(cl[i1 + 1:] > U(ax))[0]
            dn_hit = np.where(cl[i1 + 1:] < Lw(ax))[0]
            first_up = i1 + 1 + int(up_hit[0]) if len(up_hit) else None
            first_dn = i1 + 1 + int(dn_hit[0]) if len(dn_hit) else None
            break_i, bdir = None, None
            if first_up is not None and (first_dn is None or first_up < first_dn):
                break_i, bdir = first_up, "up"
            elif first_dn is not None:
                break_i, bdir = first_dn, "down"
            if break_i is not None and n - 1 - break_i > max_age:
                continue
            if break_i is None and apex is not None and shape != "rect" and n - 1 > apex:
                continue  # drifted past the apex without breaking out: the pattern has expired
            cur, a_last = cl[-1], atr[-1]
            U_now, L_now = U(n - 1), Lw(n - 1)
            if shape in ("desc_tri", "rise_wedge"):
                direction = "bearish"
                if break_i is None:
                    status = "forming"
                elif bdir == "up":
                    status = "failed"
                elif cur > L_now + 0.25 * a_last:
                    status = "failed"
                else:
                    status = "confirmed"
                tgt_base = Lw(break_i) if (break_i is not None and bdir == "down") else L_now
                tgt = (tgt_base - w0) if shape == "desc_tri" else Lw(i0)
                if status == "confirmed" and lo[break_i:].min() <= tgt:
                    status = "target_reached"
                triggers = [(L_now, "below", "lower trendline (support)")]
                targets = [("Measured-move target", tgt)] if shape == "desc_tri" else \
                          [("Target (back to the start of the wedge)", tgt)]
                invalids = [(U_now, "above", "the upper trendline")]
            else:
                if break_i is None:
                    direction, status = "neutral", "forming"
                    triggers = [(U_now, "above", "upper trendline (resistance)"),
                                (L_now, "below", "lower trendline (support)")]
                    targets = [("If it breaks up", U_now + w0), ("If it breaks down", L_now - w0)]
                    invalids = []
                else:
                    direction = "bullish" if bdir == "up" else "bearish"
                    if bdir == "up":
                        status = "failed" if cur < U_now - 0.25 * a_last else "confirmed"
                        triggers = [(U_now, "above", "upper trendline (resistance)")]
                        tgt = U(break_i) + w0
                        invalids = [(L_now, "below", "the lower trendline")]
                    else:
                        status = "failed" if cur > L_now + 0.25 * a_last else "confirmed"
                        triggers = [(L_now, "below", "lower trendline (support)")]
                        tgt = Lw(break_i) - w0
                        invalids = [(U_now, "above", "the upper trendline")]
                    targets = [("Measured-move target", tgt)]
                    if status == "confirmed":
                        ext = cl[break_i:].max() if bdir == "up" else cl[break_i:].min()
                        if (bdir == "up" and ext >= tgt) or (bdir == "down" and ext <= tgt):
                            status = "target_reached"

            q = _Q()
            touches = len(highs) + len(lows)
            q.add(20, (touches - 4) / 3, f"{touches} swing touches define the two lines.")
            q.add(20, 1 - max(ru, rl) / (_CFG["cons_resid"] * w0))
            if shape == "rect":
                q.add(15, 1 - abs(w1 - w0) / (0.2 * w0), "Both boundaries are close to flat.")
            else:
                q.add(15, (1 - w1 / w0) / 0.5, f"The range narrowed to {w1 / w0 * 100:.0f}% of its starting width.")
            q.add(15, 1 - viol / 0.05)
            q.add(10, span / 40)
            q.add(10, w0 / (5 * a))
            if c["has_vol"] and shape != "rect":
                half = i0 + span // 2
                v1, v2 = vol[i0:half + 1].mean(), vol[half:i1 + 1].mean()
                if v1 > 0:
                    q.add(10, 1.0 if v2 < v1 else 0.0, "Volume contracted as the pattern narrowed (classic)."
                          if v2 < v1 else "Volume did not contract inside the pattern (a weaker signal).")
            _q_break_volume(c, q, break_i, 10)

            rank = (i1, q.score())
            if best is None or rank > best[0]:
                pts = [("", i, p) for i, t, p in w]
                lines = [(i0, U(i0), n - 1, U_now, "Upper trendline"), (i0, Lw(i0), n - 1, L_now, "Lower trendline")]
                facts = [f"Upper line ${_r(c, U_now):.2f} · Lower line ${_r(c, L_now):.2f} · Starting width ${w0:.2f}"] \
                    if not c["mirror"] else \
                    [f"Upper line ${_r(c, L_now):.2f} · Lower line ${_r(c, U_now):.2f} · Starting width ${w0:.2f}"]
                best = (rank, dict(
                    kind=shape, direction_t=direction, status=status, points=pts, lines=lines,
                    triggers=triggers, targets=targets, invalids=invalids, facts=facts, q=q, span=(i0, i1),
                    family={"desc_tri": "continuation (usually)", "rise_wedge": "reversal",
                            "sym_tri": "continuation or reversal", "rect": "continuation or reversal"}[shape],
                    priority={"desc_tri": 4, "rise_wedge": 4, "sym_tri": 4,
                              "rect": 7 if (len(highs) >= 3 and len(lows) >= 3) else 4}[shape],
                    confirmed_text="Breakout confirmed (close beyond the trendline)",
                    failed_text="price broke the wrong way or moved back inside the pattern",
                    break_i=break_i))
    return [_build(c, **best[1])] if best else []


# ---------------------------------------------------------------- flags and pennants
def _flag(c, max_age, pole_atr=4.0, max_retr=0.5):
    n, cl, lo, atr, vol, allp = c["n"], c["cl"], c["lo"], c["atr"], c["vol"], c["allp"]
    best = None
    for k in range(1, len(allp)):
        bi, bt, bp = allp[k]
        if bt != "H" or allp[k - 1][1] != "L" or bi < 3:
            continue
        a0 = max(0, bi - 30)
        ai = a0 + int(np.argmin(lo[a0:bi]))
        ap = float(lo[ai])
        M, a = bp - ap, atr[bi]
        # the pole starts where the final surge began, not at the far end of a long flat drift
        near = np.where(lo[ai:bi] <= ap + 0.2 * M)[0]
        ai = ai + int(near[-1]) if len(near) else ai
        bars = bi - ai
        if bars < 2 or M < pole_atr * a or M / bars < 0.35 * a or M < _CFG["sig_flag"] * a * np.sqrt(bars):
            continue
        post_all = allp[k + 1:]
        for m in range(3, len(post_all) + 1):
            post = post_all[:m]
            highs = [(bi, bp)] + [(i, p) for i, t, p in post if t == "H"]
            lows = [(i, p) for i, t, p in post if t == "L"]
            if len(highs) < 2 or len(lows) < 2:
                continue
            i1 = post[-1][0]
            dur = i1 - bi
            if dur < 5 or dur > max(25, 2 * bars) or n - 1 - i1 > max_age:
                continue
            retr = bp - min(p for _, p in lows)
            if retr > max_retr * M:
                continue
            su, bu, ru = _fit(highs)
            sl, bl, rl = _fit(lows)
            U = lambda x, su=su, bu=bu: su * x + bu
            Lw = lambda x, sl=sl, bl=bl: sl * x + bl
            w0, w1 = U(bi) - Lw(bi), U(i1) - Lw(i1)
            if w0 <= 0 or w1 <= 0 or w0 > 0.6 * M or max(ru, rl) > _CFG["flag_resid"] * w0:
                continue
            nu, nl_ = (U(i1) - U(bi)) / w0, (Lw(i1) - Lw(bi)) / w0
            if nu > 0.2 or (nu + nl_) / 2 > 0.1:
                continue  # a bull flag drifts down or sideways, never up
            converging = w1 <= 0.65 * w0
            if not converging and not (w1 <= 1.4 * w0):
                continue  # neither a parallel channel nor a pennant
            xs = np.arange(bi, i1 + 1)
            viol = float(((cl[bi:i1 + 1] > U(xs) + 0.3 * a) | (cl[bi:i1 + 1] < Lw(xs) - 0.3 * a)).mean())
            if viol > 0.08:
                continue
            ax = np.arange(i1 + 1, n)
            up_hit = np.where(cl[i1 + 1:] > U(ax))[0]
            dn_hit = np.where(cl[i1 + 1:] < Lw(ax))[0]
            first_up = i1 + 1 + int(up_hit[0]) if len(up_hit) else None
            first_dn = i1 + 1 + int(dn_hit[0]) if len(dn_hit) else None
            break_i, bdir = None, None
            if first_up is not None and (first_dn is None or first_up < first_dn):
                break_i, bdir = first_up, "up"
            elif first_dn is not None:
                break_i, bdir = first_dn, "down"
            if break_i is not None and n - 1 - break_i > max_age:
                continue
            cur, a_last = cl[-1], atr[-1]
            U_now, L_now = U(n - 1), Lw(n - 1)
            tgt = (U(break_i) if break_i is not None and bdir == "up" else U_now) + M
            if break_i is None:
                status = "forming"
            elif bdir == "down" or cur < U_now - 0.25 * a_last:
                status = "failed"
            elif cl[break_i:].max() >= tgt:
                status = "target_reached"
            else:
                status = "confirmed"

            q = _Q()
            q.add(25, M / (6 * a), f"Pole: a sharp move of {M / a:.1f} ATR in {bars} bars.")
            q.add(20, 1 - retr / (max_retr * M), f"The flag retraced {retr / M * 100:.0f}% of the pole (shallower is better).")
            q.add(15, 1 - max(ru, rl) / (_CFG["flag_resid"] * w0))
            q.add(10, 1 - viol / 0.08)
            q.add(10, 1.0 if 5 <= dur <= 25 else 0.5)
            if c["has_vol"]:
                pole_v = vol[ai:bi + 1].mean()
                flag_v = vol[bi + 1:i1 + 1].mean() if i1 > bi else 0
                if pole_v > 0:
                    q.add(15, 1.0 if flag_v < pole_v else 0.0, "Volume was lighter in the flag than in the pole (classic)."
                          if flag_v < pole_v else "Volume did not dry up in the flag (a weaker signal).")
                _q_break_volume(c, q, break_i, 10)
            rank = (i1, q.score())
            if best is None or rank > best[0]:
                pts = [("", ai, ap), ("", bi, bp)] + [("", i, p) for i, t, p in post]
                best = (rank, dict(
                    kind="pennant" if converging else "flag", direction_t="bullish", status=status, points=pts,
                    lines=[(bi, U(bi), n - 1, U_now, "Flag upper line"), (bi, Lw(bi), n - 1, L_now, "Flag lower line")],
                    triggers=[(U_now, "above", "flag's upper trendline")],
                    targets=[("Measured-move target (pole height)", tgt)],
                    invalids=[(L_now, "below", "the flag's lower trendline")],
                    facts=[f"Pole {M / a:.1f} ATR in {bars} bars · Flag lasted {dur} bars, retraced {retr / M * 100:.0f}%"],
                    q=q, span=(ai, i1), family="continuation", priority=4,
                    confirmed_text="Breakout confirmed (close beyond the flag)",
                    failed_text="price broke down through the flag or moved back inside",
                    break_i=break_i))
    return [_build(c, **best[1])] if best else []


# ---------------------------------------------------------------- scanning
def detect_head_shoulders(df, inverse=False, zz_mult=2.0, max_age=40, **kw):
    """Convenience wrapper: only the head & shoulders detector."""
    if len(df) < 40:
        return None
    r = _hs(_prep(df, inverse, zz_mult), max_age, **kw)
    return r[0] if r else None


def _detect_all(df, max_age):
    out = []
    for mirror in (False, True):
        c = _prep(df, mirror, 2.0)
        out += _hs(c, max_age) + _multi_top(c, 2, max_age) + _multi_top(c, 3, max_age)
        cf = _prep(df, mirror, 1.25)
        shapes = ("desc_tri", "rise_wedge") + (() if mirror else ("sym_tri", "rect"))
        out += _consolidation(cf, max_age, shapes) + _flag(cf, max_age)
    return out


def _overlap(a, b):
    """How much two bar ranges coincide: max(IoU, containment of the smaller one in the larger)."""
    inter = max(0, min(a[1], b[1]) - max(a[0], b[0]))
    union = max(a[1], b[1]) - min(a[0], b[0])
    small = max(1, min(a[1] - a[0], b[1] - b[0]))
    iou = inter / union if union > 0 else 0.0
    contained = inter / small
    return max(iou, 0.0 if contained < 0.8 else contained)


def _dedupe(pats):
    """Patterns covering mostly the same bars describe the same price action: keep the strongest."""
    kept = []
    for p in sorted(pats, key=lambda x: (-x["priority"], -x["score"])):
        if not any(_overlap(p["span"], k["span"]) >= 0.5 for k in kept):
            kept.append(p)
    return kept


def scan_patterns(frames, show_low=False, max_per_tf=4):
    """frames: [(label, df, max_age)]. Returns [{'label','df','pats','hidden'}]."""
    out = []
    for label, df, max_age in frames:
        pats, hidden = [], 0
        if df is not None and len(df) >= 40:
            try:
                found = _dedupe(_detect_all(df, max_age))
            except Exception:
                found = []
            for p in found:
                p["timeframe"] = label
            if not show_low:
                kept = [p for p in found if p["label"] != "Low"]
                hidden = len(found) - len(kept)
                found = kept
            found.sort(key=lambda p: (p["end_i"], p["score"]), reverse=True)
            pats = found[:max_per_tf]
        out.append({"label": label, "df": df, "pats": pats, "hidden": hidden})
    return out


def nearby_levels(price, levels, tol):
    return [name for name, v in levels if v is not None and np.isfinite(v) and abs(v - price) <= tol]


def pattern_alignment(direction, ctx, status="forming"):
    """How a pattern lines up with the app's existing metrics. Returns (icon, text)."""
    if status == "failed":
        return "➖", "The pattern failed, so treat it as no longer active."
    bearish = direction == "bearish"
    broken = status in ("confirmed", "target_reached")
    if ctx.get("mode") == "options":
        bias = ctx.get("bias", "NEUTRAL")
        extra = []
        av = ctx.get("above_vwap")
        if av is not None:
            extra.append(f"Price is {'above' if av else 'below'} VWAP.")
        if ctx.get("rvol") is not None:
            extra.append(f"Relative volume {ctx['rvol']:.2f}x.")
        tail = (" " + " ".join(extra)) if extra else ""
        if direction == "neutral":
            lean = {"BULLISH": "an upside break", "BEARISH": "a downside break"}.get(bias, "a break either way")
            return "➖", (f"Neutral until price closes beyond a trendline. The short-term bias is {bias}, "
                         f"so {lean} would line up with it." + tail)
        if (bearish and bias == "BEARISH") or (not bearish and bias == "BULLISH"):
            return "✅", f"Aligned: the short-term bias is also {bias}." + tail
        if (bearish and bias == "BULLISH") or (not bearish and bias == "BEARISH"):
            if broken:
                return "⚠️", (f"Conflicts: the short-term bias is still {bias} even though the trigger has broken. "
                             f"The bias can lag, so check whether price has also lost VWAP and the EMAs before acting." + tail)
            return "⚠️", (f"Conflicts: the short-term bias is still {bias}. "
                         f"Wait for a close through the trigger before trusting the pattern." + tail)
        return "➖", "Short-term bias is NEUTRAL, so the pattern adds a lean but no confirmation." + tail
    rating, up = ctx.get("rating"), ctx.get("uptrend_ok")
    if direction == "neutral":
        return "➖", ("Neutral until it breaks. " + ("The trend checklist is intact, so an upside break would fit it."
                                                      if up else "The trend checklist isn't bullish, so be cautious about upside breaks."))
    if bearish:
        if up and rating == "STRONG SETUP":
            if broken:
                return "⚠️", ("Conflicts with the STRONG SETUP rating. The trigger has already broken, so "
                             "trend-following entries are more likely to fail. Consider waiting for this to resolve.")
            return "⚠️", ("Conflicts with the STRONG SETUP rating. Weakness often forms inside strong trends, so "
                         "if the trigger breaks, trend-following entries are more likely to fail. Consider waiting.")
        if up:
            if broken:
                return "⚠️", "The trend checklist is still intact, but this break is a warning sign. Re-check the trend."
            return "⚠️", "The trend is still intact, but this pattern is a warning sign. Watch the trigger line."
        return "✅", "Consistent with the weak or broken trend in the checklist."
    if ctx.get("s2_ok"):
        return "✅", ("Supports Buy-the-Discount: a base like this is what that strategy looks for"
                     + (", and stabilization signals are present." if ctx.get("stabilizing") else
                        ", though the stabilization signals aren't all there yet."))
    if up:
        return "✅", "Consistent with the intact uptrend in the checklist."
    return "➖", "The trend checklist isn't bullish yet, so wait for the breakout and a trend turn."


def central_window_status(start_h=10, start_m=0, end_h=11, end_m=30):
    """Status of the 10:00-11:30 AM Central pattern-watch window."""
    try:
        now = pd.Timestamp.now(tz="America/Chicago")
    except Exception:
        return None
    start = now.replace(hour=start_h, minute=start_m, second=0, microsecond=0)
    end = now.replace(hour=end_h, minute=end_m, second=0, microsecond=0)
    weekday = now.weekday() < 5
    if weekday and start <= now <= end:
        mins = int((end - now).total_seconds() // 60)
        return {"open": True, "text": f"Pattern watch window is OPEN (10:00–11:30 AM CT). Closes in {mins} min.", "now": now}
    nxt = start
    if (not weekday) or now > end:
        nxt = start + pd.Timedelta(days=1)
    while nxt.weekday() >= 5:
        nxt += pd.Timedelta(days=1)
    return {"open": False,
            "text": f"Pattern watch window (10:00–11:30 AM CT) is closed. Next: {nxt.strftime('%a %b %d, 10:00 AM CT')}.",
            "now": now}


def _fmt_ts(ts, intraday):
    try:
        if intraday and getattr(ts, "tzinfo", None) is not None:
            return ts.tz_convert("America/Chicago").strftime("%a %I:%M %p CT")
        return ts.strftime("%b %d") if not intraday else ts.strftime("%a %I:%M %p")
    except Exception:
        return str(ts)


_DIR_COLOR = {"bearish": "#ff4444", "bullish": "#00ff88", "neutral": "#66aaff"}
_DIR_ICON = {"bearish": "🔻", "bullish": "🔺", "neutral": "⚖️"}


def add_pattern_overlay(fig, pats, x_min=None):
    """Draw detected patterns (swing points and trendlines) on a plotly figure."""
    if go is None:
        return
    for p in pats:
        if not p["points"] or (x_min is not None and p["points"][0][1] < x_min):
            continue
        color = _DIR_COLOR[p["direction"]]
        fig.add_trace(go.Scatter(
            x=[pt[1] for pt in p["points"]], y=[pt[2] for pt in p["points"]],
            mode="lines+markers+text", text=[pt[0] for pt in p["points"]],
            textposition="top center" if p["direction"] != "bullish" else "bottom center",
            line=dict(color=color, width=1.2), marker=dict(size=5, color=color),
            name=p["kind"], showlegend=False, hoverinfo="skip"))
        for (a, b, name) in p["lines"]:
            fig.add_trace(go.Scatter(
                x=[a[0], b[0]], y=[a[1], b[1]], mode="lines",
                line=dict(color=color, width=1.5, dash="dash"), name=name, showlegend=False, hoverinfo="skip"))


_STATUS_TEXT = {
    "early": "Early watch: still developing, the last swing isn't confirmed yet",
    "forming": "Forming, not confirmed",
    "target_reached": "Confirmed, measured-move target already reached",
}


def _status_line(p):
    if p["status"] == "confirmed":
        return p["confirmed_text"]
    if p["status"] == "failed":
        return "Failed: " + p["failed_text"]
    return _STATUS_TEXT[p["status"]]


def render_patterns(results, ctx, levels, banner=None):
    """results: output of scan_patterns. Renders the callout cards."""
    st.subheader("Chart Patterns")
    if banner:
        col = "#00ff88" if banner["open"] else "#888"
        st.markdown(f"<div class='window-banner' style='border-left-color:{col};'>🕙 {html.escape(banner['text'])}</div>",
                    unsafe_allow_html=True)
    st.warning(PATTERN_WARNING)

    found_any, empty, hidden_msgs = False, [], []
    for r in results:
        label, df, pats = r["label"], r["df"], r["pats"]
        if r["hidden"]:
            hidden_msgs.append(f"{r['hidden']} on {label}")
        if df is None or len(df) < 40:
            empty.append(f"{label} (not enough data)")
            continue
        if not pats:
            empty.append(label)
            continue
        intraday = label.startswith(("Intraday", "Hourly"))
        for p in pats:
            found_any = True
            d = p["direction"]
            dcol = _DIR_COLOR[d]
            border = dcol if p["status"] in ("confirmed", "target_reached") else "#888" if p["status"] == "failed" else "#ffaa00"
            head = {"bearish": "Bearish", "bullish": "Bullish", "neutral": "Neutral (direction set by the break)"}[d]
            lines = [
                f"<div class='pattern-title'>{_DIR_ICON[d]} {html.escape(p['kind'])} "
                f"<span class='pattern-tf'>{html.escape(label)}</span></div>",
                f"<div style='color:{dcol}; font-weight:600;'>{head}, {html.escape(p['family'])} · "
                f"{html.escape(_status_line(p))}</div>",
                f"<div>Quality: <b>{p['label']}</b> ({p['score']}/100)</div>",
            ]
            if p["status"] in ("confirmed", "target_reached", "failed") and p["break_ts"] is not None:
                when = (f"week ending {p['break_ts'].strftime('%b %d')}" if label == "Weekly"
                        else _fmt_ts(p["break_ts"], intraday))
                lines.append(f"<div>The break happened {p['bars_since_break']} bars ago ({html.escape(when)}).</div>")
            else:
                for t in p["triggers"]:
                    side = "above" if t["diff"] > 0 else "below"
                    lines.append(f"<div>Trigger: a close {t['dir']} <b>${t['level']:.2f}</b> ({html.escape(t['name'])}). "
                                 f"Price is {abs(t['dist_atr']):.1f} ATR ({t['dist_pct']:.1f}%) {side} it.</div>")
            for f in p["facts"]:
                lines.append(f"<div>{html.escape(f)}</div>")
            for name, v in p["targets"]:
                lines.append(f"<div>{html.escape(name)}: <b>${v:.2f}</b></div>")
            for v, dd, name in p["invalids"]:
                lines.append(f"<div>Invalid if price closes {dd} {html.escape(name)} (${v:.2f}).</div>")
            if p["triggers"]:
                near = nearby_levels(p["triggers"][0]["level"], levels, 0.5 * p["atr"])
                if near:
                    lines.append(f"<div>Trigger line sits near: {html.escape(', '.join(near))}.</div>")
            ic, txt = pattern_alignment(d, ctx, p["status"])
            lines.append(f"<div style='margin-top:6px;'>{ic} <b>With your other metrics:</b> {html.escape(txt)}</div>")
            if p["notes"]:
                lines.append("<div class='pattern-notes'>" + "<br>".join("• " + html.escape(n_) for n_ in p["notes"]) + "</div>")
            lines.append("<div class='pattern-note-small'>Not a signal on its own. Patterns often fail. "
                         "Confirm with price action at your levels and size for being wrong.</div>")
            st.markdown(f"<div class='pattern-card' style='border-left-color:{border};'>" + "".join(lines) + "</div>",
                        unsafe_allow_html=True)
    if empty:
        st.caption("No patterns found on: " + ", ".join(empty) + ".")
    if hidden_msgs:
        st.caption("Low-quality matches hidden (" + ", ".join(hidden_msgs) + "). "
                   "Turn on “Show low-quality pattern matches” in the sidebar to see them.")
    if not found_any:
        st.caption("Nothing to call out right now. That's the usual state, since clean patterns are fairly rare.")
    with st.expander("How patterns are detected"):
        st.markdown(
            "**What it looks for**\n"
            "- **Reversal:** head & shoulders (and inverse), double and triple tops and bottoms, rising and falling wedges.\n"
            "- **Continuation:** ascending and descending triangles, bull and bear flags and pennants.\n"
            "- **Either way:** symmetrical triangles and rectangles. They stay neutral until price closes beyond a line.\n"
            "- Not included yet: cup and handle, channels, and broadening patterns.\n\n"
            "**How**\n"
            "- Swing highs and lows come from an ATR-based zigzag, so only meaningful swings count.\n"
            "- Trendlines are fitted through those swings and must contain price.\n"
            "- **Confirmed** only after a bar *closes* through the trigger line. Until then it is just forming.\n"
            "- **Targets** use the pattern height (measured move). They're rules of thumb, not predictions.\n"
            "- **Quality** scores symmetry, size versus ATR, line fit, volume (when available) and prior trend. "
            "A high score still doesn't make a pattern reliable.\n"
            "- Overlapping patterns are merged, and only the most recent few per timeframe are shown.\n\n"
            "**Reality check**\n"
            "- In my tests on randomly generated price charts (no real patterns by construction), about 1 in 6 or 7 charts "
            "still showed at least one pattern at Medium quality or better. So a match can be pure coincidence.\n"
            "- These tests used synthetic data only. Real-market performance has not been measured.")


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
# Chart patterns (head & shoulders): intraday, hourly and daily bars
# ----------------------------------------------------------------------------
try:
    _hourly = fetch_hourly(yf_symbol)
except Exception:
    _hourly = pd.DataFrame()
try:
    _daily_pat = fetch_daily(yf_symbol).tail(160)
except Exception:
    _daily_pat = pd.DataFrame()
pattern_results = scan_patterns([
    (f"Intraday ({interval})", data, 60),
    ("Hourly", _hourly, 40),
    ("Daily", _daily_pat, 40),
], show_low=st.session_state.get("show_low_q", False))
pattern_ctx = {"mode": "options", "bias": bias,
               "above_vwap": (last_close > last_vwap) if has_vwap else None,
               "rvol": rvol}
pattern_levels = [(l["name"].split(" (")[0], l["price"]) for l in levels]
intraday_pats = [p for r in pattern_results if r["label"].startswith("Intraday") for p in r["pats"]]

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
    add_pattern_overlay(fig, intraday_pats, x_min=view.index[0])
    fig.update_layout(template="plotly_dark", height=520, margin=dict(l=10, r=10, t=10, b=10),
                      xaxis_rangeslider_visible=False, legend=dict(orientation="h"))
    if not is_crypto:
        fig.update_xaxes(rangebreaks=[dict(bounds=["sat", "mon"]), dict(bounds=[16, 9.5], pattern="hour")])
    try:
        st.plotly_chart(fig, width="stretch")
    except TypeError:  # older Streamlit
        st.plotly_chart(fig, use_container_width=True)

render_patterns(pattern_results, pattern_ctx, pattern_levels, banner=central_window_status())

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
