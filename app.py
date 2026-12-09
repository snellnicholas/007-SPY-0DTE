# Guidance
if main_ticker == "BTC-USD":
    st.subheader("Bitcoin / Perps Guidance")
    bullish_entry = min(last_vwap, last_ema_fast, or_low, pdl if pdl else last_vwap)
    bearish_entry = max(last_vwap, last_ema_fast, or_high, pdh if pdh else last_vwap)
    st.markdown(f"""
    - **Bias:** {bias}
    - **Long / Buy Zone:** Near ${bullish_entry:.2f} (support / VWAP / OR Low / EMA)
    - **Short / Sell Zone:** Near ${bearish_entry:.2f} (resistance / VWAP / OR High / EMA)
    - **Strong Long Setup:** Price above VWAP, both EMAs, and OR High
    - **Strong Short Setup:** Price below VWAP, both EMAs, and OR Low
    - **Relative Volume:** {rvol:.2f}x average
    - **RVOL Conviction Guide:**
      - Below 0.7x = Low conviction (move may fade)
      - 0.7x – 1.5x = Normal / moderate conviction
      - Above 1.5x = High conviction (move more likely to continue)
      - Above 2.0x = Very high conviction
    - **Perps Note:** Watch funding rates. High positive funding favors shorts on strength.
    - **Risk Management:** Use tight stops beyond the entry zone.
    """)
else:
    st.subheader("Entry Guidance for 0DTE")
    bullish_entry = min(last_vwap, last_ema_fast, or_low, pdl if pdl else last_vwap)
    bearish_entry = max(last_vwap, last_ema_fast, or_high, pdh if pdh else last_vwap)
    st.markdown(f"""
    - **Bias:** {bias}
    - **Bullish Entry Zone:** Near ${bullish_entry:.2f} (support / VWAP / OR Low / EMA)
    - **Bearish Entry Zone:** Near ${bearish_entry:.2f} (resistance / VWAP / OR High / EMA)
    - **Strong Bullish Setup:** Price holding above VWAP, both EMAs, and OR High
    - **Strong Bearish Setup:** Price holding below VWAP, both EMAs, and OR Low
    - **Relative Volume:** {rvol:.2f}x average
    - **RVOL Conviction Guide:**
      - Below 0.7x = Low conviction (move may fade)
      - 0.7x – 1.5x = Normal / moderate conviction
      - Above 1.5x = High conviction (move more likely to continue)
      - Above 2.0x = Very high conviction
    - **Risk Management:** 0DTE decays fast. Use tight stops just beyond the entry zone.
    """)