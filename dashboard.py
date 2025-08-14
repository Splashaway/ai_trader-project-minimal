import streamlit as st
import pandas as pd
import config
from run_pipeline import download_data, train_model, generate_signal

st.set_page_config(page_title="AI Trading Bot (Minimal)", layout="wide")
st.title("📈 AI Trading Bot — Minimal (no RSI/MACD)")

signals = []
errors = []
for stock in config.STOCKS:
    try:
        df = download_data(stock)
        model = train_model(df)
        signal = generate_signal(model, df)
        signals.append({"symbol": stock, "signal": signal})
    except Exception as e:
        errors.append({"symbol": stock, "error": str(e)})

if signals:
    st.subheader("Trading Signals")
    st.table(pd.DataFrame(signals))

if errors:
    st.subheader("Symbols with issues")
    st.table(pd.DataFrame(errors))

st.subheader("Charts")
for stock in config.STOCKS:
    try:
        df = download_data(stock)
        st.write(f"### {stock}")
        st.line_chart(df[['Close','SMA_5','SMA_20']])
    except Exception as e:
        st.write(f"{stock}: {e}")
