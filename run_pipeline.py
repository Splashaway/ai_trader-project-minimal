import pandas as pd
import numpy as np
import yfinance as yf
from sklearn.ensemble import RandomForestClassifier
import config

def download_data(symbol: str) -> pd.DataFrame:
    df = yf.download(symbol, start=config.START_DATE, end=config.END_DATE, auto_adjust=True, progress=False, threads=False)
    if df is None or df.empty:
        raise ValueError(f"No data found for {symbol}")
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    close = pd.to_numeric(df['Close'], errors='coerce').astype(float)
    df = df.loc[close.notna()].copy()
    if len(df) < 30:
        raise ValueError(f"Not enough rows after cleaning for {symbol}")
    df['SMA_5'] = close.rolling(5).mean()
    df['SMA_20'] = close.rolling(20).mean()
    df['Target'] = np.where(close.shift(-1) > close, 1, 0)
    df = df.dropna().copy()
    return df

def train_model(df: pd.DataFrame):
    X = df[['SMA_5', 'SMA_20']]
    y = df['Target']
    model = RandomForestClassifier(n_estimators=200, max_depth=5, random_state=42)
    model.fit(X, y)
    return model

def generate_signal(model, latest_df: pd.DataFrame) -> str:
    X_last = latest_df[['SMA_5', 'SMA_20']].iloc[-1:].values
    pred = model.predict(X_last)[0]
    return "BUY" if pred == 1 else "SELL"

if __name__ == "__main__":
    signals = []
    for ticker in config.STOCKS:
        print(f"Processing {ticker}…")
        data = download_data(ticker)
        model = train_model(data)
        sig = generate_signal(model, data)
        signals.append({"symbol": ticker, "signal": sig})
    print("Signals:", signals)
