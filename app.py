"""Streamlit app: compare real closing prices with the LSTM's predictions."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import yfinance as yf
from keras.models import load_model
from sklearn.preprocessing import MinMaxScaler

MODEL_PATH = Path(__file__).parent / "Stock Predictions Model.keras"
START, END = "2012-01-01", "2022-12-31"
WINDOW = 100  # days of history used for each prediction


def make_sequences(scaled, window=WINDOW):
    """Turn a scaled price column into (last `window` days, next day) pairs."""
    x = np.array([scaled[i - window:i] for i in range(window, len(scaled))])
    y = np.array([scaled[i, 0] for i in range(window, len(scaled))])
    return x, y


def prepare_test_data(close, window=WINDOW):
    """80:20 split in time order. The scaler only sees the training part."""
    prices = np.asarray(close, dtype=float).reshape(-1, 1)
    split = int(len(prices) * 0.80)
    scaler = MinMaxScaler().fit(prices[:split])
    x, y = make_sequences(scaler.transform(prices[split - window:]), window)
    return x, y, scaler


def line_chart(series, xlabel="Date"):
    fig, ax = plt.subplots(figsize=(8, 6))
    for label, (values, colour) in series.items():
        ax.plot(values, colour, label=label)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Price")
    ax.legend()
    st.pyplot(fig)
    plt.close(fig)


def main():
    st.header("Stock Market Predictor")
    if not MODEL_PATH.exists():
        st.error("Model file not found. Run the notebook first to train and save it.")
        st.stop()

    symbol = st.text_input("Enter stock symbol", "GOOG").strip().upper()
    data = yf.download(symbol, start=START, end=END)
    if data.empty or len(data) < 5 * WINDOW:
        st.error("Not enough price data for this symbol.")
        st.stop()

    close = data["Close"]
    if isinstance(close, pd.DataFrame):  # newer yfinance returns one column per symbol
        close = close.iloc[:, 0]
    close = close.dropna()

    st.subheader("Stock data")
    st.write(data)

    ma50, ma100, ma200 = (close.rolling(n).mean() for n in (50, 100, 200))
    st.subheader("Price vs MA50")
    line_chart({"Price": (close, "g"), "MA50": (ma50, "r")})
    st.subheader("Price vs MA50 vs MA100")
    line_chart({"Price": (close, "g"), "MA50": (ma50, "r"), "MA100": (ma100, "b")})
    st.subheader("Price vs MA100 vs MA200")
    line_chart({"Price": (close, "g"), "MA100": (ma100, "r"), "MA200": (ma200, "b")})

    x, y, scaler = prepare_test_data(close)
    predicted = scaler.inverse_transform(load_model(MODEL_PATH).predict(x))
    actual = scaler.inverse_transform(y.reshape(-1, 1))
    st.subheader("Original price vs predicted price")
    line_chart({"Original price": (actual, "g"), "Predicted price": (predicted, "r")},
               xlabel="Trading days in the test period")


if __name__ == "__main__":
    main()
