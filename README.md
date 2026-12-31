# Stock Price Prediction with LSTM

A deep learning model that predicts a stock's next closing price from its previous 100 days, with a Streamlit app to explore the results.

![Predicted and original GOOG prices on the test period](images/prediction.png)

## How it works

1. Download daily GOOG prices from 2012 to 2022 with `yfinance` (2,761 trading days).
2. Plot 100-day and 200-day moving averages.
3. Split the data 80:20 in time order and scale it with Min-Max scaling.
4. Build 100-day sequences and train a four-layer LSTM (50, 60, 80 and 120 units, with dropout) for 50 epochs using Adam and mean squared error.
5. Predict the test period and plot it against the real prices.

## Files

| File | What it does |
|---|---|
| `Stock_Market_Prediction_Model_Creation.ipynb` | Data, training and evaluation, with saved outputs |
| `app.py` | Streamlit app for any stock symbol |

## Run it

```bash
pip install -r requirements.txt
jupyter notebook Stock_Market_Prediction_Model_Creation.ipynb   # run all cells: trains and saves the model
streamlit run app.py
```

The trained model is not in this repository, so run the notebook before the app.

## Limitations

- The notebook fits a new scaler on the test data, so its test plot is slightly optimistic. `app.py` fits the scaler on the training part only.
- The notebook undoes the scaling without adding the minimum price back, so the plot above shows the right shape but not real dollar values. `app.py` corrects this.
- Each prediction uses the real prices of the previous 100 days. It is a one-day-ahead prediction, not a long-term forecast.
- The model is trained on GOOG only, so results for other symbols are less reliable.
- This is a learning project, not financial advice.

## Research

This project is part of my work *Stock Price Prediction using LSTM based DL model and its comparison with ML algorithms*, presented at ICCSAI-2025, Galgotias University, April 2025. The comparison with Random Forest and Linear Regression is not included in this repository.
