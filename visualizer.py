# visualizer.py
# Created automatically
# visualizer.py
# Created automatically
# visualizer.py

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from datetime import timedelta
from math import sqrt
from sklearn.metrics import mean_squared_error

def plot_results(ticker, data_bundle, model, future_predictions, future_dates, baseline_forecast):
    print("\n--- Calculating Metrics and Generating Plot ---")
    
    # Unpack necessary data from the bundle
    df = data_bundle['df_featured']
    X_test = data_bundle['X_test']
    y_test = data_bundle['y_test']
    scalers = data_bundle['scalers']
    test_dates = data_bundle['test_dates']
    
    # Calculate RMSE on the test set
    predictions_scaled = model.predict(X_test.astype(np.float32), verbose=0)
    predictions = scalers['Close'].inverse_transform(predictions_scaled)
    actual_prices = scalers['Close'].inverse_transform(y_test.reshape(-1, 1))
    rmse = sqrt(mean_squared_error(actual_prices, predictions))
    print(f"Root Mean Squared Error (RMSE) on test data: {rmse:.2f}")

    # Plotting
    plt.figure(figsize=(18, 9))
    plt.plot(df.index, df['Close'], color='gray', label=f"Historical {ticker} Price")
    plt.plot(test_dates, predictions, color='red', linestyle='--', label=f"Predicted (Test Set)")
    plt.plot(future_dates, future_predictions, color='green', marker='o', label=f"Forecasted (LSTM)")
    plt.plot(future_dates, baseline_forecast, color='blue', linestyle=':', label=f"Statistical Baseline")
    
    plt.title(f"{ticker} Stock Price Prediction")
    plt.xlabel('Date')
    plt.ylabel('Close Price')
    plt.legend()
    plt.grid(True)
    
    plt.gca().xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m-%d'))
    plt.gca().xaxis.set_major_locator(mdates.DayLocator(interval=90))
    plt.gcf().autofmt_xdate()
    
    plt.show()