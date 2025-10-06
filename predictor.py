# predictor.py
# Created automatically
# predictor.py
# Created automatically
# predictor.py

import numpy as np
import pandas as pd
from datetime import timedelta
from darts import TimeSeries
from darts.models import ExponentialSmoothing
from data_handler import calculate_rsi, calculate_macd

def get_baseline_forecast(df_close, future_days):
    print("\n--- Generating Statistical Baseline Forecast (Darts) ---")
    robust_series = df_close.astype(np.float64)
    try:
        daily_series = robust_series.asfreq('D').fillna(method='ffill')
        series = TimeSeries.from_series(daily_series)
        model = ExponentialSmoothing()
        model.fit(series)
        forecast = model.predict(n=future_days)
        return forecast.values().flatten()
    except Exception as e:
        print(f"Warning: Darts forecast failed ({e}). Falling back to naive projection.")
        last_price = robust_series.iloc[-1]
        return np.array([last_price] * future_days)

def recursive_forecast(model, data_bundle, time_steps, future_days, baseline_forecast):
    print(f"\nForecasting {future_days} days into the future (Recursive strategy)...")
    
    df = data_bundle['df_featured']
    scalers = data_bundle['scalers']
    feature_columns = data_bundle['feature_columns']
    
    recent_prices = df['Close'].values[-time_steps:].tolist()
    
    # Get initial sequence from the last `time_steps` of the original data
    last_sequence_scaled = np.array([scalers[col].transform(df[[col]].iloc[-time_steps:]) for col in feature_columns])
    last_sequence_scaled = np.transpose(last_sequence_scaled.reshape(len(feature_columns), time_steps))
    last_sequence_scaled = last_sequence_scaled.reshape(1, time_steps, len(feature_columns))

    future_predictions_scaled = []
    close_col_index = feature_columns.index('Close')
    
    for i in range(future_days):
        next_pred_scaled = model.predict(last_sequence_scaled, verbose=0)[0][0]
        future_predictions_scaled.append(next_pred_scaled)
        
        predicted_price = scalers['Close'].inverse_transform([[next_pred_scaled]])[0][0]
        recent_prices.pop(0)
        recent_prices.append(predicted_price)
        
        # Create a temporary dataframe to recalculate features for the new day
        temp_df = pd.DataFrame({'Close': recent_prices})
        temp_df['SMA_20'] = temp_df['Close'].rolling(window=20).mean()
        temp_df = calculate_rsi(temp_df)
        temp_df = calculate_macd(temp_df)
        
        # Get the latest calculated features
        new_day_features = temp_df.iloc[-1].to_dict()
        new_day_input = last_sequence_scaled[0, -1, :].copy()

        # Scale and update each feature in the input vector
        for j, col in enumerate(feature_columns):
            if col in new_day_features and col in scalers:
                new_day_input[j] = scalers[col].transform([[new_day_features[col]]])[0, 0]
        
        last_sequence_scaled = np.append(last_sequence_scaled[:, 1:, :], new_day_input.reshape(1, 1, len(feature_columns)), axis=1)

    future_predictions = scalers['Close'].inverse_transform(np.array(future_predictions_scaled).reshape(-1, 1))[:, 0]
    
    last_date = df.index[-1].date()
    future_dates = [last_date + timedelta(days=i) for i in range(1, future_days + 1)]
    
    return future_predictions, future_dates