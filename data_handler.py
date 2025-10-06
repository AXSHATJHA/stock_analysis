# data_handler.py
# Created automatically
# data_handler.py
# Created automatically
# data_handler.py

import time
import numpy as np
import pandas as pd
import yfinance as yf
import tensorflow as tf
from datetime import date, timedelta
from sklearn.preprocessing import MinMaxScaler
from utils import create_optimized_tf_datasets

# --- Feature Engineering Functions ---

def calculate_rsi(df, window=14):
    delta = df['Close'].diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=window).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=window).mean()
    rs = gain.div(loss.replace(0, np.nan)).fillna(0)
    df['RSI'] = 100 - (100 / (1 + rs))
    return df

def calculate_macd(df, fast_period=12, slow_period=26, signal_period=9):
    exp1 = df['Close'].ewm(span=fast_period, adjust=False).mean()
    exp2 = df['Close'].ewm(span=slow_period, adjust=False).mean()
    df['MACD'] = exp1 - exp2
    df['Signal_Line'] = df['MACD'].ewm(span=signal_period, adjust=False).mean()
    return df

def add_technical_features(df):
    df['SMA_20'] = df['Close'].rolling(window=20).mean()
    df = calculate_rsi(df)
    df = calculate_macd(df)
    df = df.dropna()
    return df

# --- Data Loading Function ---

def load_data(ticker, max_retries=7, delay_seconds=15):
    end_date = date.today()
    start_date = end_date - timedelta(days=1100)
    print(f"\nFetching data for {ticker} from {start_date} to {end_date}...")
    
    df = pd.DataFrame()
    for attempt in range(max_retries):
        try:
            df = yf.download(tickers=ticker, start=start_date, end=end_date, interval='1d', progress=False, auto_adjust=False)
            if not df.empty:
                print(f"Data successfully retrieved on attempt {attempt + 1}.")
                break
            current_delay = delay_seconds * (2 ** attempt)
            print(f"Attempt {attempt + 1}/{max_retries}: Data empty. Retrying in {current_delay}s...")
            time.sleep(current_delay)
        except Exception as e:
            if attempt < max_retries - 1:
                current_delay = delay_seconds * (2 ** attempt)
                print(f"Attempt {attempt + 1}/{max_retries} failed (Error: {e}). Retrying in {current_delay}s...")
                time.sleep(current_delay)
            else:
                print(f"Fatal error after {max_retries} attempts: {e}")
                return None
    
    if df.empty:
        print(f"Error: No data found for ticker '{ticker}' after {max_retries} attempts.")
        return None
    
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [col[0] for col in df.columns]
    df.columns = [col.replace('Adj Close', 'Close').capitalize() for col in df.columns]
    df = df.loc[:,~df.columns.duplicated()]
    
    required_cols = ['Open', 'High', 'Low', 'Close', 'Volume']
    df = df[[col for col in required_cols if col in df.columns]].copy(deep=True)
    return df

# --- Sequence Creation ---

def create_sequences(data, time_steps, close_col_index):
    X, y = [], []
    for i in range(len(data) - time_steps):
        X.append(data[i:(i + time_steps)])
        y.append(data[i + time_steps, close_col_index])
    return np.array(X), np.array(y)

# --- Main Data Preparation Pipeline ---

def prepare_data(ticker, time_steps, train_split, batch_size):
    df = load_data(ticker)
    if df is None: return None
    
    df_featured = add_technical_features(df)
    if df_featured is None or df_featured.empty:
        print("Error: Not enough data to create features.")
        return None
        
    df_featured = df_featured.astype(tf.keras.backend.floatx())
    
    # *** DATA LEAKAGE CORRECTION ***
    # 1. Split data into train and test sets BEFORE scaling
    train_size = int(len(df_featured) * train_split)
    train_df = df_featured.iloc[:train_size]
    test_df = df_featured.iloc[train_size:]
    
    # 2. Fit scalers ONLY on training data
    scalers = {}
    for col in train_df.columns:
        scaler = MinMaxScaler(feature_range=(0, 1))
        train_df[col] = scaler.fit_transform(train_df[[col]])
        scalers[col] = scaler
    
    # 3. Transform test data using the scalers fitted on train data
    for col in test_df.columns:
        if col in scalers:
            test_df[col] = scalers[col].transform(test_df[[col]])

    # 4. Create sequences from scaled data
    feature_columns = df_featured.columns.tolist()
    close_col_index = feature_columns.index('Close')
    
    X_train, y_train = create_sequences(train_df.values, time_steps, close_col_index)
    X_test, y_test = create_sequences(test_df.values, time_steps, close_col_index)

    if len(X_train) == 0 or len(X_test) == 0:
        print(f"Error: Not enough data to create sequences with TIME_STEPS={time_steps}.")
        return None
    
    train_ds, test_ds = create_optimized_tf_datasets(X_train, y_train, X_test, y_test, batch_size)
    
    return {
        'df_featured': df_featured,
        'X_train': X_train, 'y_train': y_train,
        'X_test': X_test, 'y_test': y_test,
        'train_ds': train_ds, 'test_ds': test_ds,
        'scalers': scalers,
        'feature_columns': feature_columns,
        'test_dates': df_featured.index[train_size + time_steps:]
    }