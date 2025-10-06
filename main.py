# main.py
# Created automatically
# main.py
# Created automatically
# main.py

import config
import utils
import data_handler
import model_builder
import predictor
import visualizer

def run_prediction_pipeline():
    """Main loop to handle user input and sequence the modular pipeline."""
    utils.setup_gpu()
    utils.configure_tensorflow_for_determinism(seed=config.SEED)

    while True:
        ticker = input("\nEnter a stock ticker (e.g., AAPL, RELIANCE.NS) or 'q' to quit: ").upper()
        if ticker == 'Q':
            print("Exiting program.")
            break
        
        # 1. Prepare Data
        data_bundle = data_handler.prepare_data(
            ticker=ticker,
            time_steps=config.TIME_STEPS,
            train_split=config.TRAIN_SPLIT,
            batch_size=config.BATCH_SIZE
        )
        if data_bundle is None: continue
        
        # 2. Build and Train Model
        model = model_builder.build_and_train_model(
            data_bundle=data_bundle,
            time_steps=config.TIME_STEPS,
            epochs=config.EPOCHS,
            seed=config.SEED
        )
        
        # 3. Get Baseline and LSTM Forecasts
        baseline_forecast = predictor.get_baseline_forecast(
            df_close=data_bundle['df_featured']['Close'],
            future_days=config.FUTURE_DAYS
        )
        future_predictions, future_dates = predictor.recursive_forecast(
            model=model,
            data_bundle=data_bundle,
            time_steps=config.TIME_STEPS,
            future_days=config.FUTURE_DAYS,
            baseline_forecast=baseline_forecast
        )
        
        # 4. Visualize Results
        visualizer.plot_results(
            ticker=ticker,
            data_bundle=data_bundle,
            model=model,
            future_predictions=future_predictions,
            future_dates=future_dates,
            baseline_forecast=baseline_forecast
        )

if __name__ == "__main__":
    run_prediction_pipeline()