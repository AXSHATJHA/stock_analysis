# model_builder.py
# Created automatically
# model_builder.py
# Created automatically
# model_builder.py

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Bidirectional, LSTM, Dense, Dropout

def build_and_train_model(data_bundle, time_steps, epochs, seed):
    X_train = data_bundle['X_train']
    train_ds = data_bundle['train_ds']
    test_ds = data_bundle['test_ds']
    n_features = X_train.shape[2]

    print(f"\nBuilding and training model with {n_features} features...")

    strategy = tf.distribute.OneDeviceStrategy(device="/gpu:0")
    with strategy.scope():
        initializer = tf.keras.initializers.GlorotUniform(seed=seed)
        model = Sequential([
            Bidirectional(LSTM(
                units=50, return_sequences=True,
                kernel_initializer=initializer,
                recurrent_initializer=initializer,
                unroll=True), input_shape=(time_steps, n_features)
            ),
            Dropout(0.2, seed=seed),
            Bidirectional(LSTM(
                units=50,
                kernel_initializer=initializer,
                recurrent_initializer=initializer,
                unroll=True)
            ),
            Dropout(0.2, seed=seed),
            Dense(units=1)
        ])
        model.compile(optimizer='adam', loss='mean_squared_error')
    
    history = model.fit(train_ds, epochs=epochs, validation_data=test_ds, verbose=0)
    
    print("Training complete. Last Validation Loss: {:.6f}".format(history.history['val_loss'][-1]))
    return model