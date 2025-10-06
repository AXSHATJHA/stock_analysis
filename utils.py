# utils.py
# Created automatically
# utils.py
# Created automatically
# utils.py

import os
import random
import numpy as np
import tensorflow as tf

def configure_tensorflow_for_determinism(seed=42):
    """
    Sets seeds and environment variables for reproducible results with TensorFlow.
    """
    os.environ['PYTHONHASHSEED'] = str(seed)
    os.environ['TF_DETERMINISTIC_OPS'] = '1'
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)
    print(f"Seeds set for Python, NumPy, and TensorFlow with seed={seed}")

def setup_gpu():
    """
    Configures GPU memory growth to prevent runtime errors.
    """
    if tf.config.list_physical_devices('GPU'):
        print("GPU Detected. Configuring memory growth.")
        gpus = tf.config.experimental.list_physical_devices('GPU')
        if gpus:
            try:
                for gpu in gpus:
                    tf.config.experimental.set_memory_growth(gpu, True)
            except RuntimeError as e:
                print(f"Runtime error during GPU setup: {e}")
    else:
        print("Running on CPU.")

def create_optimized_tf_datasets(X_train, y_train, X_test, y_test, batch_size):
    """
    Creates optimized tf.data.Dataset objects for training and validation.
    """
    train_ds = tf.data.Dataset.from_tensor_slices((X_train, y_train))
    train_ds = train_ds.cache().shuffle(len(X_train)).batch(batch_size).prefetch(tf.data.AUTOTUNE)

    test_ds = tf.data.Dataset.from_tensor_slices((X_test, y_test))
    test_ds = test_ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)

    print("Optimized tf.data.Datasets created.")
    return train_ds, test_ds