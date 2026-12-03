import tensorflow as tf
import numpy as np

def build_and_train_model(X_train, y_train, X_val, y_val):
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(128,)),
        tf.keras.layers.Reshape((128, 1)),
        tf.keras.layers.Conv1D(8, kernel_size=3, activation="relu"),
        tf.keras.layers.GlobalMaxPooling1D(),
        tf.keras.layers.Dense(1, activation="sigmoid"),
    ])

    model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
    model.fit(
        np.array(X_train), np.array(y_train),
        validation_data=(np.array(X_val), np.array(y_val)),
        epochs=10,
        batch_size=32
    )
    return model
