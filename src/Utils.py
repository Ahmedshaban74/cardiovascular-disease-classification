import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Input, Dense, Dropout


def build_model(input_dim):
    model = Sequential([
        Input(shape=(input_dim,)),

        Dense(32, activation="relu"),
        Dropout(0.25),

        Dense(64, activation="relu"),
        Dropout(0.25),

        Dense(128, activation="relu"),
        Dropout(0.25),

        Dense(64, activation="relu"),
        Dropout(0.25),

        Dense(32, activation="relu"),
        Dropout(0.25),

        Dense(16, activation="relu"),
        Dropout(0.25),

        Dense(1, activation="sigmoid"),
    ])
    return model


def calculate_class_weights(y_train):
    y_train = np.asarray(y_train).reshape(-1)

    n_0 = np.sum(y_train == 0)
    n_1 = np.sum(y_train == 1)

    if n_0 == 0 or n_1 == 0:
        raise ValueError("Both classes must exist in y_train.")

    w_neg = n_1 / n_0
    w_pos = n_0 / n_1

    return w_neg, w_pos


def weighted_binary_crossentropy(w_neg, w_pos):
    def loss(y_true, y_pred):
        epsilon = keras.backend.epsilon()

        y_true = tf.cast(y_true, tf.float32)
        y_pred = tf.cast(y_pred, tf.float32)

        y_pred = tf.clip_by_value(
            y_pred,
            epsilon,
            1.0 - epsilon
        )

        loss_value = -(
            w_pos * y_true * tf.math.log(y_pred)
            +
            w_neg * (1.0 - y_true) * tf.math.log(1.0 - y_pred)
        )

        return tf.reduce_mean(loss_value)

    return loss