# ================================================================
# Fixed model.py for TensorFlow 2.12+  (NO legacy H5 loading)
# ================================================================

import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

import tensorflow as tf
import numpy as np
import sys

from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.utils import plot_model


class TrainModel:
    def __init__(self, num_layers, width, batch_size, learning_rate, input_dim, output_dim):
        self._input_dim = input_dim
        self._output_dim = output_dim
        self._batch_size = batch_size
        self._learning_rate = learning_rate
        self._model = self._build_model(num_layers, width)

    # --------------------------------------------------------------

    def _build_model(self, num_layers, width):
        """Build a normal feed-forward model."""
        inputs = keras.Input(shape=(self._input_dim,), name="state_input")

        x = layers.Dense(width, activation='relu')(inputs)
        for _ in range(num_layers):
            x = layers.Dense(width, activation='relu')(x)

        outputs = layers.Dense(self._output_dim, activation='linear')(x)

        model = keras.Model(inputs, outputs, name="DQN_Model")
        model.compile(
            loss="mse",
            optimizer=Adam(learning_rate=self._learning_rate)
        )
        return model

    # --------------------------------------------------------------

    def predict_one(self, state):
        state = np.reshape(state, (1, self._input_dim))
        return self._model.predict(state, verbose=0)

    def predict_batch(self, states):
        return self._model.predict(states, verbose=0)

    def train_batch(self, states, q_sa):
        self._model.fit(states, q_sa, epochs=1, verbose=0)

    # --------------------------------------------------------------
    # NEW SAVE METHOD (NO H5 — uses modern .keras format)
    # --------------------------------------------------------------

    def save_model(self, path):
        save_path = os.path.join(path, "trained_model.keras")
        self._model.save(save_path)
        print(f"[SAVE] DQN model saved to {save_path}")

        # optional visualization
        plot_model(
            self._model,
            to_file=os.path.join(path, "model_structure.png"),
            show_shapes=True,
            show_layer_names=True
        )

    # --------------------------------------------------------------
    # NEW LOAD METHOD (loads modern .keras file)
    # --------------------------------------------------------------

    def load_model(self, path):
        self._model = keras.models.load_model(path, compile=True)
        print(f"[LOAD] DQN model loaded from: {path}")

    # --------------------------------------------------------------

    @property
    def input_dim(self):
        return self._input_dim

    @property
    def output_dim(self):
        return self._output_dim

    @property
    def batch_size(self):
        return self._batch_size


# =====================================================================

class TestModel:
    def __init__(self, input_dim, model_path):
        self._input_dim = input_dim
        self._model = keras.models.load_model(model_path, compile=True)

    def predict_one(self, state):
        state = np.reshape(state, (1, self._input_dim))
        return self._model.predict(state, verbose=0)

    @property
    def input_dim(self):
        return self._input_dim
