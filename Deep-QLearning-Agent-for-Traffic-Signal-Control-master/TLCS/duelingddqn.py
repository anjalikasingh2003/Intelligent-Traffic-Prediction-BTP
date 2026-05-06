# ================================================================
# Dueling Double DQN Model (Dueling + DDQN + Target Network)
# ================================================================

import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

import tensorflow as tf
import numpy as np

from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.optimizers import Adam


class TrainModel:
    def __init__(self, num_layers, width, batch_size, learning_rate, input_dim, output_dim):
        self._input_dim = input_dim
        self._output_dim = output_dim
        self._batch_size = batch_size
        self._learning_rate = learning_rate

        # Main model
        self._model = self._build_model(num_layers, width)

        # Target model
        self._target_model = self._build_model(num_layers, width)
        self._target_model.set_weights(self._model.get_weights())

    # --------------------------------------------------------------

    def _build_model(self, num_layers, width):
        inputs = keras.Input(shape=(self._input_dim,))

        x = layers.Dense(width, activation='relu')(inputs)
        for _ in range(num_layers):
            x = layers.Dense(width, activation='relu')(x)

        # 🔥 Dueling Architecture

        # Value stream
        value = layers.Dense(1, activation='linear')(x)

        # Advantage stream
        advantage = layers.Dense(self._output_dim, activation='linear')(x)

        # Combine V(s) and A(s,a)
        def combine_streams(inputs):
            v, a = inputs
            return v + (a - tf.reduce_mean(a, axis=1, keepdims=True))

        outputs = layers.Lambda(combine_streams)([value, advantage])

        model = keras.Model(inputs, outputs)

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

    def predict_target(self, states):
        return self._target_model.predict(states, verbose=0)

    def train_batch(self, states, q_values):
        self._model.fit(states, q_values, epochs=1, verbose=0)

    # --------------------------------------------------------------
    # Target network update
    # --------------------------------------------------------------

    def update_target(self):
        self._target_model.set_weights(self._model.get_weights())

    # --------------------------------------------------------------
    # Double DQN training logic
    # --------------------------------------------------------------

    def train_ddqn(self, batch, gamma):
        states = np.array([val[0] for val in batch])
        next_states = np.array([val[3] for val in batch])

        q_current = self.predict_batch(states)
        q_next_main = self.predict_batch(next_states)
        q_next_target = self.predict_target(next_states)

        x = np.zeros((len(batch), self._input_dim))
        y = np.zeros((len(batch), self._output_dim))

        for i, (state, action, reward, next_state) in enumerate(batch):

            # Double DQN logic
            best_action = np.argmax(q_next_main[i])
            target_q = q_next_target[i][best_action]

            q_current[i][action] = reward + gamma * target_q

            x[i] = state
            y[i] = q_current[i]

        self.train_batch(x, y)

    # --------------------------------------------------------------

    def save_model(self, path):
        save_path = os.path.join(path, "trained_model.keras")
        self._model.save(save_path)
        print(f"[SAVE] Model saved to {save_path}")

    def load_model(self, path):
        self._model = keras.models.load_model(path, compile=True)
        self._target_model = keras.models.load_model(path, compile=True)
        print(f"[LOAD] Model loaded from {path}")

    # --------------------------------------------------------------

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