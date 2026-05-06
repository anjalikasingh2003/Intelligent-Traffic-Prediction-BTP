import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Model, load_model
from tensorflow.keras.layers import (
    Input, Dense, Dropout, LSTM, Bidirectional,
    GlobalAveragePooling1D, Reshape
)

# ============================================================
# BiLSTM Predictor (multi-step)
# ============================================================

class BiLSTMPredictorMulti:

    def __init__(
        self,
        num_features,
        sequence_length=6,
        prediction_horizon=6,
        lstm_units=128,
        num_layers=2,
        dropout=0.2,
        learning_rate=1e-4
    ):
        self.num_features = num_features
        self.sequence_length = sequence_length
        self.prediction_horizon = prediction_horizon
        self.lstm_units = lstm_units
        self.num_layers = num_layers
        self.dropout = dropout
        self.learning_rate = learning_rate

        self.model = self._build_model()

    # -------------------------------------------------------------

    def _build_model(self):
        inputs = Input(
            shape=(self.sequence_length, self.num_features),
            name="bilstm_input"
        )

        x = inputs

        # stacked BiLSTM layers
        for i in range(self.num_layers):
            return_sequences = True  # keep sequence for stacking
            x = Bidirectional(
                LSTM(
                    self.lstm_units,
                    return_sequences=return_sequences,
                    dropout=self.dropout
                ),
                name=f"bilstm_{i}"
            )(x)

        # pooling over time
        x = GlobalAveragePooling1D(name="gap")(x)

        # fully connected projection
        x = Dense(256, activation="relu", name="fc1")(x)
        x = Dropout(self.dropout)(x)

        # output projection
        x = Dense(
            self.prediction_horizon * self.num_features,
            activation="sigmoid",
            name="output_projection"
        )(x)

        outputs = Reshape(
            (self.prediction_horizon, self.num_features),
            name="predicted_sequence"
        )(x)

        model = Model(inputs, outputs, name="BiLSTMPredictorMulti")

        model.compile(
            optimizer=tf.keras.optimizers.Adam(self.learning_rate),
            loss="binary_crossentropy",  # same as transformer
            metrics=["accuracy"]
        )

        return model

    # -------------------------------------------------------------

    def train_on_dataset(self, X, Y, epochs=10, batch_size=64, verbose=1, callbacks=None):
        return self.model.fit(
            X, Y,
            epochs=epochs,
            batch_size=batch_size,
            verbose=verbose,
            validation_split=0.1,
            callbacks=callbacks
        )

    # -------------------------------------------------------------

    def save_model(self, path):
        self.model.save(path)

    def load_model(self, path):
        self.model = load_model(path, compile=False)
        print("[LOAD] BiLSTM loaded:", path)

    # -------------------------------------------------------------

    def predict_sequence(self, seq):
        seq = np.array(seq)

        if seq.shape[0] < self.sequence_length:
            pad = np.zeros((self.sequence_length, self.num_features))
            pad[-seq.shape[0]:] = seq
            seq = pad
        else:
            seq = seq[-self.sequence_length:]

        seq = seq.reshape(1, self.sequence_length, self.num_features)
        pred = self.model.predict(seq, verbose=0)[0]
        return pred

    def predict_next_state(self, seq, threshold=None):
        pred = self.predict_sequence(seq)[0]  # first future state

        if threshold is None:
            return pred

        return (pred > threshold).astype(np.float32)

    def summary(self):
        return self.model.summary()