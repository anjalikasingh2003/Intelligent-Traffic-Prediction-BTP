import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, LSTM, Dense, Dropout, Reshape

class LSTMPredictorMulti:

    def __init__(
        self,
        num_features,
        sequence_length=6,
        prediction_horizon=6,
        lstm_units=256,
        dropout=0.2,
        learning_rate=1e-4
    ):
        self.num_features = num_features
        self.sequence_length = sequence_length
        self.prediction_horizon = prediction_horizon
        self.lstm_units = lstm_units
        self.dropout = dropout
        self.learning_rate = learning_rate

        self.model = self._build_model()

    # -----------------------------------------------------

    def _build_model(self):
        inputs = Input(shape=(self.sequence_length, self.num_features), name="lstm_input")

        # LSTM encoder
        x = LSTM(self.lstm_units, return_sequences=False, name="lstm_encoder")(inputs)
        x = Dropout(self.dropout)(x)

        # output prediction for future (pred_horizon × features)
        x = Dense(self.prediction_horizon * self.num_features, activation="sigmoid", name="dense_out")(x)

        outputs = Reshape((self.prediction_horizon, self.num_features), name="future_seq")(x)

        model = Model(inputs, outputs, name="LSTMPredictorMulti")
        model.compile(
            optimizer=tf.keras.optimizers.Adam(self.learning_rate),
            loss="binary_crossentropy",
            metrics=["accuracy"]
        )
        return model

    # -----------------------------------------------------

    def train_on_dataset(self, X, Y, epochs=10, batch_size=32, verbose=1, callbacks=None):
        return self.model.fit(
            X, Y,
            epochs=epochs,
            batch_size=batch_size,
            verbose=verbose,
            validation_split=0.1,
            callbacks=callbacks
        )

    # -----------------------------------------------------

    def save_model(self, path):
        self.model.save(path)

    def load_model(self, path):
        self.model = tf.keras.models.load_model(path)

    # -----------------------------------------------------

    def predict_sequence(self, seq):
        seq = np.array(seq)

        # pad or crop
        if seq.shape[0] < self.sequence_length:
            pad = np.zeros((self.sequence_length, self.num_features))
            pad[-seq.shape[0]:] = seq
            seq = pad
        else:
            seq = seq[-self.sequence_length:]

        seq = seq.reshape(1, self.sequence_length, self.num_features)
        pred = self.model.predict(seq, verbose=0)[0]
        return pred

    def summary(self):
        self.model.summary()
