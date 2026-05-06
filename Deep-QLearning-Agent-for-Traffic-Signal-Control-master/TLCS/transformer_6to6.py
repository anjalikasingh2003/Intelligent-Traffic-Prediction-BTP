# transformer_model.py

import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Model, load_model
from tensorflow.keras.layers import (
    Input, Dense, Dropout, LayerNormalization,
    MultiHeadAttention, GlobalAveragePooling1D, Reshape
)

# ============================================================
# Positional Encoding
# ============================================================

class PositionalEncoding(tf.keras.layers.Layer):
    def __init__(self, sequence_length, d_model, **kwargs):
        super().__init__(**kwargs)
        self.sequence_length = sequence_length
        self.d_model = d_model
        self.pos_encoding = self._positional_encoding(sequence_length, d_model)

    def get_config(self):
        config = super().get_config()
        config.update({
            "sequence_length": self.sequence_length,
            "d_model": self.d_model
        })
        return config

    @staticmethod
    def _angles(pos, i, d_model):
        return pos / np.power(10000, (2 * (i // 2)) / np.float32(d_model))

    def _positional_encoding(self, position, d_model):
        angle_rads = self._angles(
            np.arange(position)[:, np.newaxis],
            np.arange(d_model)[np.newaxis, :],
            d_model
        )
        angle_rads[:, 0::2] = np.sin(angle_rads[:, 0::2])
        angle_rads[:, 1::2] = np.cos(angle_rads[:, 1::2])
        pos_encoding = angle_rads[np.newaxis, ...]
        return tf.cast(pos_encoding, dtype=tf.float32)

    def call(self, x):
        return x + self.pos_encoding[:, :tf.shape(x)[1], :]


# ============================================================
# Transformer Encoder Block
# ============================================================

def transformer_encoder_block(x, num_heads=4, ff_dim=256, dropout=0.1, name_prefix=""):
    d_model = x.shape[-1]

    # Self-attention
    attn_output = MultiHeadAttention(
        num_heads=num_heads,
        key_dim=d_model,
        dropout=dropout,
        name=name_prefix + "mha"
    )(x, x)
    attn_output = Dropout(dropout, name=name_prefix + "attn_dropout")(attn_output)
    out1 = LayerNormalization(epsilon=1e-6, name=name_prefix + "ln1")(x + attn_output)

    # Feedforward
    ff_output = Dense(ff_dim, activation="relu", name=name_prefix + "ff1")(out1)
    ff_output = Dense(d_model, name=name_prefix + "ff2")(ff_output)
    ff_output = Dropout(dropout, name=name_prefix + "ff_dropout")(ff_output)

    out2 = LayerNormalization(epsilon=1e-6, name=name_prefix + "ln2")(out1 + ff_output)
    return out2


# ============================================================
# Transformer Predictor (multi-step)
# ============================================================

class TransformerPredictorMulti:

    def __init__(
        self,
        num_features,
        sequence_length=6,
        prediction_horizon=6,
        model_dim=128,
        num_heads=4,
        ff_dim=256,
        num_layers=4,
        learning_rate=1e-4
    ):
        self.num_features = num_features
        self.sequence_length = sequence_length
        self.prediction_horizon = prediction_horizon
        self.model_dim = model_dim
        self.num_heads = num_heads
        self.ff_dim = ff_dim
        self.num_layers = num_layers
        self.learning_rate = learning_rate

        self.model = self._build_model()

    # -------------------------------------------------------------

    def _build_model(self):
        inputs = Input(
            shape=(self.sequence_length, self.num_features),
            name="transformer_input"
        )

        # project 80 → model_dim
        x = Dense(self.model_dim, name="input_projection")(inputs)

        # add positional encoding
        x = PositionalEncoding(
            self.sequence_length,
            self.model_dim,
            name="pos_encoding"
        )(x)

        # stacked encoder blocks
        for i in range(self.num_layers):
            x = transformer_encoder_block(
                x,
                num_heads=self.num_heads,
                ff_dim=self.ff_dim,
                dropout=0.1,
                name_prefix=f"encoder_block_{i}_"
            )

        # pooled representation
        x = GlobalAveragePooling1D(name="gap")(x)

        # predict future sequence
        x = Dense(
            self.prediction_horizon * self.num_features,
            activation="sigmoid",
            name="output_projection"
        )(x)

        outputs = Reshape(
            (self.prediction_horizon, self.num_features),
            name="predicted_sequence"
        )(x)

        model = Model(inputs, outputs, name="TransformerPredictorMulti")
        model.compile(
            optimizer=tf.keras.optimizers.Adam(self.learning_rate),
            loss="binary_crossentropy",  # good for binary occupancy states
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
        custom_objects = {
            "PositionalEncoding": PositionalEncoding,
        }
        self.model = load_model(path, compile=False, custom_objects=custom_objects)
        print("[LOAD] Transformer loaded:", path)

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