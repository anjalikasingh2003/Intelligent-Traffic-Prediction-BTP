import numpy as np
import tensorflow as tf
from lstm_model2 import LSTMPredictorMulti
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint

def train_lstm(X_path, Y_path, seq_len=9, pred_horizon=3, num_features=80):

    X = np.load(X_path)
    Y = np.load(Y_path)

    model = LSTMPredictorMulti(
        num_features=num_features,
        sequence_length=seq_len,
        prediction_horizon=pred_horizon,
        lstm_units=256,
        dropout=0.2,
        learning_rate=1e-4
    )

    model.summary()

    callbacks = [
        EarlyStopping(
            monitor="val_loss",
            patience=5,
            restore_best_weights=True
        ),
        ModelCheckpoint(
            "best_lstm.h5",
            monitor="val_loss",
            save_best_only=True,
            save_weights_only=False
        )
    ]


    model.train_on_dataset(X, Y, epochs=50, batch_size=32, verbose=1, callbacks=callbacks)

    model.save_model("lstm_on_dqn_six_to_six.h5")
    print("[DONE] LSTM saved.")

if __name__ == "__main__":
    train_lstm(
        X_path="experiments/dqn_data_six/X.npy",
        Y_path="experiments/dqn_data_six/Y.npy",
        seq_len=6,
        pred_horizon=6,
        num_features=80
    )
