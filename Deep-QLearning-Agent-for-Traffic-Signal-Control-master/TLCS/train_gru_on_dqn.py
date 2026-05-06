"""
Train GRU to predict future SUMO states under DQN transitions.
"""

import numpy as np
from gru_model import GRUPredictorMulti
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint


def train_gru(X_path, Y_path, seq_len=6, pred_horizon=6, num_features=80):

    # -----------------------------------------------------
    # Load dataset
    # -----------------------------------------------------
    X = np.load(X_path)
    Y = np.load(Y_path)

    print("X shape:", X.shape)
    print("Y shape:", Y.shape)

    # -----------------------------------------------------
    # Initialize GRU model
    # -----------------------------------------------------
    model = GRUPredictorMulti(
        num_features=num_features,
        sequence_length=seq_len,
        prediction_horizon=pred_horizon,
        gru_units=128,
        num_layers=2,
        dropout=0.2,
        learning_rate=1e-4
    )

    model.summary()

    # -----------------------------------------------------
    # Callbacks
    # -----------------------------------------------------
    callbacks = [
        EarlyStopping(
            monitor="val_loss",
            patience=10,
            restore_best_weights=True
        ),
        ModelCheckpoint(
            "best_gru.h5",
            monitor="val_loss",
            save_best_only=True,
            save_weights_only=False
        )
    ]

    # -----------------------------------------------------
    # Train model
    # -----------------------------------------------------
    model.train_on_dataset(
        X, Y,
        epochs=50,
        batch_size=32,
        verbose=1,
        callbacks=callbacks
    )

    # -----------------------------------------------------
    # Save final model
    # -----------------------------------------------------
    model.save_model("gru_6_6_ratio_on_dqn.h5")
    print("[DONE] GRU model saved.")


if __name__ == "__main__":
    train_gru(
        X_path="experiments/dqn_data_6_ratio/X.npy",
        Y_path="experiments/dqn_data_6_ratio/Y.npy",
        seq_len=6,
        pred_horizon=6,
        num_features=80
    )