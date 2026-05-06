"""
Train Transformer to predict future SUMO states under DQN transitions.
"""

import numpy as np
import tensorflow as tf
from transformer_6to6 import TransformerPredictorMulti

from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint

def train_transformer(X_path, Y_path, seq_len=6, pred_horizon=6, num_features=80):

    X = np.load(X_path)
    Y = np.load(Y_path)

    model = TransformerPredictorMulti(
        num_features=num_features,
        sequence_length=seq_len,
        prediction_horizon=pred_horizon,
        model_dim=128,
        num_heads=4,
        ff_dim=256,
        num_layers=4,
        learning_rate=1e-4
    )

    model.summary()

    # -----------------------------------------------------
    # ✨ EARLY STOPPING + BEST MODEL CHECKPOINT
    # -----------------------------------------------------
    callbacks = [
        EarlyStopping(
            monitor="val_loss",
            patience=10,          # stop after 5 epochs without improvement
            restore_best_weights=True
        ),
        ModelCheckpoint(
            "best_transformer.h5",
            monitor="val_loss",
            save_best_only=True,
            save_weights_only=False
        )
    ]

    # train
    model.train_on_dataset(
        X, Y,
        epochs=50,
        batch_size=32,
        verbose=1,
        callbacks=callbacks   # <-- add callbacks here
    )

    model.save_model("transformer_6__6_ratio_on_double_dqn.h5")
    print("[DONE] Transformer saved.")

if __name__ == "__main__":
    train_transformer(
        X_path="experiments/double_dqn_data_6_ratio/X.npy",
        Y_path="experiments/double_dqn_data_6_ratio/Y.npy",
        seq_len=6,
        pred_horizon=6,
        num_features=80
    )
