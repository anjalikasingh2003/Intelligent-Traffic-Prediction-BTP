"""
Collect trajectories from SUMO while a trained DQN controls the lights.

We extract:
    X: (seq_len past states)
    Y: (pred_horizon future states)
"""

import os
import argparse
import numpy as np
import traci
from generator import TrafficGenerator
from utils import import_train_configuration, set_sumo
from doubledqn import TrainModel
from dqn_transformer_helpers import get_state_from_traci


def load_dqn(model_path, num_states, num_actions):
    """Load a TrainModel wrapper from saved .h5 file."""
    mdl = TrainModel(
        num_layers=4,
        width=400,
        batch_size=100,
        learning_rate=0.001,
        input_dim=num_states,
        output_dim=num_actions
    )
    mdl.load_model(model_path)
    return mdl


def collect(config, sumo_cmd, dqn_model_path, episodes, seq_len, pred_horizon, out_dir):

    os.makedirs(out_dir, exist_ok=True)

    num_states = config['num_states']
    max_steps  = config['max_steps']

    traffic = TrafficGenerator(max_steps, config['n_cars_generated'])

    dqn = load_dqn(dqn_model_path, num_states, config['num_actions'])
    get_state = get_state_from_traci(num_states)

    X_list, Y_list = [], []

    print(f"[DATA] Collecting {episodes} episodes under DQN control...")

    for ep in range(episodes):
        seed = 7000 + ep
        print(f"\n[EP {ep}] seed={seed}")

        traffic.generate_routefile(seed)
        traci.start(sumo_cmd)

        states = []

        # No yellow phases — only green duration per DQN action
        for step in range(max_steps):

            traci.simulationStep()

            s = get_state()
            states.append(s)

            q = dqn.predict_one(s)
            action = int(np.argmax(q))

            # apply green phase selection exactly like training
            phase = [0, 2, 4, 6][action]
            traci.trafficlight.setPhase("TL", phase)

        traci.close()

        # sliding window for (X,Y)
        states = np.array(states)
        T = states.shape[0]
        window = seq_len + pred_horizon

        for i in range(T - window):
            X_list.append(states[i: i + seq_len])
            Y_list.append(states[i + seq_len: i + window])

    X = np.array(X_list)
    Y = np.array(Y_list)

    print("[DATA] X shape:", X.shape, " Y shape:", Y.shape)

    np.save(os.path.join(out_dir, "X.npy"), X)
    np.save(os.path.join(out_dir, "Y.npy"), Y)

    print("[DONE] Saved trajectory dataset.")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="training_settings.ini")
    p.add_argument("--dqn_model", required=True)
    p.add_argument("--episodes", type=int, default=15)
    p.add_argument("--seq_len", type=int, default=6)
    p.add_argument("--pred_horizon", type=int, default=6)
    p.add_argument("--out_dir", default="./experiments/double_dqn_data_6_ratio")

    args = p.parse_args()

    cfg = import_train_configuration(args.config)
    sumo_cmd = set_sumo(cfg['gui'], cfg['sumocfg_file_name'], cfg['max_steps'])

    collect(cfg, sumo_cmd, args.dqn_model, args.episodes, args.seq_len, args.pred_horizon, args.out_dir)
