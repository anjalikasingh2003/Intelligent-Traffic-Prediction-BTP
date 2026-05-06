# evaluate_dqn_vs_lstm.py

import os
import numpy as np
import traci
import gc
import psutil
import time
import tensorflow as tf

from utils import import_train_configuration, set_sumo
from generator import TrafficGenerator
from model import TrainModel
from lstm_model2 import LSTMPredictorMulti   # ← using your LSTM model
from dqn_transformer_helpers import get_state_from_traci

def print_mem(prefix=""):
    p = psutil.Process(os.getpid())
    mem = p.memory_info().rss / (1024**2)
    print(f"[MEM] {prefix} PID {p.pid} RSS={mem:.1f} MB")

def evaluate_lstm(
    config,
    sumo_cmd,
    dqn_model_path,
    lstm_model_path,
    episodes=10,
    seq_len=6,
    pred_horizon=6,
    debug=False
):
    num_states  = config['num_states']
    num_actions = config['num_actions']
    max_steps   = config['max_steps']
    n_cars      = config['n_cars_generated']

    # ---------------- Load DQN ---------------- #
    dqn = TrainModel(
        config['num_layers'],
        config['width_layers'],
        config['batch_size'],
        config['learning_rate'],
        input_dim=num_states,
        output_dim=num_actions
    )
    dqn.load_model(dqn_model_path)
    print("[LOAD] DQN loaded.")
    print_mem("after DQN")

    # ---------------- Load LSTM predictor ---------------- #
    lstm = LSTMPredictorMulti(
        num_features=num_states,
        sequence_length=seq_len,
        prediction_horizon=pred_horizon
    )
    lstm.load_model(lstm_model_path)
    print("[LOAD] LSTM model loaded.")
    print_mem("after LSTM")

    get_state = get_state_from_traci(num_states)
    traffic   = TrafficGenerator(max_steps, n_cars)

    rewards = {"SUMO": [], "LSTM": []}
    delays  = {"SUMO": [], "LSTM": []}
    queues  = {"SUMO": [], "LSTM": []}

    state_mse_sum = 0.0
    state_mae_sum = 0.0
    state_acc_sum = 0.0
    state_count   = 0

    action_total  = 0
    action_match  = 0

    for mode in ["SUMO", "LSTM"]:
        print(f"\n=== MODE: {mode} ===\n")

        for ep in range(episodes):
            print(f"[EP {ep}] Running...")
            seed = 9500 + ep
            traffic.generate_routefile(seed)

            traci.start(sumo_cmd)
            print_mem(f"after traci.start ep={ep}")

            step = 0
            seq_buffer = []

            sum_reward = 0
            cum_delay  = 0
            cum_queue  = 0
            old_wait   = 0

            while step < max_steps:
                traci.simulationStep()
                real_state = get_state()

                seq_buffer.append(real_state.copy())
                if len(seq_buffer) > seq_len:
                    seq_buffer.pop(0)

                # ---------------- Select state source ---------------- #
                if mode == "SUMO":
                    input_state = real_state

                else:   # LSTM mode
                    if len(seq_buffer) == seq_len:
                        pred_seq = lstm.predict_sequence(seq_buffer)
                        pred_state = np.array(pred_seq[0]).astype(np.float32)

                        # clean output
                        pred_state = np.nan_to_num(pred_state, nan=0.0)
                        pred_state = np.clip(pred_state, 0.0, 1.0)

                        input_state = pred_state

                        # prediction quality
                        mse = float(np.mean((pred_state - real_state)**2))
                        mae = float(np.mean(np.abs(pred_state - real_state)))
                        acc = float(np.mean((pred_state > 0.5) == (real_state == 1)))

                        state_mse_sum += mse
                        state_mae_sum += mae
                        state_acc_sum += acc
                        state_count += 1

                        # action matching
                        real_act = int(np.argmax(dqn.predict_one(real_state)))
                        pred_act = int(np.argmax(dqn.predict_one(input_state)))

                        action_total += 1
                        if real_act == pred_act:
                            action_match += 1

                    else:
                        input_state = real_state

                # ---------------- DQN chooses action ---------------- #
                q = dqn.predict_one(input_state)
                action = int(np.argmax(q))
                phase = [0, 2, 4, 6][action]
                traci.trafficlight.setPhase("TL", phase)

                # ---------------- Metrics ---------------- #
                queue = (
                    traci.edge.getLastStepHaltingNumber("N2TL") +
                    traci.edge.getLastStepHaltingNumber("S2TL") +
                    traci.edge.getLastStepHaltingNumber("E2TL") +
                    traci.edge.getLastStepHaltingNumber("W2TL")
                )
                cum_queue += queue
                cum_delay += queue

                # reward
                wait = sum_waits()
                reward = old_wait - wait
                if reward < 0:
                    sum_reward += reward
                old_wait = wait

                step += 1

            # cleanup
            traci.close()
            tf.keras.backend.clear_session()
            gc.collect()
            print_mem(f"after episode cleanup")

            rewards[mode].append(sum_reward)
            delays[mode].append(cum_delay)
            queues[mode].append(cum_queue / max_steps)

            print(f"[EP {ep}] Reward={sum_reward} Delay={cum_delay} Queue={cum_queue/max_steps}")

    # -------- Summary -------- #
    def avg(arr): return sum(arr)/len(arr)

    print("\n======= FINAL SUMMARY =======\n")
    print("--- SUMO ---")
    print("Avg Reward:", avg(rewards["SUMO"]))
    print("Avg Delay :", avg(delays["SUMO"]))
    print("Avg Queue :", avg(queues["SUMO"]))

    print("\n--- LSTM ---")
    print("Avg Reward:", avg(rewards["LSTM"]))
    print("Avg Delay :", avg(delays["LSTM"]))
    print("Avg Queue :", avg(queues["LSTM"]))

    print("\n--- LSTM Prediction Quality ---")
    print("MSE :", state_mse_sum / max(1, state_count))
    print("MAE :", state_mae_sum / max(1, state_count))
    print("ACC :", state_acc_sum / max(1, state_count))

    print("\n--- DQN Action Match ---")
    print("Total Samples:", action_total)
    print("Matched:", action_match)
    print("Action Match %:", 100 * action_match / max(1, action_total))


def sum_waits():
    incoming = ["E2TL", "N2TL", "W2TL", "S2TL"]
    total = 0
    for v in traci.vehicle.getIDList():
        if traci.vehicle.getRoadID(v) in incoming:
            total += traci.vehicle.getAccumulatedWaitingTime(v)
    return total


if __name__ == "__main__":
    config = import_train_configuration("training_settings.ini")
    sumo_cmd = set_sumo(config["gui"], config["sumocfg_file_name"], config["max_steps"])

    evaluate_lstm(
        config=config,
        sumo_cmd=sumo_cmd,
        dqn_model_path="/home/anjalika/Downloads/Intelligent-Traffic-Prediction-master/Deep-QLearning-Agent-for-Traffic-Signal-Control-master/TLCS/experiments/dqn_train_2025-12-02_14-06-25/trained_model.keras",
        lstm_model_path="/home/anjalika/Downloads/Intelligent-Traffic-Prediction-master/Deep-QLearning-Agent-for-Traffic-Signal-Control-master/TLCS/lstm_on_dqn_six_to_six.h5",
        episodes=10,
        seq_len=6,
        pred_horizon=6
    )
