# evaluate_dqn_vs_bilstm_safe.py

import os
import numpy as np
import traci
import gc
import psutil
import time
import tensorflow as tf

from utils import import_train_configuration, set_sumo
from generator import TrafficGenerator
from doubledqn import TrainModel
from bilstm_model import BiLSTMPredictorMulti
from dqn_transformer_helpers import get_state_from_traci


# ============================================================
# Memory debug
# ============================================================
def print_mem(prefix=""):
    p = psutil.Process(os.getpid())
    mem = p.memory_info().rss / (1024**2)
    print(f"[MEM] {prefix} PID {p.pid} RSS={mem:.1f} MB")


# ============================================================
# Evaluation
# ============================================================
def evaluate(
    config,
    sumo_cmd,
    dqn_model_path,
    bilstm_model_path,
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

    # ---------------- Load BiLSTM ---------------- #
    bilstm = BiLSTMPredictorMulti(
        num_features=num_states,
        sequence_length=seq_len,
        prediction_horizon=pred_horizon
    )
    bilstm.load_model(bilstm_model_path)
    print("[LOAD] BiLSTM loaded.")
    print_mem("after BiLSTM")

    get_state = get_state_from_traci(num_states)
    traffic   = TrafficGenerator(max_steps, n_cars)

    rewards = {"SUMO": [], "BILSTM": []}
    delays  = {"SUMO": [], "BILSTM": []}
    queues  = {"SUMO": [], "BILSTM": []}

    state_mse_sum = 0.0
    state_mae_sum = 0.0
    state_acc_sum = 0.0
    state_count   = 0

    action_total  = 0
    action_match  = 0

    # ============================================================
    # MAIN LOOP
    # ============================================================
    for mode in ["SUMO", "BILSTM"]:
        print(f"\n=== MODE: {mode} ===\n")

        for ep in range(episodes):
            print(f"[MODE {mode}] Episode {ep}")
            seed = 9000 + ep
            traffic.generate_routefile(seed)

            traci.start(sumo_cmd)
            print_mem(f"after traci.start ep={ep}")

            step = 0
            seq_buffer = []

            sum_reward = 0.0
            cum_delay  = 0.0
            cum_queue  = 0.0
            old_wait = 0.0

            try:
                while step < max_steps:
                    traci.simulationStep()
                    real_state = get_state()

                    # maintain sequence buffer
                    seq_buffer.append(real_state.copy())
                    if len(seq_buffer) > seq_len:
                        seq_buffer.pop(0)

                    # ---------------- MODE SWITCH ---------------- #
                    if mode == "SUMO":
                        input_state = real_state

                    else:  # BILSTM
                        if len(seq_buffer) == seq_len:
                            pred_seq = bilstm.predict_sequence(seq_buffer)

                            if pred_seq is None:
                                input_state = real_state
                            else:
                                pred_state = np.array(pred_seq[0]).astype(np.float32)

                                # sanitize
                                pred_state = np.nan_to_num(pred_state, nan=0.0, posinf=1.0, neginf=0.0)
                                pred_state = np.clip(pred_state, 0.0, 1.0)

                                input_state = pred_state

                                # -------- Metrics -------- #
                                mse = np.mean((pred_state - real_state) ** 2)
                                mae = np.mean(np.abs(pred_state - real_state))
                                acc = np.mean((pred_state > 0.5) == (real_state == 1))

                                state_mse_sum += mse
                                state_mae_sum += mae
                                state_acc_sum += acc
                                state_count += 1

                                # -------- Action Match -------- #
                                real_q = dqn.predict_one(real_state)
                                pred_q = dqn.predict_one(pred_state)

                                if np.argmax(real_q) == np.argmax(pred_q):
                                    action_match += 1
                                action_total += 1
                        else:
                            input_state = real_state

                    # ---------------- DQN Action ---------------- #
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

                    wait = sum_waits()
                    reward = old_wait - wait
                    if reward < 0:
                        sum_reward += reward
                    old_wait = wait

                    step += 1

                    if debug and step > 200:
                        break

            finally:
                traci.close()
                tf.keras.backend.clear_session()
                gc.collect()
                time.sleep(0.2)
                print_mem(f"after cleanup ep={ep}")

            rewards[mode].append(sum_reward)
            delays[mode].append(cum_delay)
            queues[mode].append(cum_queue / max_steps)

            print(f"[EP {ep}] Reward={sum_reward:.1f} Delay={cum_delay}")

    # ============================================================
    # FINAL SUMMARY
    # ============================================================
    def avg(x): return sum(x)/len(x) if x else 0.0

    print("\n=========== FINAL SUMMARY ===========\n")

    print("--- SUMO ---")
    print("Avg Reward:", avg(rewards["SUMO"]))
    print("Avg Delay :", avg(delays["SUMO"]))
    print("Avg Queue :", avg(queues["SUMO"]))

    print("\n--- BILSTM ---")
    print("Avg Reward:", avg(rewards["BILSTM"]))
    print("Avg Delay :", avg(delays["BILSTM"]))
    print("Avg Queue :", avg(queues["BILSTM"]))

    print("\n--- State Metrics ---")
    print("MSE :", state_mse_sum / max(1, state_count))
    print("MAE :", state_mae_sum / max(1, state_count))
    print("Acc :", state_acc_sum / max(1, state_count))

    print("\n--- Action Match ---")
    print("Match %:", 100 * action_match / max(1, action_total))


# ============================================================
# Helper
# ============================================================
def sum_waits():
    incoming = ["E2TL", "N2TL", "W2TL", "S2TL"]
    total = 0
    for v in traci.vehicle.getIDList():
        try:
            if traci.vehicle.getRoadID(v) in incoming:
                total += traci.vehicle.getAccumulatedWaitingTime(v)
        except:
            pass
    return total


# ============================================================
# MAIN
# ============================================================
if __name__ == "__main__":
    config = import_train_configuration("training_settings.ini")
    sumo_cmd = set_sumo(
        config['gui'],
        config['sumocfg_file_name'],
        config['max_steps']
    )

    evaluate(
        config=config,
        sumo_cmd=sumo_cmd,
        dqn_model_path="/home/anjalika/BTP_8th/Deep-QLearning-Agent-for-Traffic-Signal-Control-master/TLCS/experiments/dueling_ddqn_train_2026-04-30_19-10-02/trained_model.keras",
        bilstm_model_path="/home/anjalika/BTP_8th/Deep-QLearning-Agent-for-Traffic-Signal-Control-master/TLCS/bilstm_6_6_dueling_ratio_on_dqn.h5",
        episodes=10,
        seq_len=6,
        pred_horizon=6
    )
