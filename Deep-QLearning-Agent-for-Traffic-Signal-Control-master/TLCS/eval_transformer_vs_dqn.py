



# evaluate_dqn_vs_transformer_safe.py
import os
import datetime
import numpy as np
import traci
import gc
import psutil
import time
import sys

from utils import import_train_configuration, set_sumo
from generator import TrafficGenerator
from doubledqn import TrainModel
from transformer_6to6 import TransformerPredictorMulti
from dqn_transformer_helpers import get_state_from_traci
import tensorflow as tf

def print_mem(prefix=""):
    p = psutil.Process(os.getpid())
    mem = p.memory_info().rss / (1024**2)
    print(f"[MEM] {prefix} PID {p.pid} RSS={mem:.1f} MB")

def evaluate(
    config,
    sumo_cmd,
    dqn_model_path,
    transformer_model_path,
    episodes=10,
    seq_len=6,
    pred_horizon=6,
    debug=False
):
    num_states  = config['num_states']
    num_actions = config['num_actions']
    max_steps   = config['max_steps']
    n_cars      = config['n_cars_generated']

    # ---------------- Load DQN model ---------------- #
    dqn = TrainModel(
        config['num_layers'],
        config['width_layers'],
        config['batch_size'],
        config['learning_rate'],
        input_dim=num_states,
        output_dim=num_actions
    )
    dqn.load_model(dqn_model_path)
    print("[LOAD] DQN model loaded.")
    print_mem("after loading DQN")

    # ---------------- Load Transformer ---------------- #
    transformer = TransformerPredictorMulti(
        num_features=num_states,
        sequence_length=seq_len,
        prediction_horizon=pred_horizon
    )
    transformer.load_model(transformer_model_path)
    print("[LOAD] Transformer model loaded.")
    print_mem("after loading Transformer")

    get_state = get_state_from_traci(num_states)
    traffic   = TrafficGenerator(max_steps, n_cars)

    rewards = {"SUMO": [], "TRANSFORMER": []}
    delays  = {"SUMO": [], "TRANSFORMER": []}
    queues  = {"SUMO": [], "TRANSFORMER": []}

    state_mse_sum = 0.0
    state_mae_sum = 0.0
    state_acc_sum = 0.0
    state_count   = 0

    action_total  = 0
    action_match  = 0

    # Evaluate
    for mode in ["SUMO", "TRANSFORMER"]:
        print(f"\n=== EVALUATING MODE: {mode} ===\n")

        for ep in range(episodes):
            print(f"[MODE {mode}] Starting episode {ep}")
            seed = 9000 + ep
            traffic.generate_routefile(seed)

            # Start SUMO
            try:
                traci.start(sumo_cmd)
            except Exception as e:
                print(f"[ERROR] traci.start failed: {e}")
                raise

            print_mem(f"after traci.start (ep={ep})")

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

                    # keep last seq_len states
                    seq_buffer.append(real_state.copy())
                    if len(seq_buffer) > seq_len:
                        seq_buffer.pop(0)

                    # choose input state
                    if mode == "SUMO":
                        input_state = real_state
                    else:
                        if len(seq_buffer) == seq_len:
                            # transformer returns a (pred_horizon, num_features) array
                            pred_seq = transformer.predict_sequence(seq_buffer)
                            # ensure shape is correct
                            if pred_seq is None:
                                print("[WARN] transformer returned None; using real state")
                                input_state = real_state
                            else:
                                # take first horizon step
                                pred_state = np.array(pred_seq[0]).astype(np.float32)

                                # sanitize: clip to [0,1], replace nans/infs
                                if not np.all(np.isfinite(pred_state)):
                                    print("[WARN] Non-finite values in pred_state; clipping and replacing NaN with 0")
                                    pred_state = np.nan_to_num(pred_state, nan=0.0, posinf=1.0, neginf=0.0)
                                pred_state = np.clip(pred_state, 0.0, 1.0)

                                # if DQN expects binary (0/1) you can threshold:
                                # pred_state_bin = (pred_state > 0.5).astype(np.float32)
                                # input_state = pred_state_bin
                                input_state = pred_state

                                # track prediction metrics (comparing to the real state at current step)
                                mse = float(np.mean((pred_state - real_state) ** 2))
                                mae = float(np.mean(np.abs(pred_state - real_state)))
                                acc = float(np.mean((pred_state > 0.5) == (real_state == 1)))

                                state_mse_sum += mse
                                state_mae_sum += mae
                                state_acc_sum += acc
                                state_count += 1

                                # action comparison (DQN on real vs predicted)
                                real_q = dqn.predict_one(real_state)
                                pred_q = dqn.predict_one(input_state)

                                real_act = int(np.argmax(real_q))
                                pred_act = int(np.argmax(pred_q))

                                action_total += 1
                                if real_act == pred_act:
                                    action_match += 1
                        else:
                            input_state = real_state

                    # get action from DQN using input_state
                    q = dqn.predict_one(input_state)
                    action = int(np.argmax(q))

                    # set phase (no yellow)
                    phase = [0, 2, 4, 6][action]
                    traci.trafficlight.setPhase("TL", phase)

                    # metrics
                    queue = (
                        traci.edge.getLastStepHaltingNumber("N2TL") +
                        traci.edge.getLastStepHaltingNumber("S2TL") +
                        traci.edge.getLastStepHaltingNumber("E2TL") +
                        traci.edge.getLastStepHaltingNumber("W2TL")
                    )
                    cum_queue += queue
                    cum_delay += queue

                    # waits
                    wait = sum_waits()
                    reward = old_wait - wait
                    if reward < 0:
                        sum_reward += reward
                    old_wait = wait

                    step += 1

                    # debug: optionally break early (useful during development)
                    if debug and step > 200:
                        print("[DEBUG] early stopping due to debug flag")
                        break

            except Exception as e:
                print(f"[ERROR] Exception during episode {ep}: {e}")
                # collect SUMO stdout/stderr?
                raise

            finally:
                # always try to close SUMO and free resources
                try:
                    traci.close()
                except Exception:
                    pass

                # clear TF session & python GC to free GPU/CPU memory
                try:
                    tf.keras.backend.clear_session()
                except Exception:
                    pass
                gc.collect()
                time.sleep(0.2)     # small pause so OS reclaims resources
                print_mem(f"after ep cleanup (ep={ep})")

            # store episode metrics
            rewards[mode].append(sum_reward)
            delays[mode].append(cum_delay)
            queues[mode].append(cum_queue / max(1, max_steps))

            print(f"[EP {ep}] Reward={sum_reward:.1f} Delay={cum_delay} Queue={cum_queue/max(1, max_steps):.2f}")
            if debug:
                print("state_count so far:", state_count)
                break

    # Summary
    def avg(x): return sum(x)/len(x) if x else 0.0

    print("\n=========== FINAL SUMMARY ===========\n")
    print("--- SUMO ---")
    print("Avg Reward:", avg(rewards["SUMO"]))
    print("Avg Delay :", avg(delays["SUMO"]))
    print("Avg Queue :", avg(queues["SUMO"]))

    print("\n--- TRANSFORMER ---")
    print("Avg Reward:", avg(rewards["TRANSFORMER"]))
    print("Avg Delay :", avg(delays["TRANSFORMER"]))
    print("Avg Queue :", avg(queues["TRANSFORMER"]))

    print("\n--- State Metrics ---")
    print("MSE :", state_mse_sum / max(1, state_count))
    print("MAE :", state_mae_sum / max(1, state_count))
    print("Acc :", state_acc_sum / max(1, state_count))

    print("\n--- Action Match ---")
    print("Total compared:", action_total)
    print("Matched:", action_match)
    print("Action match rate:", 100 * action_match / max(1, action_total), "%")


def sum_waits():
    incoming = ["E2TL", "N2TL", "W2TL", "S2TL"]
    total = 0
    for v in traci.vehicle.getIDList():
        try:
            if traci.vehicle.getRoadID(v) in incoming:
                total += traci.vehicle.getAccumulatedWaitingTime(v)
        except Exception:
            pass
    return total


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
        dqn_model_path="/home/anjalika/BTP_8th/Deep-QLearning-Agent-for-Traffic-Signal-Control-master/TLCS/experiments/ddqn_train_2026-05-02_19-12-05/double_trained_model.keras",
        transformer_model_path="/home/anjalika/BTP_8th/Deep-QLearning-Agent-for-Traffic-Signal-Control-master/TLCS/transformer_6__6_ratio_on_double_dqn.h5",     
        episodes=10,
        seq_len=6,
        pred_horizon=6,
        debug=False
    )

