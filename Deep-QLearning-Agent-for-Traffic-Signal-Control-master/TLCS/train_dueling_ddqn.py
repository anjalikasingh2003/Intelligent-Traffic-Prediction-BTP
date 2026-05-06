from __future__ import absolute_import
from __future__ import print_function

import os
import datetime
from shutil import copyfile

from simulation_doubledqn import Simulation
from generator import TrafficGenerator
from memory import Memory
from duelingddqn import TrainModel   # 👈 IMPORTANT (not ddqn)
from visualization import Visualization
from utils import import_train_configuration, set_sumo


def train_dueling_dqn(config, sumo_cmd, experiment_path):

    print("\n[INIT] Initializing Dueling DDQN components...")
    print("[MODEL] Using Dueling DQN (no Double Q)")

    Model = TrainModel(
        config['num_layers'],
        config['width_layers'],
        config['batch_size'],
        config['learning_rate'],
        input_dim=config['num_states'],
        output_dim=config['num_actions']
    )

    MemoryObj = Memory(
        config['memory_size_max'],
        config['memory_size_min']
    )

    TrafficGen = TrafficGenerator(
        config['max_steps'],
        config['n_cars_generated']
    )

    SimulationEnv = Simulation(
        Model,
        MemoryObj,
        TrafficGen,
        sumo_cmd,
        config['gamma'],
        config['max_steps'],
        config['green_duration'],
        config['yellow_duration'],
        config['num_states'],
        config['num_actions'],
        config['training_epochs']
    )

    visualization = Visualization(experiment_path, dpi=96)

    print("\n[TRAIN] Starting Dueling DDQN training...\n")

    for episode in range(config["total_episodes"]):

        epsilon = max(
            config.get("epsilon_min", 0.05),
            config.get("epsilon_start", 1.0) *
            (config.get("epsilon_decay", 0.995) ** episode)
        )

        print(f"=== Episode {episode+1}/{config['total_episodes']} (ε = {epsilon:.4f}) ===")

        sim_time, train_time = SimulationEnv.run(episode, epsilon)

        print(f"[INFO] Episode finished. SimTime={sim_time}s  TrainTime={train_time}s\n")

    print("\n[SAVE] Saving trained Dueling DDQN model...")
    Model.save_model(experiment_path)

    visualization.save_data_and_plot(
        SimulationEnv.reward_store,
        'reward',
        'Episode',
        'Cumulative negative reward'
    )

    visualization.save_data_and_plot(
        SimulationEnv.cumulative_wait_store,
        'delay',
        'Episode',
        'Cumulative delay (s)'
    )

    visualization.save_data_and_plot(
        SimulationEnv.avg_queue_length_store,
        'queue',
        'Episode',
        'Average queue length'
    )

    print(f"[DONE] Dueling DDQN training finished. Results saved in: {experiment_path}")


def main():
    print("[START] Running Dueling DDQN training script...")

    config = import_train_configuration("training_settings.ini")

    sumo_cmd = set_sumo(
        config["gui"],
        config["sumocfg_file_name"],
        config["max_steps"]
    )

    timestamp = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    experiment_path = os.path.join(
        os.getcwd(),
        "experiments",
        f"dueling_dqn_train_{timestamp}"
    )

    os.makedirs(experiment_path, exist_ok=True)

    copyfile(
        "training_settings.ini",
        os.path.join(experiment_path, "training_settings.ini")
    )

    train_dueling_dqn(config, sumo_cmd, experiment_path)


if __name__ == "__main__":
    main()