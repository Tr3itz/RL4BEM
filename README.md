# RL4BEM
Official repository of "RL4BEM: a Framework for Reinforcement Learning in Building Energy Management".

<div align="center">
    <img src="misc/RL4BEM_vertical_v2.png" width="500">
</div>

---

## Table of Contents
1. [1. ⚙️ Installation](#installation)
2. [2. Project Stucture](#project-strucure)
3. [3. Reults](#results)

---

## 1. ⚙️ Installation

### 1.1 Setup EnergyPlus
Download a version of [EnergyPlus](https://energyplus.net/downloads) compatible with your device.

**NOTE**: The environment has been developed and tested on Ubuntu 22.04 LTS. We therefore recommend downloading [EnergyPlus 25.2.0](https://github.com/NatLabRockies/EnergyPlus/releases/tag/v25.2.0).

### 1.2 Setup the environment
We recommend using a [Miniconda](https://www.anaconda.com/docs/getting-started/miniconda/install/overview) virtual environment.
1. Create and activate a miniconda environment:
    ```bash
    conda create -n rl4bem-env python==3.10 -y
    conda activate rl4bem-env
    ```
3. Setup `RL4BEM`:
    ```bash
    cd RL4BEM/
    pip install -e .
    ```

## 2. Project Structure
```bash
RL4BEM/
├── config/
│   └── envs/                   # JSON configuration files of RL4BEM
├── data/
│   ├── buildings/              # IDF descriptions of the Living Lab
│   ├── weather/                # EnergyPlus-compatible weather data (EPW)
│   └── pricing/                # CSV files of electricity purchase pricing
├── examples/    
│   ├── models/                 # Pre-trained RL models on proposed case studies
│   ├── random_agent.py/        # Script for RL4BEM inspection        
│   ├── search.py/              # Script for HyperParameter Optimization of RL methods
│   ├── search_rbc.py/          # Script for HyperParameter Optimization of RBC controller
│   ├── train.py/               # Training (using StableBaselines 3 RL library)
│   └── eval.py/                # Evaluation (using StableBaselines 3 RL library)
├── rl4bem/                     # Main environment package             
│   ├── base.py                 # Base classes definition
│   ├── envs/
│   │   └── livinglab_env.py    # Core Gymnasium environment loop
│   ├── devices/                # Object-oriented physical assets
│   │   ├── common.py           # Abstract interfaces for custom devices implementations
│   │   ├── hvac.py             # HVAC systems implementation
│   │   ├── battery.py          # Energy Storage System implementations
│   │   └── support.py          # Implementation of support items to devices 
│   ├── task/                   # Object-oriented task variable definition
│   │   ├── common.py           # Abstract interfaces for custom variables implementations           
│   │   ├── thermostat.py       # Indoor temperature setpoint simulation
│   │   ├── occupancy.py        # Building occupancy simulation
│   │   └── pricing.py          # Electricity purchase pricing simulation
│   └── utils/
│       ├── ep_runner.py        # CSV parsing
│       ├── preprocessing.py    # Preprocessing functions for data normalzation
│       ├── functions.py        # Utils functions (KPIs calculations, rendering, etc.)
│       ├── wrappers.py         # Wrappers for Observation/Action space normalization
│       └── rewards.py          # Modular reward calculation
```

## 3. Results
`/examples` containes example scripts illustrative of the training process of RL/RBC agents from Hyper Parameter Optimization until Evaluation. We already provide Reinforcement Learning agents pre-trained on the proposed case study in the `/examples/models` directory.

### 3.1 Training
To train a Reinforcement Learning within the proposed framework using our example scripts:
```bash
cd ./examples
python train.py --env_cfgs="<path_to_json_configuration>" --algo="<SB3_algorithm>" --seed=<n_seed> --n_train_episodes=<n_train> --n_evaluations=<n_eval>

# EXAMPLE: PPO for cooling task using the full system for 1000 episodes and 10 evaluations
python train.py --env_cfgs="../config/envs/livinglab_rome_full_system_cooling.json" --algo="PPO" --seed=1 --n_train_episodes=1000 --n_evaluations=10
```

### 3.2 Evaluation
To evaluate a Reinforcement Learning agents trained with `/examples/train.py` run:
```bash
cd ./examples
python eval.py --model_path="<path_to_the_model>" --env_cfgs="<path_to_json_configuration>" --algo="PPO" --seed=1 --render_dir="<path_to_render_directory>" --render_step_freq=<rendering_frequency>

# EXAMPLE: PPO for cooling task using the full system (no `render_dir` renders directly into the path to the model)
python eval.py --model_path="./models/PPO_livinglab_rome_full_system_cooling/seed1/PPO_seed1.zip" \
                --env_cfgs="../config/envs/livinglab_rome_full_system_cooling.json" --algo="PPO" --seed=1 --render_step_freq=24
```