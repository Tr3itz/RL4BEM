# RL4BEM
Official repository of "RL4BEM: a Reinforcement Learning Framework for Building Energy Management".

<div align="center">
    <img src="misc/RL4BEM_vertical_v2.png" width="500">
</div>

---

## Table of Contents
[1 📋 Introduction](#1--introduction)

[2 💿 Installation](#2--installation)

[3 🚀 Quick Start](#3--quick-start)

[4 📊 Reults](#4--results)

---

## 1 📋 Introduction
RL4BEM is a modular _Reinforcement Learning_ (*RL*) environment for _Building Eenergy Management_ (**BEM**). The focus of this framework is to measure the impact of equipment-level automatic control in the context of intelligent buildings.

RL4BEM follows the modern [Farama Gymnasium API](https://gymnasium.farama.org/), making it plug-n-play with popular RL libraries (e.g., [Stable-Baselines3](https://stable-baselines3.readthedocs.io/en/master/)).

### 1.1 ✨ Key Features
RL4BEM is inspired from other popular platforms in the field of BEM, such as [CityLearn](https://github.com/citylearn-project/CityLearn) and [Sinergym](https://github.com/ugr-sail/sinergym).

Our frameworks pairs the **flexibility** of defining custom HVAC and support systems to control in Python with **phisycally grounded** thermal dynamics simulations thanks to [EnergyPlus](https://energyplus.net/).

### 1.2 📂 Project Structure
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
│       └── reward.py           # Modular reward calculation
```

## 2 💿 Installation

### 2.1 Setup EnergyPlus
Download a version of [EnergyPlus](https://energyplus.net/downloads) compatible with your device.

**NOTE**: The environment has been developed and tested on Ubuntu 22.04 LTS. We therefore recommend downloading [EnergyPlus 25.2.0](https://github.com/NatLabRockies/EnergyPlus/releases/tag/v25.2.0).

### 2.2 Setup the environment
We recommend using a [Miniconda](https://www.anaconda.com/docs/getting-started/miniconda/install/overview) virtual environment.
1. Create and activate a miniconda environment:
    ```bash
    conda create -n rl4bem-env python==3.10 -y
    conda activate rl4bem-env
    ```
2. Setup `RL4BEM`:
    ```bash
    cd RL4BEM/
    pip install -e .
    ```

## 3 🚀 Quick Start
<div align="center">
    <img src="misc/LivingLab_model_bg.png" width="300">
</div>

We already provide a default configuration of RL4BEM based on the Living Lab case study: a residential building equipped with **Multi-Source Heat Pump** and a **Thermal Battery** for space cooling. All the devices are implemented in Python and you can their reference implementations at [rl4b3m/devices](rl4bem/devices).

```python
import gymnasium as gym
import rl4bem # Registers the environment with default configurations

# 1. Initialize the environment
env = gym.make("LivingLabEnv-v0")

# 2. Reset to start the episode
obs, info = env.reset()

done = False
while not done:
    # Sample a random action
    action = env.action_space.sample()
    
    # Step the environment
    obs, reward, terminated, truncated, info = env.step(action)
    
    done = terminated or truncated

env.close()
```

### 3.1 🏗️ Customizing the Environment
In [config/envs](config/envs) we provide several configurations of the Living Lab we have used to evaluate RL4BEM. You can use them direclty or keep them as a template to define custom JSON configuration files for your custom system. Once you defined your file, you can override the default environment settings:

```python
import rl4bem
import gymnasium as gym
from rl4bem.envs.livinglab_env import LivingLabEnv

# 1. Your JSON config file
path = "<path_to_your_JSON_configs>"

# 2a. You can use `gym_make()`
kwargs = LivingLabEnv.from_json(config=path, init=False)
env = gym.make(
    "LivingLabEnv-v0", 
    kawrgs=kwargs
)

# 2b. Or you can retrieve an environment instance
env = LivingLabEnv.from_json(config=path, init=True)
```

## 4 📊 Results
`/examples` containes example scripts illustrative of the training process of RL/RBC agents from Hyper Parameter Optimization until Evaluation. We already provide Reinforcement Learning agents pre-trained on the proposed case study in the `/examples/models` directory.

### 4.1 Training
To train a Reinforcement Learning within the proposed framework using our example scripts:
```bash
cd ./examples
python train.py --env_cfgs="<path_to_json_configuration>" --algo="<SB3_algorithm>" --seed=<n_seed> --n_train_episodes=<n_train> --n_evaluations=<n_eval>

# EXAMPLE: PPO for cooling task using the full system for 1000 episodes and 10 evaluations
python train.py --env_cfgs="../config/envs/livinglab_rome_full_system_cooling.json" --algo="PPO" --seed=1 --n_train_episodes=1000 --n_evaluations=10
```

### 4.2 Evaluation
To evaluate a Reinforcement Learning agents trained with `/examples/train.py` run:
```bash
cd ./examples
python eval.py --model_path="<path_to_the_model>" --env_cfgs="<path_to_json_configuration>" --algo="PPO" --seed=1 --render_dir="<path_to_render_directory>" --render_step_freq=<rendering_frequency>

# EXAMPLE: PPO for cooling task using the full system (no `render_dir` renders directly into the path to the model)
python eval.py --model_path="./models/PPO_livinglab_rome_full_system_cooling/seed1/PPO_seed1.zip" \
                --env_cfgs="../config/envs/livinglab_rome_full_system_cooling.json" --algo="PPO" --seed=1 --render_step_freq=24
```