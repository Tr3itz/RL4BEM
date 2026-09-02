# Living Lab Benchmark
Official repository of "Benchmarking Reinforcement Learning for Multi-source HVAC Control and Building Energy Management".

<div align="center">
    <img src="misc/LivingLabBenchmark-structure_v1-5.png" width="1000">
</div>

## 1 ⚙️ Installation

### 1.1 Setup EnergyPlus
Download a version of [EnergyPlus](https://energyplus.net/downloads) compatible with your device.

**NOTE**: The environment has been developed and tested on Ubuntu 22.04 LTS. We therefore recommend downloading [EnergyPlus 25.2.0](https://github.com/NatLabRockies/EnergyPlus/releases/tag/v25.2.0).

### 1.2 Setup the environment
We recommend using a [Miniconda](https://www.anaconda.com/docs/getting-started/miniconda/install/overview) virtual environment.

1. Clone the repository: 
    ```bash
    git clone https://github.com/Tr3itz/LivingLabBenchmark.git
    ```
2. Create and activate a miniconda environment:
    ```bash
    conda create -n livinglab python==3.10 -y
    conda activate livinglab
    ```
3. Setup `LivingLab`:
    ```bash
    cd LivingLabBenchmark/
    pip install -e .
    ```