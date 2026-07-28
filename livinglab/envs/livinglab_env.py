import os
import gymnasium as gym
from gymnasium import spaces
import numpy as np
from typing import Any, Optional, Mapping

from livinglab.utils.ep_runner import EnergyPlusRunner


class LivingLabEnv(gym.Env):
    """
    Official environment of **Benchmarking Reinforcement Learning for Multi-source HVAC Control and Building Energy Management**.

    Parameters
    ----------
    :param ep_path: EnergyPlus installation path.
    :type ep_path: str
    :param building_idf: Path to the IDF file of the building to simulate.
    :type building_idf: str
    :param weather_epw: Path to the EPW weather data file.
    :type weather_epw: str
    :param out_dir: Directory to store output EnergyPlus simulation results.
    :type out_dir: str

    NOTE
    ----------
    [1]
    """
    def __init__(self, ep_path: str, building_idf: str, weather_epw: str, out_dir: str='./ep_outputs'):
        super().__init__()

        # TODO: HVAC, battery and setpoint
        self.runner: EnergyPlusRunner = None
        self._runner_kwargs = {
            'ep_path': ep_path,
            'building_idf': building_idf,
            'weather_epw': weather_epw,
            'out_dir': out_dir,
        }

        # Continuous Action Space: [-1.0, 1.0] -> HVAC control signal
        self.action_space = spaces.Box(
            low=-1.0, high=1.0, shape=(1,), dtype=np.float32
        )

        # Observation Space: [T_in, RH_in, T_out, RH_out]
        self.observation_space = spaces.Box(
            low=np.array([1.0, 1.0, 1.0, -20.0, 0.0, -40.0, 0.0], dtype=np.float32),
            high=np.array([24.0, 31.0, 12.0, 60.0, 100.0, 60.0, 100.0], dtype=np.float32),
            dtype=np.float32,
        )

    @property
    def runner(self) -> Optional[EnergyPlusRunner]:
        """EnergyPlus backgound thread object."""
        return getattr(self, '_runner', None)

    @property
    def terminated(self) -> bool:
        """LivingLabEnv termination signal. True when EnergyPlus successfully terminated its simulation."""
        return self.runner is not None and self.runner.simulation_ended

    @property
    def truncated(self) -> bool:
        """LivingLabEnv truncation signal (always `False`)."""
        return False

    @runner.setter
    def runner(self, obj: EnergyPlusRunner):
        self._runner = obj

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        if self.runner is not None:
            self.runner.stop()

        self.runner = EnergyPlusRunner(**self._runner_kwargs)
        self.runner.start()
        print("[LivingLabEnv.reset()] Singaled EnergyPlusRunner to start background thread.")

        # Get initial state from EnergyPlus queue
        raw_obs = self.runner.obs_queue.get()
        if raw_obs is None:
            raise RuntimeError("EnergyPlus failed to start or initialize properly.")

        obs = self._dict_to_obs(raw_obs)
        info = {"raw_obs": raw_obs}

        return obs, info

    def step(self, action: np.ndarray):
        action = np.clip(action, self.action_space.low, self.action_space.high)
        # TODO: convert action to thermal demand
        thermal_demand = 2000.0

        for _ in range(self.runner.timesteps_per_hour):
            # Send sensible heating/cooling commands to EnergyPlus
            self.runner.action_queue.put(thermal_demand)
            # Retrieve new state from EnergyPlus
            raw_obs = self.runner.obs_queue.get()

        if self.terminated:
            obs = np.zeros(self.observation_space.shape, dtype=np.float32)
            reward = 0.0
            info = {}
        else:
            obs = self._dict_to_obs(raw_obs)
            
            # Simple Comfort Penalty Reward (Distance from target temperature)
            temp_diff = abs(raw_obs['indoor_dry_bulb_temperature'] - 21.0)
            reward = -float(temp_diff)
            info = {"raw_obs": raw_obs, "thermal_demand": thermal_demand}

        return obs, reward, self.terminated, self.truncated, info

    def close(self):
        if self.runner is not None:
            self.runner.stop()

    def _dict_to_obs(self, raw_obs: dict) -> np.ndarray:
        return np.array(
            [
                raw_obs['hour'], raw_obs['day'], raw_obs['month'],
                raw_obs['indoor_dry_bulb_temperature'], raw_obs['indoor_relative_humidity'], 
                raw_obs['outdoor_dry_bulb_temperature'], raw_obs['outdoor_relative_humidity']
            ],
            dtype=np.float32,
        )