import numpy as np
from abc import ABC, abstractmethod
from typing import Any, Optional, Mapping


class Environment(ABC):
    """
    Environment element base class.

    Parameters
    ----------
    :param seed: Environment seed for reproducibility.
    :type seed: Optional[int]
    :param episode_length: Time steps duration of a simulation episode.
    :type episode_length: Optional[int]
    :param controls_per_hour: Number of control actions to perform in one hour of simulation (default 1).
    :type controls_per_hour: int
    """
    def __init__(self, seed: Optional[int]=None, episode_length: Optional[int]=None, controls_per_hour: int=1):
        # Environment seed for reproducibility
        self.seed = seed

        # Episodic info
        self.episode_length = episode_length
        self.controls_per_hour = controls_per_hour
        self._episode_counter = -1

    @property
    def seed(self) -> int:
        """Experiment seed for reproducibility."""
        return self._seed
    
    @property
    def episode_length(self):
        """Time steps duration of a simulation episode."""
        return self._episode_length
    
    @property
    def episode_time_step(self):
        """Current simulation episode time step."""
        time_step = self._episode_time_step if self._episode_time_step < self._episode_length else self. _episode_time_step-1
        return time_step

    @property
    def controls_per_hour(self) -> int:
        """Number of control actions to perform in one hour of simulation."""
        return self._controls_per_hour

    @property
    def wh_conversion_ratio(self) -> float:
        """Convertion ratio to go from W to Wh."""
        return 1 / self.controls_per_hour
    
    @seed.setter
    def seed(self, seed: int):
        self._seed = np.random.randint(low=0, high=1_000_000) if seed is None else seed

    @episode_length.setter
    def episode_length(self, val: Optional[int]):
        self._episode_length = val

    @episode_time_step.setter
    def episode_time_step(self, t: int):
        assert 0 <= t <= self._episode_length, f"Episode running time step exceeding episode length (timestep={t} >= length={self._episode_length})."
        self._episode_time_step = t

    @controls_per_hour.setter
    def controls_per_hour(self, n: int):
        assert n > 0, f"Invalid number of control actions per hour {n}. Must be > 0."
        self._controls_per_hour = n

    def step(self):
        """Advance environment to the next time step."""
        self.episode_time_step += 1

    def reset(self):
        """Reset the environment to its initial state."""
        self.episode_time_step = 0
        self._episode_counter += 1


class Device(Environment):
    """
    Device base class.

    Parameters
    ----------
    :param efficiency: Technical efficiency.
    :type efficiency: float
    :param **kwargs: Keyword arguments to initialize `Environment`.
    :type **kwargs: Mapping[str, Any]
    """
    def __init__(self, efficiency: float, **kwargs: Mapping[str, Any]):
        super().__init__(**kwargs)
        self.efficiency = efficiency

    @property
    def efficiency(self) -> float:
        """Device's technical efficiency."""
        return self._efficiency
    
    @efficiency.setter
    def efficiency(self, new_eff: float):
        assert new_eff is None or new_eff >= 0, f'Invalid efficiency {new_eff}. Must be >= 0.'
        self._efficiency = new_eff

    def get_metadata(self) -> Mapping[str, Any]:
        return {
            'efficiency': self.efficiency
        }