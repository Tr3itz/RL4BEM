# Utils
import numpy as np
from abc import ABC, abstractmethod
from typing import Any, List, Mapping

# RL4BEM imports
from rl4bem.task.common import TaskVariable, Schedule


class Occupancy(TaskVariable, ABC):
    """
    Base occupancy class.
    """
    def __init__(self, **kwargs):
        super().__init__(**kwargs)

    @property
    @abstractmethod
    def occupant_count(self) -> float:
        """Number of occupants."""
        pass


class SimpleOccupancy(Occupancy, Schedule):
    """
    Simple occupancy class representing daily building's occupacy habits.

    Parameters
    ----------
    :param schedule_metadata: Static daily occupancy.
    :type schedule_metadata: List[Mapping[str, Any]]
    :param kwargs: Keyword arguments for `rl4bem.base.Environment` initialization.
    :type kwargs: Mapping[str, Any]

    NOTE
    ----------
    The schema of `schedule` is:
    ```
    [
        {
            "start": <start_hour>,
            "end": <end_hour>,
            "occupant_count": <occupant_count>
        },
        ...
    ]
    ```
    """
    def __init__(self, schedule_metadata: List[Mapping[str, Any]], **kwargs: Mapping[str, Any]):
        Occupancy.__init__(self, **kwargs)
        Schedule.__init__(self, schedule_metadata=schedule_metadata, schedule_length=self.episode_length)

    def reset(self):
        super().reset()
        # Occupancy
        self.schedule = self._build_habit(key='occupant_count', repeats=self.controls_per_hour)

    @property
    def occupant_count(self) -> float:
        """Occupant count at the current `self.epiosode_timestep`."""
        return self._schedule[self.episode_time_step]

    @property
    def variable(self) -> np.ndarray:
        return self.schedule

    @TaskVariable.episode_length.setter
    def episode_length(self, val: int):
        TaskVariable.episode_length.fset(self, val)
        self.schedule_length = val