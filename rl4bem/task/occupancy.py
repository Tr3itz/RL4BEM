# Utils
import numpy as np
from abc import ABC, abstractmethod
from typing import Any, List, Mapping

# RL4BEM imports
from rl4bem.task.common import Schedule


class Occupancy(ABC):
    """
    Base occupancy class.
    """

    @property
    @abstractmethod
    def occupant_count(self) -> float:
        """Number of occupants."""
        pass


class SimpleOccupancy(Schedule, Occupancy):
    """
    Simple occupancy class representing daily building's occupacy habits.

    Parameters
    ----------
    :param schedule_metadata: Static daily occupancy.
    :type schedule_metadata: List[Mapping[str, Any]]
    :param kwargs: Keyword arguments for `livinglab.base.Environment` initialization.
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
        Schedule.__init__(self, schedule_metadata=schedule_metadata, **kwargs)

    def reset(self):
        Schedule.reset(self)
        # Occupancy
        self.schedule = self._build_habit(key='occupant_count')

    @property
    def occupant_count(self) -> float:
        """Occupant count at the current `self.epiosode_timestep`."""
        return self._schedule[self.episode_time_step]

    @property
    def value(self) -> float:
        return self.occupant_count

    @property
    def variable(self) -> np.ndarray:
        return self.schedule