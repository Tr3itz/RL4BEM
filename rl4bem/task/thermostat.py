# Utils
import numpy as np
from abc import ABC, abstractmethod
from typing import Any, Optional, List, Mapping

# RL4BEM
from rl4bem.task.common import TaskVariable, Schedule


class Thermostat(TaskVariable, ABC):
    """
    Base thermostat class for user-defined indoor dry-bulb temperature setpoint and comfort band definition.
    """
    def __init__(self, **kwargs):
        super().__init__(**kwargs)

    @property
    @abstractmethod
    def indoor_dry_bulb_temperature_setpoint(self) -> float:
        """User-defined indoor temperature setpoint [°C]."""
        pass

    @property
    @abstractmethod
    def comfort_band(self) -> float:
        """Maximum accepted setpoint comfort difference (+/-) [°C]."""
        pass
    

class SimpleThermostat(Thermostat, Schedule):
    """
    Simple thermostat class, representing a static user-defined daily indoor dry-bulb temperature setpoint.

    Parameters
    ----------
    :param schedule_metadata: User-defined static daily setpoint.
    :type schedule_metadata: List[Mapping[str, Any]]
    :param comfort_band: Maximum accepted setpoint comfort difference (+/-) [°C] (default is 2.0).
    :type comfort_band: Optional[float]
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
            "setpoint": <setpoint>
        },
        ...
    ]
    ```
    """
    def __init__(self, schedule_metadata: List[Mapping[str, Any]], comfort_band: Optional[float]=None, **kwargs: Mapping[str, Any]):
        Thermostat.__init__(self, **kwargs)
        Schedule.__init__(self, schedule_metadata=schedule_metadata, schedule_length=self.episode_length)

        # Comfort band
        self.comfort_band = comfort_band

    def reset(self):
        super().reset()
        # Indoor temperature setpoint
        self.schedule = self._build_habit(key='setpoint', repeats=self.controls_per_hour)

    @property
    def indoor_dry_bulb_temperature_setpoint(self) -> float:
        return self._schedule[self.episode_time_step]

    @property
    def comfort_band(self) -> float:
        return self._comfort_band

    @property
    def variable(self) -> Mapping[str, np.ndarray]:
        return {
            'indoor_dry_bulb_temperature_setpoint': self.schedule,
            'comfort_band': np.array([self.comfort_band]*self.episode_length, dtype=np.float32)
        }

    @comfort_band.setter
    def comfort_band(self, band: Optional[float]):
        assert band is None or band >= 0.0, f"Invalid value for the comfort band {band}. Must be >= 0.0."
        self._comfort_band = band if band is not None else 2.0

    @TaskVariable.episode_length.setter
    def episode_length(self, val: int):
        TaskVariable.episode_length.fset(self, val)
        self.schedule_length = val

    def get_metadata(self) -> Mapping[str, Any]:
        return {
            **super().get_metadata(),
            'comfort_band': self._comfort_band
        }