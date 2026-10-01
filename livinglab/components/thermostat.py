import numpy as np
from typing import Any, Optional, Union, List, Mapping

from livinglab.base import Environment


class SimpleThermostat(Environment):
    """
    Simple thermostat class, representing a static user-defined daily indoor dry-bulb temperature setpoint.

    Parameters
    ----------
    :param schedule_metadata: User-defined static daily setpoint.
    :type schedule_metadata: List[Mapping[str, Any]]
    :param comfort_band: Maximum accepted setpoint comfort difference (+/-) [°C] (default is 2.0).
    :type comfort_band: Optional[float]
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
            "setpoint": <setpoint>
        },
        ...
    ]
    ```
    """
    def __init__(self, schedule_metadata: List[Mapping[str, Any]], comfort_band: Optional[float]=None, **kwargs: Mapping[str, Any]):
        super().__init__(**kwargs)

        # Schedule and comfort band
        self.schedule_metadata = schedule_metadata
        self.schedule = self._build_habit(key='setpoint')
        self.comfort_band = comfort_band

    @property
    def indoor_dry_bulb_temperature_setpoint(self) -> float:
        """User-defined temperature setpoint at the current `self.episode_time_step`."""
        return self._schedule[self.episode_time_step]

    @property
    def schedule_metadata(self) -> List[Mapping[str, Any]]:
        """User-defined schedule."""
        return self._schedule_metadata

    @property
    def schedule(self) -> np.ndarray:
        """User-defined temperature setpoint for each timestep."""
        return self._schedule

    @property
    def comfort_band(self) -> float:
        """Maximum accepted setpoint comfort difference (+/-) [°C]."""
        return self._comfort_band

    @schedule_metadata.setter
    def schedule_metadata(self, metadata: List[Mapping[str, Any]]):
        # Sanity check
        prev = 0
        for i, e in enumerate(metadata):
            start = e['start']
            end = e['end']
            assert 0 < start < 25, f"Invalid starting hour for element at position {i}: {e}. Must be in [1,24]."
            assert 0 < end < 25, f"Invalid starting hour for element at position {i}: {e}. Must be in [1,24]."
            assert start > prev, f"Overlapping schedule elements at positions {i} and {i-1}:\n > schedule[{i}]={e}\n > schedule[{i-1}]={metadata[i-1]}."
            prev = end

        self._schedule_metadata = metadata

    @schedule.setter
    def schedule(self, array: Union[List[float], np.ndarray]):
        assert len(array) == self.episode_length, f"Invalid schedule length {len(array)}. Must be equal to the episode length (found {self.episode_length})."
        self._schedule = np.asarray(array, dtype=np.float32) 

    @comfort_band.setter
    def comfort_band(self, band: Optional[float]):
        assert band is None or band >= 0.0, f"Invalid value for the comfort band {band}. Must be >= 0.0."
        self._comfort_band = band if band is not None else 2.0

    def get_metadata(self) -> Mapping[str, Any]:
        return {
            'schedule': self._schedule_metadata,
            'comfort_band': self._comfort_band,
        }

    def _build_habit(self, key: str) -> np.ndarray:
        daily_habit = np.zeros(24, dtype=np.float32)

        for e in self._schedule_metadata:
            start = e['start']
            end = e['end']
            value = e[key]

            # Fill daily schedule
            daily_habit[start-1:end] = value

        # Repeat each value per controls within an hour
        daily_habit = np.repeat(daily_habit, repeats=self.controls_per_hour)

        # Repeat the daily schedules
        repeats = self.episode_length // (24*self.controls_per_hour)
        return np.concatenate([daily_habit]*repeats, dtype=np.float32)


class ThermostatAndOccupancy(SimpleThermostat):
    """
    Extension of `SimpleThermostat` class, representing a static user-defined daily indoor dry-bulb temperature setpoint
    together with the building's occoupancy habit.

    Parameters
    ----------
    :param schedule_metadata: Static daily setpoint and occupancy.
    :type schedule_metadata: List[Mapping[str, Any]]
    :param comfort_band: Maximum accepted setpoint comfort difference (+/-) [°C] (default is 2.0).
    :type comfort_band: Optional[float]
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
            "setpoint": <setpoint>,
            "occupant_count": <occupant_count>,
        },
        ...
    ]
    ```
    """
    def __init__(self, schedule_metadata: List[Mapping[str, Any]], comfort_band: Optional[float]=None, **kwargs: Mapping[str, Any]):
        super().__init__(
            schedule_metadata=schedule_metadata, 
            comfort_band=comfort_band, 
            **kwargs
        )

        self.occupancy = self._build_habit(key='occupant_count')

    @property
    def occupant_count(self) -> float:
        """Number of occupants at the current `self.episode_timestep`."""
        return self._occupancy[self.episode_time_step]

    @property
    def occupancy(self) -> np.ndarray:
        """Number of occupants for each timestep."""
        return self._occupancy

    @occupancy.setter
    def occupancy(self, array: Union[List[float], np.ndarray]):
        assert len(array) == self.episode_length, f"Invalid occupancy length {len(array)}. Must be equal to the episode length (found {self.episode_length})."
        self._occupancy = np.asarray(array, dtype=np.float32)