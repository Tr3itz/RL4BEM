# Data
import numpy as np
import pandas as pd

# Utils
import os
from abc import ABC, abstractmethod
from typing import Any, Optional, Union, Mapping, List, Mapping, Dict

# RL4BEM imports
from rl4bem.base import Environment


class TaskVariable(Environment, ABC):
    """
    Base task variable class.

    Parameters
    ----------
    :params kwargs: Keyword arguments for `rl4bem.base.Environment` initialization.
    :type kwargs: Mapping[str, Any]
    """
    def __init__(self, **kwargs: Mapping[str, Any]):
        super().__init__(**kwargs)

    @property
    @abstractmethod
    def variable(self) -> Union[np.ndarray, Mapping[str, np.ndarray]]:
        """Task variable history."""
        pass


class Schedule(ABC):
    """
    Base schedule class representing repetitive daily signals.

    Parameters
    ----------
    :param schedule_metadata: Static daily shedule of the signal.
    :type schedule_metadata: List[Mapping[str, Any]]

    NOTE
    ----------
    The schema of `schedule` is:
    ```
    [
        {
            "start": <start_hour>,
            "end": <end_hour>,
            "key": <value>
        },
        ...
    ]
    ```
    """
    def __init__(self, schedule_metadata: List[Mapping[str, Any]], schedule_length: Optional[int]=None):
        super().__init__()

        # Schedule metadata
        self.schedule_metadata = schedule_metadata
        self.schedule_length = schedule_length

    @property
    def schedule_metadata(self) -> List[Mapping[str, Any]]:
        """Task schedule metadata."""
        return self._schedule_metadata

    @property
    def schedule_length(self) -> List[Mapping[str, Any]]:
        """Total timesteps duration ot the schedule."""
        return self._schedule_length
    
    @property
    def schedule(self) -> np.ndarray:
        """Task hourly schedule."""
        return self._schedule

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

    @schedule_length.setter
    def schedule_length(self, length: Optional[int]):
        assert length is None or (length > 0 and length % 24 == 0), f"Invalid schedule length {length}. Must be > 0 and a multiple of 24."
        self._schedule_length = length

    @schedule.setter
    def schedule(self, array: Union[List[float], np.ndarray]):
        assert len(array) == self._schedule_length, f"Invalid schedule length {len(array)}. Must be equal to the episode length (found {self._schedule_length})."
        self._schedule = np.asarray(array, dtype=np.float32)

    def daily_schedule(self, key: str) -> np.ndarray:
        """
        Return `self.schedule_metadata` in `np.ndarray` format.

        Parameters
        ----------
        :param key: Key of the variable values to extract from the metadata.
        :type key: str

        Returns
        ----------
        :return: `self.schedule_metadata` in `np.ndarray` format.
        :rtype: np.ndarray
        """
        daily_habit = np.zeros(24, dtype=np.float32)
        
        for e in self._schedule_metadata:
            start = e['start']
            end = e['end']
            value = e[key]
        
            # Fill daily schedule
            daily_habit[start-1:end] = value

        return daily_habit


    def get_metadata(self) -> Dict[str, Any]:
        """
        Return structured information about the schedule.

        Returns
        ----------
        :return: a dictionary with structured infromation about the schedule.
        :rtype: Dict[str, Any]
        """
        return {
            'schedule': self._schedule_metadata
        }

    def _build_habit(self, key: str, repeats: int) -> np.ndarray:
        assert repeats >= 1, f"Invalid number of daily shcedule repetitions {repeats}. Must be >= 1."

        # Repeat each value of the daily habit per controls within an hour
        daily_habit = self.daily_schedule(key=key)
        daily_habit = np.repeat(daily_habit, repeats=repeats)

        # Repeat the daily schedules
        repeats = self._schedule_length // (24*repeats)
        return np.concatenate([daily_habit]*repeats, dtype=np.float32)


class TimeSeriesData(ABC):
    """
    Generic time series data class.    
    
    Parameters
    ----------
    :param path: Path to time series DataFrame.
    :param rp_start: Run period start.
    :type rp_start: Mapping[str, int]
    :param rp_end: Run period end.
    :type rp_end: Mapping[str, int]
    :param noise_std: Gaussian noise standard deviation
    :type noise_std: float
    """

    def __init__(
            self, 
            path: str, 
            rp_start: Mapping[str, Any], 
            rp_end: Mapping[str, Any],
            noise_std: float=0.0
        ):
        super().__init__()

        # Simulation window
        self.rp_start = rp_start
        self.rp_end = rp_end

        # Gaussian noise std
        self.noise_std = noise_std

        # Process simulation DataFrame
        self._df = self._load_dataframe(path=path)
        self._load(df=self._df)

    @property
    def df(self) -> pd.DataFrame:
        """Simulation DataFrame."""
        return self._df

    @abstractmethod
    def _load(self, df: pd.DataFrame, **kwargs):
        """
        Load data from the simulation DataFrame.

        Parameters
        ----------
        :param df: Simulation DataFrame.
        :type df: pd.DataFrame
        """
        pass

    def _load_dataframe(self, path: str) -> pd.DataFrame:
        """
        Load the Pandas DataFrame from the .csv within [`self.rp_start`, `rp_end`].

        Parameters
        ----------
        :param path: Path to the .csv file to load.
        :type str:

        Returns
        ----------
        :return: the DataFrame.
        :rtype: pd.DataFrame
        """
        assert os.path.exists(path), f"No DataFrame found @ {path}."
        df = pd.read_csv(path, sep=',')

        # Slice start
        slice_start = df[
            (df['year'] >= self.rp_start['year']) &
            (df['month'] >= self.rp_start['month']) &
            (
                (df['month'] > self.rp_start['month']) |
                (df['day'] >= self.rp_start['day'])
            )
        ]

        # Slice end
        slice_end = slice_start[
            (slice_start['year'] <= self.rp_end['year']) &
            (slice_start['month'] <= self.rp_end['month']) &
            (
                (slice_start['month'] < self.rp_end['month']) |
                (slice_start['day'] <= self.rp_end['day'])
            )
        ]

        return slice_end