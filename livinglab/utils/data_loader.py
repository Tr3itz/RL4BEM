# Data
import numpy as np
import pandas as pd

# Utils
from abc import ABC, abstractmethod
from typing import Any, Mapping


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
    :param freq: Number of values within an hour of simulation.
    :type freq: int
    :param noise_std: Gaussian noise standard deviation
    :type noise_std: float
    """

    def __init__(
            self, 
            path: str, 
            rp_start: Mapping[str, Any], 
            rp_end: Mapping[str, Any],
            freq: int=1,
            noise_std: float=0.0
        ):        
        # Simulation window
        self.rp_start = rp_start
        self.rp_end = rp_end

        # Frequency
        self.freq = freq

        # Gaussian noise std
        self.noise_std = noise_std

        # Process simulation DataFrame
        sim_df = self._load_dataframe(path=path)
        self._load(df=sim_df)

    @abstractmethod
    def _load(self, df: pd.DataFrame):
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
        df = pd.read_csv(path, sep=',')

        # Slice start
        slice_start = df[
            (df['year'] >= self.rp_start['year']) &
            (df['month'] >= self.rp_start['month']) &
            (df['day'] >= self.rp_start['day'])
        ]

        # Slice end
        slice_end = slice_start[
            (slice_start['year'] <= self.rp_end['year']) &
            (slice_start['month'] <= self.rp_end['month']) &
            (slice_start['day'] <= self.rp_end['day'])
        ]

        return slice_end
    

class Pricing(TimeSeriesData):
    """
    Electricity pricing simulation based on a given rate ($/kWh).
    
    Parameters
    ----------
    :param path: Path to time series DataFrame.
    :param rp_start: Run period start.
    :type rp_start: Mapping[str, int]
    :param rp_end: Run period end.
    :type rp_end: Mapping[str, int]
    :param freq: Number of values within an hour of simulation.
    :type freq: int
    :param noise_std: Gaussian noise standard deviation
    :type noise_std: float
    """

    def __init__(
            self, 
            path: str, 
            rp_start: Mapping[str, Any], 
            rp_end: Mapping[str, Any], 
            freq: int=1,
            noise_std: float=0.0
        ):
        super().__init__(
            path=path, 
            rp_start=rp_start, 
            rp_end=rp_end,
            freq=freq, 
            noise_std=noise_std
        )

    def _load(self, df: pd.DataFrame):
        sim_data = df.to_dict('list')

        # Current electricity pricing
        self.electricity_pricing = np.repeat(
            np.array(sim_data['electricity_pricing'], dtype=np.float32), 
            repeats=self.freq
        )