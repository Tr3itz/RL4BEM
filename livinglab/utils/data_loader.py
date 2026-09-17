import numpy as np
import pandas as pd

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
        # Simulation window
        self.rp_start = rp_start
        self.rp_end = rp_end

        # Gaussian noise std
        self.noise_std = noise_std

        # Process simulation DataFrame
        sim_df = pd.read_csv(path, sep=',')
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
        super().__init__(
            path=path, 
            rp_start=rp_start, 
            rp_end=rp_end, 
            noise_std=noise_std
        )

    def _load(self, df: pd.DataFrame):
        # Filter data within the run period
        sim_data = df[
            (self.rp_start['year'] <= df['year'] <= self.rp_end['year']) &
            (self.rp_start['month'] <= df['month'] <= self.rp_end['month']) &
            (self.rp_start['day'] <= df['day'] <= self.rp_end['day'])
        ]
        sim_data = df.to_dict('list')

        # Current electricity pricing
        self.electricity_pricing = np.array(sim_data['pun'], dtype=np.float32)