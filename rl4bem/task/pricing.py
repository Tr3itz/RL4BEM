# Utils
import numpy as np
import pandas as pd
from abc import ABC, abstractmethod
from typing import Any, Mapping

# RL4BEM imports
from rl4bem.task.common import TimeSeriesData


class Pricing(ABC):
    """
    Base pricing class.
    """

    @property
    @abstractmethod
    def electricity_pricing(self) -> np.ndarray:
        """Price for purchasing unit of electricity [€/kWh]."""
        pass


class TimeSeriesPricing(TimeSeriesData, Pricing):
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
            noise_std: float=0.0,
            **kwargs
        ):
        TimeSeriesData.__init__(
            self,
            path=path, 
            rp_start=rp_start, 
            rp_end=rp_end, 
            noise_std=noise_std,
            **kwargs
        )

    @property
    def electricity_pricing(self) -> np.ndarray:
        return self._electricity_pricing

    @property
    def value(self) -> float:
        return self.electricity_pricing[self.episode_time_step]

    @property
    def variable(self) -> np.ndarray:
        return self.electricity_pricing

    def _load(self, df: pd.DataFrame):
        sim_data = df.to_dict('list')

        # Current electricity pricing
        self._electricity_pricing = np.repeat(
            np.array(sim_data['electricity_pricing'], dtype=np.float32), 
            repeats=self.controls_per_hour
        )