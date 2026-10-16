# Utils
import numpy as np
import pandas as pd
from typing import Any, Mapping

# RL4BEM imports
from livinglab.task.common import TimeSeriesData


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