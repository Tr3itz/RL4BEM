import numpy as np

from abc import ABC, abstractmethod
from typing import Any, Optional, Union, Tuple, List, Mapping


class RewardFunction(ABC):
    """
    Base reward function class.

    Parameters
    ----------
    :param env_metadata: Static information about the environment.
    :type env_metadata: Mapping[str, Any] 
    """
    def __init__(self, env_metadata: Optional[Mapping[str, Any]]=None):
        self.env_metadata = env_metadata

    @property
    def env_metadata(self) -> Mapping[str, Any]:
        """Environment static information."""
        return self._env_metadata
    
    @env_metadata.setter
    def env_metadata(self, new_metadata: Mapping[str, Any]):
        self._env_metadata = new_metadata

    @abstractmethod
    def calculate(self, observations: Mapping[str, Union[int, float]]) -> float:
        """
        Compute the reward given the current `time_step` observations after applying actions to the environment.

        Parameters
        ----------
        :param observations: Current named observations.
        :type observations: Mapping[str, Union[int, float]]
        """
        pass


class NetElectricityConsumptionFunction(RewardFunction):
    """
    Net electricity consumption reward.

    This reward is designed to penalize large values of electricity imported from the grid.
        
    Parameters
    ----------
    :param env_metadata: Static information about the environment.
    :type env_metadata: Mapping[str, Any]
    """
    def __init__(self, env_metadata: Mapping[str, Any]):
        super().__init__(env_metadata)

    def calculate(self, observations: Mapping[str, Union[int, float]]) -> float:

        # Electricity consumption
        e = observations['net_electricity_consumption']
            
        reward = -max(0.0, e)
        return reward


class ComfortRewardFunction(RewardFunction):
    """
    Thermal comfort reward function.

    The reward is defined as the absoulte difference between the measured indoor dry-bulb temperature and the setpoint.

    This difference is raised to some `exponent` if exceeding a given `comfort_band`.

    Parameters
    ----------
    :param env_metadata: Static information about the environment.
    :type env_metadata: Mapping[str, Any]
    :param lower_exponent: Exponent to raise the temperature difference to if exceeding `comfort_band`, thus under-achieving the comfort task.
    :type lower_exponent: Optional[float]
    :param higher_exponent: Exponent to raise the temperature difference to if exceeding `-comfort_band`, thus over-achieving the comfort task.
    :type higher_exponent: Optional[float]
    """
    def __init__(
            self, 
            env_metadata: Optional[Mapping[str, Any]]=None, 
            lower_exponent: Optional[float]=None,
            higher_exponent: Optional[float]=None
        ):
        super().__init__(env_metadata)

        self.lower_exponent = lower_exponent
        self.higher_exponent = higher_exponent

    @property
    def lower_exponent(self) -> float:
        """Exponent to raise the temperature difference to if exceeding `self.comfort_band` (under-achieving the comfort task)."""
        return self._lower_exponent

    @property
    def higher_exponent(self) -> float:
        """Exponent to raise the temperature difference to if exceeding `-self.comfort_band` (over-achieving the comfort task)."""
        return self._higher_exponent
    
    @property
    def comfort_band(self) -> float:
        """Setpoint comfort difference (+/-)."""
        return self._comfort_band

    @lower_exponent.setter
    def lower_exponent(self, exp: Optional[float]):
        self._lower_exponent = 2.0 if exp is None else exp

    @higher_exponent.setter
    def higher_exponent(self, exp: Optional[float]):
        self._higher_exponent = 3.0 if exp is None else exp

    @comfort_band.setter
    def comfort_band(self, band: Optional[float]):
        self._comfort_band = band

    def calculate(self, observations: Mapping[str, Union[int, float]]) -> float:
        # Retrieve required observations
        hp_mode = self.env_metadata['heat_pump']['mode']
        indoor_dry_bulb_temperature = observations['indoor_dry_bulb_temperature']
        indoor_dry_bulb_temperature_set_point = observations['indoor_dry_bulb_temperature_setpoint']
        comfort_band = observations['comfort_band']

        # Compute temperature delta
        if hp_mode == 'cooling':
            temp_delta = indoor_dry_bulb_temperature - indoor_dry_bulb_temperature_set_point
        else:
            temp_delta = indoor_dry_bulb_temperature_set_point - indoor_dry_bulb_temperature

        # Compute reward
        if temp_delta > 0.0:
            reward = temp_delta**self._lower_exponent if temp_delta > comfort_band else temp_delta
        elif temp_delta < -comfort_band:
            reward = abs(temp_delta)**self._higher_exponent
        else:
            reward = 0.0

        return -reward