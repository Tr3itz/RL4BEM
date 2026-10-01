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


class NetElectricityConsumptionPenalty(RewardFunction):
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


class NetElectricityCostPenalty(RewardFunction):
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

        # Keep track of the previous price
        self.pricing_prev_t = 0.0

    def calculate(self, observations: Mapping[str, Union[int, float]]) -> float:

        # Data
        pricing_cur_t = observations['electricity_pricing']
        energy_from_battery = observations['energy_from_battery']

        # Calculation
        pricing_delta = pricing_cur_t - self.pricing_prev_t
        reward = pricing_delta * energy_from_battery

        self.pricing_prev_t =  pricing_cur_t

        return -reward


class MSHPSourcePenaltyFunction(RewardFunction):
    def __init__(self, env_metadata: Mapping[str, Any]=None):
            super().__init__(env_metadata=env_metadata)

    def calculate(self, observations: Mapping[str, Union[int, float]]) -> float:

        # Metadata
        heat_pump_metadata = self.env_metadata['heat_pump']
        hp_mode = heat_pump_metadata['mode']
        nominal_power = heat_pump_metadata['nominal_power']
        target_temp = heat_pump_metadata['target_temperature'][hp_mode]

        # Data
        active_source = observations['active_source']
        hp_consumption = observations['energy_from_heat_pump']
        outdoor_dry_bulb_temperature = observations['outdoor_dry_bulb_temperature']
        underground_temperature = observations['underground_temperature']

        # Calculation
        hp_power_ratio = hp_consumption / nominal_power
        hp_source_temp = outdoor_dry_bulb_temperature if active_source == 1 else underground_temperature
        target_temp_delta = (
            target_temp - hp_source_temp if hp_mode == 'heating' else
            hp_source_temp - target_temp
        )
        worst_temp_delta = max(
            target_temp - outdoor_dry_bulb_temperature if hp_mode == 'heating' else outdoor_dry_bulb_temperature - target_temp,
            target_temp - underground_temperature if hp_mode == 'heating' else underground_temperature - target_temp,
        )
        
        return (worst_temp_delta - target_temp_delta)*hp_power_ratio


class ThermalBatteryUsageFunction(RewardFunction):
    def __init__(self, env_metadata: Mapping[str, Any]=None):
        super().__init__(env_metadata=env_metadata)

    def calculate(self, observations: Mapping[str, Union[int, float]]) -> float:

        # Data
        thermal_demand = observations['thermal_demand']
        energy_from_battery = observations['energy_from_battery']
        battery_soc = observations['thermal_battery_soc']

        # Reward
        return -(1 + (thermal_demand - energy_from_battery)*battery_soc)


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


class OccupantAwareComfortRewardFunction(ComfortRewardFunction):
    """
    Thermal comfort reward function aware of building's occupancy.

    This reward funciton specializes `ComfortRewardFunction` by penalizing the usage of the heat pump and/or the battery 
    for space heating/cooling when the building is empty.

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
        super().__init__(env_metadata=env_metadata, lower_exponent=lower_exponent, higher_exponent=higher_exponent)

    def calculate(self, observations: Mapping[str, Union[int, float]]) -> float:
        # Retrieve required observations
        hp_mode = self.env_metadata['heat_pump']['mode']
        occupant_count = observations['occupant_count']
        indoor_dry_bulb_temperature = observations['indoor_dry_bulb_temperature']
        indoor_dry_bulb_temperature_set_point = observations['indoor_dry_bulb_temperature_setpoint']
        comfort_band = observations['comfort_band']
        thermal_demand = observations['thermal_demand']        

        # Compute temperature delta
        if hp_mode == 'cooling':
            temp_delta = indoor_dry_bulb_temperature - indoor_dry_bulb_temperature_set_point
        else:
            temp_delta = indoor_dry_bulb_temperature_set_point - indoor_dry_bulb_temperature
        
        # Compute reward
        if temp_delta > 0.0:
            reward = temp_delta**self._lower_exponent if temp_delta > comfort_band and occupant_count > 0.0 else temp_delta
        elif temp_delta < -comfort_band:
            reward = abs(temp_delta)**self._higher_exponent
        else:
            reward = 0.0 if occupant_count > 0.0 else thermal_demand

        return -reward


class ComposeRewardFunction(RewardFunction):
    def __init__(self, functions: List[Mapping[str, Any]], env_metadata: Mapping[str, Any], coefficients: Optional[List[float]]=None):
        super().__init__(env_metadata=env_metadata)
        
        # Instanitate reward functions
        self.functions = [self._load_reward_fn(reward_fn=f) for f in functions]
        self.coefficients = coefficients

    @property
    def coefficients(self) -> List[float]:
        return self._coefficients

    @coefficients.setter
    def coefficients(self, coefs: Optional[List[float]]):
        self._coefficients = [1.0 for _ in range(len(self.functions))] if coefs is None else coefs

    def calculate(self, observations: Mapping[str, Union[int, float]]) -> float:
        # Compute each reward 
        reward = np.array([f.calculate(observations) for f in self.functions], dtype=np.float32)
            
        # Scale rewards by coefficients and sum
        reward = reward*self.coefficients
        reward = reward.sum(dtype=np.float32).item()
    
        return reward

    def _load_reward_fn(self, reward_fn: Mapping[str, Any]):
        reward_cls = globals()[reward_fn['class']]
        reward_attrs = reward_fn.get('attributes', {})

        return reward_cls(**reward_attrs, env_metadata=self.env_metadata)