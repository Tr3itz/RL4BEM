from abc import ABC, abstractmethod
from typing import Any, List, Mapping


class BaseRBC(ABC):
    """
    Base Rule-Based Control class.

    Parameters
    ----------
    :param env_metadata: Static environment information
    :type env_metadata: Mapping[str, Any]
    """
    def __init__(self, env_metadata: Mapping[str, Any]):
        super().__init__()

        # Static environment information
        self.env_metadata = env_metadata

    @abstractmethod
    def predict(self, obs: Mapping[str, Any]) -> List[float]:
        pass


class ResponsiveRBC(BaseRBC):
    """
    Event-driven Rule-Based Controller class.

    Parameters
    ----------
    :param env_metadata: Static environment information
    :type env_metadata: Mapping[str, Any]

    NOTE
    ----------
    Control actions of this controller are triggered by events occurring in the environment.
    """

    # Set of rules
    DEFAULT_RULES = {
        'heating': {    
            'heat_pump_over_band': 0.67,
            'heat_pump_under_band': 0.75,
            'heat_pump_over_setpoint': 0.25,
            'heat_pump_under_setpoint': 0.86,
            'thermal_battery_charge_rate': 0.93,
            'thermal_battery_discharge_rate': 0.79
        },
        'cooling': {
            'heat_pump_over_band': 0.69,
            'heat_pump_under_band': 0.92,
            'heat_pump_over_setpoint': 0.35,
            'heat_pump_under_setpoint': 0.30,
            'thermal_battery_charge_rate': 0.67,
            'thermal_battery_discharge_rate': 0.48
        }
    }
    
    def __init__(self, env_metadata: Mapping[str, Any], action_map: Mapping[str, List[float]]={}):
        super().__init__(env_metadata=env_metadata)

        # Actions
        self.action_map = action_map

    @property
    def action_map(self) -> Mapping[str, float]:
        return self._action_map

    @action_map.setter
    def action_map(self, map: Mapping[str, float]):
        assert all(k in self.DEFAULT_RULES[self.env_metadata['heat_pump']['mode']].keys() for k in map.keys()), \
            f"Invalid action map schema: required={self.DEFAULT_RULES[self.env_metadata['heat_pump']['mode']].keys()} != setting={map.keys()}."
        self._action_map = {k: map.get(k, v) for k, v in self.DEFAULT_RULES[self.env_metadata['heat_pump']['mode']].items()}

    def predict(self, obs: Mapping[str, Any], action_names: bool=False):
        actions = {}

        # Data
        indoor_dry_bulb_temperature = obs['indoor_dry_bulb_temperature']
        indoor_temperature_setpoint = obs['indoor_dry_bulb_temperature_setpoint']
        outdoor_dry_bulb_temperature = obs['outdoor_dry_bulb_temperature']
        underground_temperature = obs['underground_temperature']
        comfort_band = obs['comfort_band']
        occupant_count = obs['occupant_count']

        # Metadata
        hp_mode = self.env_metadata['heat_pump']['mode']
        hp_target = self.env_metadata['heat_pump']['target_temperature'][hp_mode]
        hp_source = self.env_metadata['heat_pump']['source']
        battery_available = len(self.env_metadata['thermal_battery']) > 0
        temp_delta = indoor_dry_bulb_temperature - indoor_temperature_setpoint

        # Heat pump action
        if hp_mode == 'heating':
            if temp_delta > comfort_band:
                actions['heat_pump'] = 0.0
            elif 0 <= temp_delta <= comfort_band:
                actions['heat_pump'] = self.action_map['heat_pump_over_setpoint'] if occupant_count > 0.0 else 0.0
            else:
                key = 'band' if temp_delta < -comfort_band else 'setpoint'
                actions['heat_pump'] = self.action_map[f'heat_pump_under_{key}']

        else:
            if temp_delta < -comfort_band:
                actions['heat_pump'] = 0.0
            elif -comfort_band <= temp_delta <= 0.0:
                actions['heat_pump'] = self.action_map['heat_pump_under_setpoint'] if occupant_count > 0.0 else 0.0
            else:
                key = 'band' if temp_delta > comfort_band else 'setpoint'
                actions['heat_pump'] = self.action_map[f'heat_pump_over_{key}']

        # Source selection action
        if hp_source is None:
            air_delta = hp_target - outdoor_dry_bulb_temperature if hp_mode == 'heating' else outdoor_dry_bulb_temperature - hp_target
            water_delta = hp_target - underground_temperature if hp_mode == 'heating' else underground_temperature - hp_target
            actions['source'] = 1 if air_delta <= water_delta else 0 

        # Thermal Battery action
        if battery_available:     
            if hp_mode == 'heating':
                actions['thermal_battery'] = (
                    self.action_map['thermal_battery_charge_rate'] if temp_delta >= 0
                    else -self.action_map['thermal_battery_discharge_rate']
                )
            else:
                actions['thermal_battery'] = (
                    self.action_map['thermal_battery_charge_rate'] if temp_delta <= 0.0
                    else -self.action_map['thermal_battery_discharge_rate']
                )

        return actions if action_names else list(actions.values())