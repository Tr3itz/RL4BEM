import numpy as np
from typing import Any, Optional, Union, Iterable, Mapping

from livinglab.base import Device


class ElectricDevice(Device):
    """
    Electric device class.

    Parameters
    ----------
    :param efficiency: Technical efficiency.
    :type efficiency: float
    :param nominal_power: Device's nominal power.
    :type nominal_power: float
    :param **kwargs: Other keyword arguments to initialize super classes.
    :type **kwargs: Mapping[str, Any]
    """
    def __init__(self, efficiency: Optional[float], nominal_power: float, **kwargs: Mapping[str, Any]):
        super().__init__(efficiency=efficiency, **kwargs)
        self.nominal_power = nominal_power

    @property
    def nominal_power(self) -> float:
        """Electrical Device's nominal power [kWh]."""
        return self._nominal_power
    
    @property
    def electricity_consumption(self) -> np.ndarray:
        """Evolution of the electricity consumed by the device within a simulation episode [kWh]."""
        return self._electricity_consumption
    
    @property
    def available_nominal_power(self):
        return self._nominal_power - self._electricity_consumption[self.episode_time_step]
    
    @nominal_power.setter
    def nominal_power(self, new_pow: float):
        assert new_pow >= 0, f'Invalid nominal power {new_pow}. Must be >= 0.'
        self._nominal_power = new_pow

    def update_electricity_consumption(self, electricity_consumption: float, enforce_polarity: bool=True):
        """
        Update the electricity consumed by the device at the current `episode_time_step`.

        Parameters
        ----------
        :param electricity_consumption: Consumed electricity.
        :type electricity_consumption: float
        :param enforce_polarity: Whether to consider only positive consumptions.
        :type enforce_polarity: bool
        """
        assert not enforce_polarity or electricity_consumption >= 0.0 or abs(electricity_consumption) < 1e-4, \
            f'Invalid electricity consumption value {electricity_consumption}. Must be >= 0.'
        self._electricity_consumption[self.episode_time_step] += electricity_consumption

    def reset(self):
        super().reset()
        self._electricity_consumption = np.zeros(self.episode_length, dtype=np.float32)

    def get_metadata(self) -> Mapping[str, Any]:
        return {
            **super().get_metadata(),
            'nominal_power': self.nominal_power
        }


class HeatPump(ElectricDevice):
    """
    Air powered Heat Pump class.

    Parameters
    ----------
    :param efficiency: Technical efficiency.
    :type efficiency: float
    :param nominal_power: Heat Pump's nominal power.
    :type nominal_power: float
    :param mode: Heat Pump HVAC mode (either `cooling` or `heating`).
    :type mode: str
    :param target_temperature: Target temperatures for CoP measurement depending on `mode`.
    :type target_temperature: Mapping[str, float]
    :param **kwargs: Other keyword arguments to initialize super classes.
    :type **kwargs: Mapping[str, Any]
    """
    def __init__(self, efficiency: float, nominal_power: float, mode: str, target_temperature: Mapping[str, float], **kwargs: Mapping[str, Any]):
        super().__init__(efficiency=efficiency, nominal_power=nominal_power, **kwargs)
        self.mode = mode
        self.target_temperature = target_temperature

    @property
    def mode(self) -> str:
        """Heat Pump HVAC mode."""
        return self._mode

    @property
    def target_temperature(self) -> float:
        """Heat Pump target temperature for CoP measurement."""
        return self._target_temperature[self._mode]
    
    @mode.setter
    def mode(self, mode: str):
        assert mode in ['heating', 'cooling'], f'Invalid Heat Pump mode {mode}. Must be either `heating` or `cooling`.'
        self._mode = mode

    @target_temperature.setter
    def target_temperature(self, dict: Mapping[str, float]):
        assert dict.keys() == {'cooling', 'heating'}, f"Invaid schema for target temperatures: {dict.keys()}."
        self._target_temperature = dict

    def get_cop(self, outdoor_dry_bulb_temperature: Union[Iterable[float], float], mode: Optional[str]=None) -> float:
        """
        Calculate the Carnot cycle CoP for heating or cooling mode. CoP is set to 20 if < 0 or > 20.

        Parameters
        ----------
        :param outdoor_dry_bulb_temperature: Outdoor dry bulb temperature [C].
        :type outdoor_dry_bulb_temperature: float
        :param mode: Heat Pump mode for CoP computation.
        :type mode: Optional[str]

        Returns
        ----------
        :return: the calculated Coefficient of Performance.
        :rtype: float
        """
        assert mode is None or mode in self._target_temperature.keys(), f"Invalid mode {mode} for CoP computation."
        if mode is None:
            mode = self._mode
            target_temperature = self.target_temperature
        else:
            target_temperature = self._target_temperature[mode]

        # Convert temperature from Celcius fo Kelvin
        c_to_k = lambda x: x + 273.15
        outdoor_dry_bulb_temperature = np.array(outdoor_dry_bulb_temperature, dtype=np.float32)

        # Calculate CoP
        if mode == 'heating':
            cop = self.efficiency*c_to_k(target_temperature) / np.maximum((target_temperature - outdoor_dry_bulb_temperature), 1e-6)
        else:
            cop = self.efficiency*c_to_k(target_temperature) / np.maximum((outdoor_dry_bulb_temperature - target_temperature), 1e-6)
        
        cop = np.array(cop, dtype=np.float32)
        cop[cop < 0] = 20
        cop[cop > 20] = 20
        return cop

    def get_max_output_power(self, outdoor_dry_bulb_temperature: float, max_electric_power: Optional[float]) -> float:
        """
        Calculate maximum output power from heat pump given `cop`, `available_nominal_power` and `max_electric_power` limitations.

        Parameters
        ----------
        :param outdoor_dry_bulb_temperature: Outdoor dry bulb temperature [C].
        :type outdoor_dry_bulb_temperature: float
        :param max_electric_power: Maximum amount of electric power that the heat pump can consume from the power grid.
        :type max_electric_power: float

        Returns
        ----------
        :return: the calculated maximum output power [kW].
        :rtype: float
        """
        # Compute CoP 
        cop = self.get_cop(outdoor_dry_bulb_temperature)

        if max_electric_power is None: 
            max_out_power = self.available_nominal_power*cop  
        else:
            max_out_power = np.min([max_electric_power, self.available_nominal_power], axis=0)*cop

        return max_out_power.astype(np.float32)

    def get_input_power(self, output_power: float, outdoor_dry_bulb_temperature: float) -> float:
        """
        Calculate power needed to meet `output_power` given `cop` limitations.

        Parameters
        ----------
        :param output_power: Output power from heat pump.
        :type output_power: float
        :param outdoor_dry_bulb_temperature: Outdoor dry bulb temperature [C].
        :type outdoor_dry_bulb_temperature: float

        Returns
        ----------
        :return: the calculated input power to supply [kW].
        :rtype: float
        """
        return output_power/self.get_cop(outdoor_dry_bulb_temperature)
    
    def get_metadata(self) -> Mapping[str, Any]:
        return {
            **super().get_metadata(),
            'mode': self._mode,
            'target_temperature': self._target_temperature
        }