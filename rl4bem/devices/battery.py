# Utils
import numpy as np
from gymnasium import spaces
from typing import Any, Optional, Mapping
from abc import ABC, abstractmethod

# RL4BEM imports
from rl4bem.devices.common import ControllableDevice
from rl4bem.devices.hvac import HVACDevice


class Battery(ControllableDevice, ABC):
    """
    Battery device base class.

    Parameters
    ----------
    :param efficiency: Technical efficiency.
    :type efficiency: float
    :param capacity: Maximum battery capacity.
    :type capacity: float
    :param **kwargs: Keyword argyments for `rl44bem.base.Environment` initialization.
    :type **kwargs: Mapping[str, Any]
    """
    def __init__(self, efficiency: float, capacity: float, **kwargs: Mapping[str, Any]):
        super().__init__(efficiency=efficiency, **kwargs)

        # Battery capacity
        self.capacity = capacity

    @property
    def capacity(self) -> float:
        """Battery capacity."""
        return self._capacity

    @capacity.setter
    def capacity(self, value: float):
        assert value > 0, f"Invalid battery capacity {value}. Must be > 0."
        self._capacity = value

    @abstractmethod
    def action_to_charge(self, action: float, **kwargs) -> float:
        """
        Convert action signal to the charged capacity of the battery.

        Parameters
        ----------
        :param action: Action signal to convert.
        :type action: float
        :param kwargs: Keyword arguments required for conversion.
        :type kwargs: Mapping[str, Any]

        Returns
        ----------
        :return: the charged capacity.
        :rtype: float
        """
        pass

    @abstractmethod
    def action_to_discharge(self, action: float, **kwargs) -> float:
        """
        Convert action signal to the discharged capacity of the battery.
    
        Parameters
        ----------
        :param action: Action signal to convert.
        :type action: float
        :param kwargs: Keyword arguments required for conversion.
        :type kwargs: Mapping[str, Any]

        Returns
        ----------
        :return: the discharged capacity.
        :rtype: float
        """
        pass  

    @abstractmethod
    def get_metadata(self) -> Mapping[str, Any]:
        return {
            **super().get_metadata(),
            'capacity': self._capacity
        }


class ThermalBattery(Battery):
    """
    Thermal Battery class.

    Parameters
    ----------
    :param efficiency: Technical efficiency.
    :type efficiency: float
    :param capacity: Maximum battery capacity.
    :type capacity: float
    :param loss_coef: Capacity loss between consecutive time steps.
    :type loss_coef: float
    :param initial_soc: Battery State of Charge at the beginning of simulation.
    :type initial_soc: Optional[float]
    :param max_input_power: Maximum amount of energy that can be input to the battery at each time step.
    :type max_input_power: Optional[float]
    :param max_output_power: Maximum amount of energy that can be output by the battery at each time step.
    :type max_output_power: Optional[float]
    :param **kwargs: Other keyword arguments to initialize super classes.
    :type **kwargs: Mapping[str, Any]
    """
    def __init__(
            self, 
            efficiency: float, 
            capacity: float, 
            loss_coef: float, 
            initial_soc: Optional[float]=None,
            max_input_power: Optional[float]=None,
            max_output_power: Optional[float]=None, 
            **kwargs: Mapping[str, Any]
        ):
        super().__init__(efficiency=efficiency, capacity=capacity, **kwargs)
        self.loss_coef = loss_coef
        self.initial_soc = initial_soc
        self.max_input_power = max_input_power
        self.max_output_power = max_output_power

    @property
    def action_space(self):
        return spaces.Box(low=-1.0, high=1.0, dtype=np.float32)
    
    @property
    def loss_coef(self) -> float:
        """Thermal Battery capacity loss coefficient between consecutive time steps."""
        return self._loss_coef
    
    @property
    def initial_soc(self) -> float:
        """Battery State of Charge at the beginning of simulation [%]."""
        return self._initial_soc
    
    @property
    def max_input_power(self) -> float:
        """Maximum amount of energy that can be input to the battery at each time step [kW]."""
        return self._max_input_power
    
    @property
    def max_output_power(self) -> float:
        """Maximum amount of energy that can be output by the battery at each time step [kW]."""
        return self._max_output_power
    
    @property
    def soc(self) -> np.ndarray:
        """Thermal Battery State of Charge evolution within a simulation episode [%]."""
        return self._soc
    
    @property
    def energy_init(self) -> float:
        """
        Thermal Battery capacity prior to the charge/discharge at each `time_step`[kW].

        NOTE
        ----------
        Takes energy loss proportional to `sefl.loss_coef` into account.
        """
        time_step = max(self.episode_time_step-1, 0)
        return max(0.0, self._soc[time_step]*self._capacity*(1 - self._loss_coef))
    
    @property
    def energy_balance(self) -> np.ndarray:
        """Evolution of the (dis)charged energy by/to the battery within a simulation episode [kWh]."""
        return self._energy_balance

    @property
    def equivalent_electrical_energy(self) -> np.ndarray:
        """Equivalent electrical energy (dis)charged by/to the battery within a simulation episode [kWh]."""
        return self._equivalent_electrical_energy
        
    @property
    def round_trip_efficiency(self) -> float:
        """Square root of the battery efficiency."""
        return self._efficiency**0.5

    @loss_coef.setter
    def loss_coef(self, new_coef: float):
        assert 0.0 <= new_coef <= 1.0, f'Invalid capacity {new_coef}. Must be in [0, 1].'
        self._loss_coef = new_coef

    @initial_soc.setter
    def initial_soc(self, new_soc: float):
        assert new_soc is None or 0.0 <= new_soc <= 1.0, f'Invalid capacity {new_soc}. Must be in [0, 1].'
        self._initial_soc = 0.0 if new_soc is None else new_soc

    @max_input_power.setter
    def max_input_power(self, new_power: float):
        assert new_power is None or new_power >= 0, f'Invalid input power {new_power}. Must be >= 0.'
        self._max_input_power = new_power

    @max_output_power.setter
    def max_output_power(self, new_power: float):
        assert new_power is None or new_power >= 0, f'Invalid output power {new_power}. Must be >= 0.'
        self._max_output_power = new_power

    def action_to_charge(self, action: float, supplier: HVACDevice, **hvac_kwargs: Mapping[str, Any]):
        """
        Convert action signal to the charged capacity of the battery.
        
        Parameters
        ----------
        :param action: Action signal to convert.
        :type action: float
        :param supplier: HVAC device supplying the thermal energy to store.
        :type supplier: HVACDevice
        :param kwargs: Keyword arguments required for conversion.
        :type kwargs: Mapping[str, Any]
        
        Returns
        ----------
        :return: the charged capacity.
        :rtype: float
        """
        assert action >= 0.0, f"Negative action signal for battery charge {action}. Must be positive."
        energy_to_charge = action * self._capacity * self.wh_conversion_ratio
        energy_init = self.energy_init

        # Source energy from the HVAC device
        max_hvac_load = supplier.get_output_load(**hvac_kwargs)
        energy = min(energy_to_charge, max_hvac_load)
        energy = energy if self.max_input_power is None else np.nanmin([energy, self.max_input_power])

        # Set new SoC
        energy_final = min(energy_init + energy*self.round_trip_efficiency, self.capacity)
        self._soc[self.episode_time_step] = energy_final/max(self.capacity, 1e-6)

        # Update energy balance
        charged_energy = (energy_final - energy_init) / self.round_trip_efficiency
        self._energy_balance[self.episode_time_step] = charged_energy

        return charged_energy

    def action_to_discharge(self, action: float, thermal_load: Optional[float]=None):
        """
        Convert action signal to the discharged capacity of the battery.
    
        Parameters
        ----------
        :param action: Action signal to convert.
        :type action: float
        :param thermal_load: Maximum thermal load to satisfy.
        :type thermal_load: float 
        :param kwargs: Keyword arguments required for conversion.
        :type kwargs: Mapping[str, Any]

        Returns
        ----------
        :return: the discharged capacity.
        :rtype: float
        """
        assert action < 0.0, f"Positive action signal for battery charge {action}. Must be negative."
        energy_to_discharge = action * self._capacity * self.wh_conversion_ratio
        energy_init = self.energy_init
        
        # Energy to meet a requested thermal load
        energy = energy_to_discharge if thermal_load is None else max(energy_to_discharge, -thermal_load)
        energy = energy if self.max_output_power is None else np.nanmax([energy, -self.max_output_power])

        # Set new SoC
        energy_final = max(0.0, energy_init + energy/self.round_trip_efficiency)
        self._soc[self.episode_time_step] = energy_final/max(self.capacity, 1e-6)

        # Update energy balance
        discharged_energy = (energy_final - energy_init) * self.round_trip_efficiency
        self._energy_balance[self.episode_time_step] = discharged_energy

        return discharged_energy

    def reset(self, **kwargs: Mapping[str, Any]):
        """
        Reset the Thermal Battery to its initial state.

        Parameters
        ----------
        :param kwargs: Keyword parameters for `super().reset()`
        :type kwargs: Mapping[str, Any]
        """
        super().reset(**kwargs)
        self._soc = np.zeros(self.episode_length, dtype=np.float32)
        self._soc[0] = self.initial_soc
        self._energy_balance = np.zeros(self.episode_length, dtype=np.float32)
        self._equivalent_electrical_energy = np.zeros(self.episode_length, dtype=np.float32)

    def get_metadata(self) -> Mapping[str, Any]:
        return {
            **super().get_metadata(),
            'intial_soc': self._initial_soc,
            'loss_coef': self._loss_coef,
            'max_input_power': self._max_input_power,
            'max_input_power': self._max_output_power,
        }
