# Utils
import numpy as np
from gymnasium import spaces
from abc import ABC, abstractmethod
from typing import Any, Optional, Union, Iterable, Mapping

# RL4BEM imports
from rl4bem.devices import support
from rl4bem.devices.common import ControllableDevice


class HVACDevice(ControllableDevice, ABC):
    """
    Heating, Ventilation and Air Conditioning devices base class.

    Parameters
    ----------
    :param efficiency: HVAC device technical efficiency.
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
        """Available nominal power to be consumed [kWh]."""
        return self._nominal_power - self._electricity_consumption[self.episode_time_step]
    
    @nominal_power.setter
    def nominal_power(self, new_pow: float):
        assert new_pow >= 0, f'Invalid nominal power {new_pow}. Must be >= 0.'
        self._nominal_power = new_pow

    @property
    @abstractmethod
    def max_output_load(self):
        pass

    @abstractmethod
    def action_to_load(self, action: Union[float, Iterable[float]], **kwargs: Mapping[str, Any]) -> float:
        """
        Convert the action signal into the generated thermal load in kWh.
        
        Parameters
        ----------
        :param action: Action signal to convert.
        :type action: Union[float, Iterable[float]]
        :param kwargs: Keyword arguments required for the conversion.
        :type kwargs: Mapping[str, Any]

        Returns
        ----------
        :return: the generated thermal load [kWh].
        :rtype: float
        """
        pass

    @abstractmethod
    def get_output_load(self, **kwargs: Mapping[str, Any]) -> float:
        """
        Calculate the maximum output thermal power.

        Parameters
        ----------
        :param kwargs: Keyword arguments for calculation.
        :type param: Mapping[str, Any]

        Returns
        ----------
        :return: the maximum thermal load that can be generated [kWh].
        :rtype: float
        """
        pass

    @abstractmethod
    def get_input_power(self, output_load: float, **kwargs: Mapping[str, Any]) -> float:
        """
        Calculate the required electrical energy to input for `output_load` generation.

        Parameters
        ----------
        :param output_load: Output thermal load to generate [kWh].
        :type output_load: float
        :param kwargs: Keyword arguments for calculation
        :type kwargs: Mapping[str, Any]

        Returns
        ----------
        :return: the required electrical energy to input  for `output_load` generation.
        :rtype: float
        """
        pass

    @abstractmethod
    def get_metadata(self) -> Mapping[str, Any]:
        return {
            **super().get_metadata(),
            'nominal_power': self._nominal_power
        }

    def reset(self):
        super().reset()
        self._electricity_consumption = np.zeros(self.episode_length, dtype=np.float32)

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


class HeatPump(HVACDevice):
    """
    Heat Pump class.

    Parameters
    ----------
    :param efficiency: Technical efficiency.
    :type efficiency: float
    :param nominal_power: Heat Pump's nominal power.
    :type nominal_power: float
    :param mode: Heat Pump HVAC mode (either `cooling` or `heating`).
    :type mode: str
    :param max_cop: Maximum value of the Coefficient of Percormance can be achieved by the heat pump.
    :type max_cop: float
    :param target_temperature: Target temperatures for CoP measurement depending on `mode`.
    :type target_temperature: Mapping[str, float]
    :param **kwargs: Other keyword arguments to initialize super classes.
    :type **kwargs: Mapping[str, Any]

    NOTE
    ----------
    This class supports both single- and multi-source configurations.
    """
    def __init__(
            self, 
            efficiency: float, 
            nominal_power: float, 
            mode: str,
            source: str,
            target_temperature: Mapping[str, float],
            max_cop: float,
            water_loop: Optional[Union[support.BaseGroundLoop, Mapping[str, Any]]]=None,
            **kwargs: Mapping[str, Any]
        ):
        super().__init__(efficiency=efficiency, nominal_power=nominal_power, **kwargs)

        # Standard Heat Pump info
        self.mode = mode
        self.target_temperature = target_temperature
        self.source = source
        self.active_source = source if source != 'multi' else 'air'
        self.max_cop = max_cop

        # Water loop for Water-To-Air heat pump
        assert not (self.source in ['water', 'multi'] and water_loop is None), "No water tank info provided for Water-To-Air heat pump."
        self.water_loop = water_loop

    @property
    def action_space(self) -> spaces.Box:
        if self.source == 'multi':
            return spaces.Box(low=np.array([0.0, 0.0], dtype=np.float32), high=np.array([1.0, 1.0], dtype=np.float32), dtype=np.float32)
        else:
            return spaces.Box(low=0.0, high=1.0, dtype=np.float32)

    @property
    def mode(self) -> str:
        """Heat Pump HVAC mode."""
        return self._mode

    @property
    def target_temperature(self) -> float:
        """Heat Pump target temperature for CoP measurement."""
        return self._target_temperature[self._mode]

    @property
    def source(self) -> Optional[str]:
        """Thermal source configuration of the heat pump."""
        return self._source

    @property
    def active_source(self) -> Optional[str]:
        """Source the heat pump exchanges heat with at the current `self.episode_timestep`."""
        return self._active_source
    
    @property
    def max_cop(self) -> float:
        return self._max_cop

    @property
    def water_loop(self) -> Optional[support.BaseGroundLoop]:
        return self._water_loop

    @property
    def source_history(self) -> np.ndarray:
        """Hisotry of source usage throughout a simulation episode."""
        return self._source_history

    @property
    def max_output_load(self) -> float:
        return self._nominal_power*self._max_cop
    
    @mode.setter
    def mode(self, mode: str):
        assert mode in ['heating', 'cooling'], f'Invalid Heat Pump mode {mode}. Must be either `heating` or `cooling`.'
        self._mode = mode

    @target_temperature.setter
    def target_temperature(self, dict: Mapping[str, float]):
        assert dict.keys() == {'cooling', 'heating'}, f"Invaid schema for target temperatures: {dict.keys()}."
        self._target_temperature = dict

    @source.setter
    def source(self, new_source: Optional[str]):
        assert new_source is None or new_source in ['air', 'water', 'multi'], f"Source {new_source} is not supported. Choose either `air`, `water` or `multi`."
        self._source = new_source

    @active_source.setter
    def active_source(self, new_source: str):
        assert new_source in ['air', 'water'], f'Unknown HP source {new_source}. Must be either `air` or `water`.'
        self._active_source = new_source
        if hasattr(self, '_source_history'):
            self._source_history[self.episode_time_step] = 1 if new_source == 'air' else -1

    @max_cop.setter
    def max_cop(self, cop: float):
        assert cop > 0.0, f"Invalid assignment for the COP: {cop}. Must be > 0.0."
        self._max_cop = cop

    @water_loop.setter
    def water_loop(self, loop: Optional[Union[support.BaseGroundLoop, Mapping[str, Any]]]):
        if loop is None or isinstance(loop, support.BaseGroundLoop):
            self._water_loop = loop
        else:
            loop_cls = getattr(support, loop['class'], None)
            loop_kwargs = loop.get('attributes', {})
            self._water_loop = loop_cls(**loop_kwargs)

    def reset(self):
        super().reset()
        self._source_history = np.zeros(self.episode_length, dtype=np.float32)
        if self.water_loop is not None:
            # Set `Environment` kwargs
            if self._water_loop is not None:
                self._water_loop.seed = self.seed
                self._water_loop.episode_length = self.episode_length
                self._water_loop.controls_per_hour = self.controls_per_hour            
            self._water_loop.reset()

    def step(self):
        super().step()
        if self._water_loop is not None:
            self._water_loop.step()

    def action_to_load(
            self, 
            action: Union[float, Iterable[float]],
            outdoor_dry_bulb_temperature: float,
            underground_temperature: Optional[float],
        ) -> float:
        # Manage the thermal source choice
        if self._source == 'multi':
            heat_pump_pct, source_choice = action
            self.active_source = 'air' if source_choice >= 0.5 else 'water'
        else:
            heat_pump_pct = action
            self.active_source = self.source

        # Convert the action to the generated thermal demand
        output_power = heat_pump_pct * self.nominal_power * self.wh_conversion_ratio
        thermal_load = self.get_output_load(
            outdoor_dry_bulb_temperature=outdoor_dry_bulb_temperature,
            underground_temperature=underground_temperature,
            max_electric_power=output_power
        )

        return thermal_load

    def get_cop(self, source_temperature: Union[Iterable[float], float], mode: Optional[str]=None) -> float:
        """
        Calculate the Carnot cycle CoP for heating or cooling mode. CoP is set to 20 if < 0 or > 20.

        Parameters
        ----------
        :param source_temperature: Source temperature [C].
        :type source_temperature: float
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
        source_temperature = np.array(source_temperature, dtype=np.float32)

        # Calculate CoP
        if mode == 'heating':
            cop = self.efficiency*c_to_k(target_temperature) / np.maximum((target_temperature - source_temperature), 1e-6)
        else:
            cop = self.efficiency*c_to_k(target_temperature) / np.maximum((source_temperature - target_temperature), 1e-6)
        
        cop = np.array(cop, dtype=np.float32)
        cop[cop < 0] = self._max_cop
        cop[cop > self._max_cop] = self._max_cop
        return cop

    def get_output_load(
            self,
            outdoor_dry_bulb_temperature: float, 
            max_electric_power: Optional[float]=None,
            underground_temperature: Optional[float]=None,
            source: Optional[str]=None
        ) -> float:

        # Choose source
        source = self.active_source if source is None else source
        assert source is not None, "No source has been set/selected."
        if source == 'air':
            source_temperature = outdoor_dry_bulb_temperature
        else:
            source_temperature = underground_temperature

        # Compute CoP 
        cop = self.get_cop(source_temperature)

        # Return the maximum output thermal load
        if max_electric_power is None: 
            max_out_power = self.available_nominal_power*cop  
        else:
            max_out_power = np.min([max_electric_power, self.available_nominal_power], axis=0)*cop

        return max_out_power.astype(np.float32)

    def get_input_power(
            self,
            output_load: float, 
            outdoor_dry_bulb_temperature: float, 
            underground_temperature: Optional[float]=None, 
            source: Optional[str]=None
        ) -> float:
        # Choose source
        source = self.active_source if source is None else source
        assert source is not None, "No source has been set/selected."
        if source == 'air':
            source_temperature = outdoor_dry_bulb_temperature
        else:
            source_temperature = underground_temperature

        return output_load/self.get_cop(source_temperature)

    def get_borehole_temperature(self, doy: int, t: int=None) -> float:
        """
        Return the temperature recorder at the top of the borehole at the current `self.episode_time_step`.

        Parameters
        ----------
        :param doy: Day of the Year (1-365)
        :type doy: int
        """
        t = self.episode_time_step if t is None else t
        assert 0 <= t <= self.episode_length, f"Invalid record time step {t}. Must be in [0,{self.episode_length}]."

        # No water loop
        if self._water_loop is None:
            return 0.0

        # Borehole temperature has already been computed
        if self.episode_time_step > 0:
            return self._water_loop.borehole_temperature[t]

        # Fallback value (initial undisturbed temperature)
        return self._water_loop.kasuda_undisturbed_temperature(doy=doy)
    
    def get_metadata(self) -> Mapping[str, Any]:
        return {
            **super().get_metadata(),
            'mode': self._mode,
            'target_temperature': self._target_temperature,
            'source': self._source,
            'water_loop': (
                {**self._water_loop.get_metadata()}
                if self._water_loop is not None else {} 
            )
        }
    

class SingleSourceHeatPump(HVACDevice):
    """
    Single-Source Heat Pump class.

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

    NOTE
    ----------
    This Heat Pump sources its energy by exchanging heat EXCUSIVELY with ambient air or the ground through an underground water loop.
    """
    def __init__(
            self, 
            efficiency: float, 
            nominal_power: float, 
            mode: str, 
            target_temperature: Mapping[str, float],
            water_loop: Optional[Union[support.BaseGroundLoop, Mapping[str, Any]]]=None,
            source: Optional[str]=None,
            **kwargs: Mapping[str, Any]
        ):
        super().__init__(efficiency=efficiency, nominal_power=nominal_power, **kwargs)

        # Standard Heat Pump info
        self.mode = mode
        self.target_temperature = target_temperature
        self.source = source

        # Water loop for Water-To-Air heat pump
        assert not (self.source == 'water' and water_loop is None), "No water tank info provided for Water-To-Air heat pump."
        self.water_loop = water_loop

    @property
    def mode(self) -> str:
        """Heat Pump HVAC mode."""
        return self._mode

    @property
    def target_temperature(self) -> float:
        """Heat Pump target temperature for CoP measurement."""
        return self._target_temperature[self._mode]

    @property
    def source(self) -> Optional[str]:
        """Source the heat pump exchanges heat with."""
        return self._source

    @property
    def source_history(self) -> np.ndarray:
        """Hisotry of source usage throughout a simulation episode."""
        return self._source_history

    @property
    def water_loop(self) -> Optional[support.BaseGroundLoop]:
        return self._water_loop
    
    @mode.setter
    def mode(self, mode: str):
        assert mode in ['heating', 'cooling'], f'Invalid Heat Pump mode {mode}. Must be either `heating` or `cooling`.'
        self._mode = mode

    @target_temperature.setter
    def target_temperature(self, dict: Mapping[str, float]):
        assert dict.keys() == {'cooling', 'heating'}, f"Invaid schema for target temperatures: {dict.keys()}."
        self._target_temperature = dict

    @source.setter
    def source(self, new_source: Optional[str]):
        assert new_source is None or new_source in ['air', 'water'], f"Source {new_source} is not supported. Choose either `air` or `water`."
        self._source = new_source

    @water_loop.setter
    def water_loop(self, loop: Optional[Union[support.BaseGroundLoop, Mapping[str, Any]]]):
        if loop is None or isinstance(loop, support.BaseGroundLoop):
            self._water_loop = loop
        else:
            loop_cls = getattr(support, loop['class'], None)
            loop_kwargs = loop.get('attributes', {})
            self._water_loop = loop_cls(**loop_kwargs)

    def reset(self):
        super().reset()
        self._source_history = np.ones(self.episode_length, dtype=np.float32)
        if self.water_loop is not None:
            # Set `Environment` kwargs
            if self._water_loop is not None:
                self._water_loop.seed = self.seed
                self._water_loop.episode_length = self.episode_length
                self._water_loop.controls_per_hour = self.controls_per_hour            
            self._water_loop.reset()
            self._source_history = -self._source_history

    def step(self):
        super().step()
        if self._water_loop is not None:
            self._water_loop.step()

    def get_cop(self, source_temperature: Union[Iterable[float], float], mode: Optional[str]=None) -> float:
        """
        Calculate the Carnot cycle CoP for heating or cooling mode. CoP is set to 20 if < 0 or > 20.

        Parameters
        ----------
        :param source_temperature: Source temperature [C].
        :type source_temperature: float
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
        source_temperature = np.array(source_temperature, dtype=np.float32)

        # Calculate CoP
        if mode == 'heating':
            cop = self.efficiency*c_to_k(target_temperature) / np.maximum((target_temperature - source_temperature), 1e-6)
        else:
            cop = self.efficiency*c_to_k(target_temperature) / np.maximum((source_temperature - target_temperature), 1e-6)
        
        cop = np.array(cop, dtype=np.float32)
        cop[cop < 0] = 20
        cop[cop > 20] = 20
        return cop

    def get_borehole_temperature(self, doy: int, t: int=None) -> float:
        """
        Return the temperature recorder at the top of the borehole at the current `self.episode_time_step`.

        Parameters
        ----------
        :param doy: Day of the Year (1-365)
        :type doy: int
        """
        t = self.episode_time_step if t is None else t
        assert 0 <= t <= self.episode_length, f"Invalid record time step {t}. Must be in [0,{self.episode_length}]."

        # No water loop
        if self._water_loop is None:
            return 0.0

        # Borehole temperature has already been computed
        if self.episode_time_step > 0:
            return self._water_loop.borehole_temperature[t]

        # Fallback value (initial undisturbed temperature)
        return self._water_loop.kasuda_undisturbed_temperature(doy=doy)

    def get_max_output_power(
            self,
            doy: int,  
            outdoor_dry_bulb_temperature: float, 
            max_electric_power: Optional[float],
            underground_temperature: Optional[float]=None,
            source: Optional[str]=None
        ) -> float:
        """
        Calculate maximum output power from heat pump given `cop`, `available_nominal_power` and `max_electric_power` limitations.

        Parameters
        ----------
        :param doy: Day of the year (1-365)
        :type doy: int
        :param outdoor_dry_bulb_temperature: Outdoor dry bulb temperature [C].
        :type outdoor_dry_bulb_temperature: float
        :param underground_temperature: Temperature measured at the top of the underground water loop [C].
        :type underground_temperature: float
        :param max_electric_power: Maximum amount of electric power that the heat pump can consume from the power grid.
        :type max_electric_power: float

        Returns
        ----------
        :return: the calculated maximum output power.
        :rtype: float
        """
        # Choose source
        source = self.source if source is None else source
        assert source is not None, "No source has been set/selected."
        if source == 'air':
            source_temperature = outdoor_dry_bulb_temperature
        else:
            source_temperature = underground_temperature

        # Compute CoP 
        cop = self.get_cop(source_temperature)

        if max_electric_power is None: 
            max_out_power = self.available_nominal_power*cop  
        else:
            max_out_power = np.min([max_electric_power, self.available_nominal_power], axis=0)*cop

        return max_out_power.astype(np.float32)

    def get_input_power(
            self,
            doy: int, 
            output_power: float, 
            outdoor_dry_bulb_temperature: float, 
            underground_temperature: Optional[float]=None, 
            source: Optional[str]=None
        ) -> float:
        """
        Calculate power needed to meet `output_power` given `cop` limitations.

        Parameters
        ----------
        :param doy: Day of the year (1-365)
        :type doy: int
        :param outdoor_dry_bulb_temperature: Outdoor dry bulb temperature [C].
        :type outdoor_dry_bulb_temperature: float
        :param underground_temperature: Temperature measured at the top of the underground water loop [C].
        :type underground_temperature: float

        Returns
        ----------
        :return: the calculated input power to supply [kW].
        :rtype: float
        """
        # Choose source
        source = self.source if source is None else source
        assert source is not None, "No source has been set/selected."
        if source == 'air':
            source_temperature = outdoor_dry_bulb_temperature
        else:
            source_temperature = underground_temperature

        return output_power/self.get_cop(source_temperature)
    
    def get_metadata(self) -> Mapping[str, Any]:
        return {
            **super().get_metadata(),
            'mode': self._mode,
            'target_temperature': self._target_temperature,
            'source': self._source,
            'water_loop': (
                {**self._water_loop.get_metadata()}
                if self._water_loop is not None else {} 
            )
        }
    

class MultiSourceHeatPump(SingleSourceHeatPump):
    """
    Multi-Source Heat Pump device class.

    Parameters
    ----------
    :param efficiency: Technical efficiency.
    :type efficiency: float
    :param nominal_power: Heat Pump's nominal power.
    :type nominal_power: float
    :param mode: Heat Pump HVAC mode (either `cooling` or `heating`).
    :type mode: str
    :param target_temperature: Target temperature for CoP measurement.
    :type target_temperature: float
    :param tank_depth: Depth level of the undergound loop.
    :type tank_depth: float
    :param soil_alpha: Soil thermal diffusivity.
    :type soil_alpha: float
    :param kasuda_params: Kasuda models parameters for estimating underground temperature.
    :type kasuda_params: Mapping[str, float]
    :param **kwargs: Other keyword arguments to initialize super classes.
    :type **kwargs: Mapping[str, Any]

    NOTE
    ----------
    This Heat Pump sources its energy by exchanging heat DYNAMICALLY with ambient air or the ground through an underground water loop.
    """
    def __init__(
            self, 
            efficiency: float, 
            nominal_power: float, 
            mode: str, 
            target_temperature: Mapping[str, float], 
            water_loop: Union[support.BaseGroundLoop, Mapping[str, Any]], 
            **kwargs
        ):
        super().__init__(
            efficiency=efficiency, 
            nominal_power=nominal_power, 
            mode=mode, 
            target_temperature=target_temperature,
            water_loop=water_loop,
            **kwargs
        )

        # Active source
        self.active_source = 'air'

    def reset(self):
        super().reset()
        self._source_history = np.ones(self.episode_length, dtype=np.float32)

    @property
    def active_source(self) -> str:
        """Return the source currently used by the DSHP."""
        return self._active_source
    
    @active_source.setter
    def active_source(self, source: str):
        assert source in ['air', 'water'], f'Unknown HP source {source}. Must be either `air` or `water`.'
        self._active_source = source
        if hasattr(self, '_source_history'):
            self._source_history[self.episode_time_step] = 1 if source == 'air' else -1


    def get_max_output_power(
            self, 
            doy: int, 
            outdoor_dry_bulb_temperature: float, 
            max_electric_power: Optional[float],
            underground_temperature: Optional[float]=None, 
            source: Optional[str]=None
        ) -> float:
        """
        Calculate maximum output power from heat pump given `cop`, `available_nominal_power` and `max_electric_power` limitations.

        Parameters
        ----------
        :param doy: Day of the year (1-365)
        :type doy: int
        :param outdoor_dry_bulb_temperature: Outdoor dry bulb temperature [C].
        :type outdoor_dry_bulb_temperature: float
        :param max_electric_power: Maximum amount of electric power that the heat pump can consume from the power grid.
        :type max_electric_power: float

        Returns
        ----------
        :return: the calculated maximum output power.
        :rtype: float
        """
        source = self._active_source if source is None else source
        return super().get_max_output_power(
            doy=doy,
            outdoor_dry_bulb_temperature=outdoor_dry_bulb_temperature,
            underground_temperature=underground_temperature,
            max_electric_power=max_electric_power,
            source=self._active_source
        )
    
    def get_input_power(
            self, 
            output_power: float, 
            doy: int, 
            outdoor_dry_bulb_temperature: float,
            underground_temperature: Optional[float]=None,
            source: Optional[str]=None
        ) -> float:
        """
        Calculate power needed to meet `output_power` given `cop` limitations.

        Parameters
        ----------
        :param doy: Day of the year (1-365)
        :type doy: int
        :param output_power: Output power from heat pump.
        :type output_power: float
        :param outdoor_dry_bulb_temperature: Outdoor dry bulb temperature [C].
        :type outdoor_dry_bulb_temperature: float

        Returns
        ----------
        :return: the calculated input power to supply.
        :rtype: float
        """
        source = self._active_source if source is None else source
        return super().get_input_power(
            output_power=output_power,
            doy=doy,
            outdoor_dry_bulb_temperature=outdoor_dry_bulb_temperature,
            underground_temperature=underground_temperature,
            source=self._active_source        
        )