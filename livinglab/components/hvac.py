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


class SingleSourceHeatPump(ElectricDevice):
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
            tank_depth: Optional[float]=None, 
            soil_alpha: Optional[float]=None, 
            kasuda_params: Optional[Mapping[str, Union[str, float]]]=None, 
            source: Optional[str]=None,
            **kwargs: Mapping[str, Any]
        ):
        super().__init__(efficiency=efficiency, nominal_power=nominal_power, **kwargs)

        # Standard Heat Pump info
        self.mode = mode
        self.target_temperature = target_temperature
        self.source = source

        # Water tank info for Water-To-Air heat pump
        self.tank_depth = tank_depth
        self.soil_alpha = soil_alpha
        self.kasuda_params = kasuda_params
        assert not(
            self.source == 'water' and (self.tank_depth is None or self.soil_alpha is None)
        ), "No water tank info provided for Water-To-Air heat pump."

    @property
    def mode(self) -> str:
        """Heat Pump HVAC mode."""
        return self._mode

    @property
    def target_temperature(self) -> float:
        """Heat Pump target temperature for CoP measurement."""
        return self._target_temperature[self._mode]

    @property
    def kasuda_params(self) -> Mapping[str, Union[int, float]]:
        """Return the parameters used by the Kasuda model."""
        return self._kasuda_params

    @property
    def source(self) -> Optional[str]:
        """Source the heat pump echanges heat with."""
        return self._source

    @property
    def source_history(self) -> np.ndarray:
        return self._source_history

    @property
    def underground_temperature(self) -> np.ndarray:
        return self._underground_temperature
    
    @mode.setter
    def mode(self, mode: str):
        assert mode in ['heating', 'cooling'], f'Invalid Heat Pump mode {mode}. Must be either `heating` or `cooling`.'
        self._mode = mode

    @target_temperature.setter
    def target_temperature(self, dict: Mapping[str, float]):
        assert dict.keys() == {'cooling', 'heating'}, f"Invaid schema for target temperatures: {dict.keys()}."
        self._target_temperature = dict

    @kasuda_params.setter
    def kasuda_params(self, params: Mapping[str, Union[int, float]]):
        self._kasuda_params = params

    @source.setter
    def source(self, new_source: Optional[str]):
        assert new_source is None or new_source in ['air', 'water'], f"Source {new_source} is not supported. Choose either `air` or `water`."
        self._source = new_source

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

    def reset(self):
        super().reset()
        self._underground_temperature = np.zeros(self.episode_length, dtype=np.float32)
        self._source_history = np.ones(self.episode_length, dtype=np.float32)
        if self.source == 'water':
            self._source_history = -self._source_history

    def get_max_output_power(self, doy: int, outdoor_dry_bulb_temperature: float, max_electric_power: Optional[float], source: Optional[str]=None) -> float:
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
        # Choose source
        source = self.source if source is None else source
        assert source is not None, "No source has been set/selected."
        underground_temperature = self.kasuda_underground_temperature(doy=doy)
        source_temperature = (
            outdoor_dry_bulb_temperature if source == 'air' else
            underground_temperature
        )

        # Compute CoP 
        cop = self.get_cop(source_temperature)

        if max_electric_power is None: 
            max_out_power = self.available_nominal_power*cop  
        else:
            max_out_power = np.min([max_electric_power, self.available_nominal_power], axis=0)*cop

        return max_out_power.astype(np.float32)

    def get_input_power(self, output_power: float, doy: int, outdoor_dry_bulb_temperature: float, source: Optional[str]=None) -> float:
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
        # Choose source
        source = self.source if source is None else source
        assert source is not None, "No source has been set/selected."
        underground_temperature = self.kasuda_underground_temperature(doy=doy)
        source_temperature = (
            outdoor_dry_bulb_temperature if source == 'air' else
            underground_temperature
        )

        return output_power/self.get_cop(source_temperature)

    def kasuda_underground_temperature(self, doy: Union[int, np.ndarray], update: bool=False) -> Union[float, np.ndarray]:
        """
        Compute the underground water temperature at `self.tank_depth` level using the Kasuda-Archenbach model [1].
        
        Parameters
        ----------
        :param doy: Day of the year (1-365)
        :type doy: int
        :param update: Flag for updating sensor history.
        :type update: bool

        Returns
        ----------
        :return: the underground water temperature at `self.tank_depth` level.
        :rtype: float

        References
        ----------
        [1] Earth Temperature and Thermal Diffusivity at Selected Stations in the United States. Kasuda, et al. 1965
        """
        if isinstance(doy, np.ndarray):
            z = np.array([self.tank_depth]*len(doy), dtype=np.float32)
        else:
            z = self.tank_depth
        
        omega = 2 * np.pi/365                              # Annual angular frequency
        decay = np.sqrt(np.pi / (365*self.soil_alpha))     # Spatial decay rate
        lag = 0.5 * np.sqrt(365 / (np.pi*self.soil_alpha)) # Phase lag coefficient

        damping = np.exp(-z * decay)
        phase = omega * (doy - self.kasuda_params['t0'] - z*lag)

        temperature = self.kasuda_params['mean'] - self.kasuda_params['amplitude']*damping*np.cos(phase)
        if update:
            assert not isinstance(temperature, np.ndarray), f"Trying to update underground temperature history with sequence."
            self._underground_temperature[self.episode_time_step] = temperature

        return temperature.astype(np.float32)
    
    def get_metadata(self) -> Mapping[str, Any]:
        return {
            **super().get_metadata(),
            'mode': self._mode,
            'target_temperature': self._target_temperature,
            'source': self._source,
            'tank_depth': self.tank_depth,
            'soil_aplha': self.soil_alpha,
            'kasuda_params': {
                **self.kasuda_params
            }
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
            tank_depth: float, 
            soil_alpha: float, 
            kasuda_params: Optional[Mapping[str, Union[str, float]]]=None, 
            **kwargs
        ):
        super().__init__(
            efficiency=efficiency, 
            nominal_power=nominal_power, 
            mode=mode, 
            target_temperature=target_temperature,
            tank_depth=tank_depth,
            soil_alpha=soil_alpha,
            kasuda_params=kasuda_params, 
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


    def get_max_output_power(self, doy: int, outdoor_dry_bulb_temperature: float, max_electric_power: Optional[float], source: Optional[str]=None) -> float:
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
            max_electric_power=max_electric_power,
            source=self._active_source
        )
    
    def get_input_power(self, output_power: float, doy: int, outdoor_dry_bulb_temperature: float, source: Optional[str]=None) -> float:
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
            source=self._active_source        
        )