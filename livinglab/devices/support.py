# Math
import numpy as np
import pygfunction as gt

# Utils
from typing import Any, Optional, Union, Iterable, Tuple, Mapping

# RL4BEM imports
from livinglab.base import Environment 
 
 
class BaseGroundLoop(Environment):
    """
    Base class for an underground water loop made of a single vertical borehole.
 
    Parameters
    ----------
    :param borehole_depth: Depth of the top of the borehole [m].
    :param soil_alpha: Soil thermal diffusivity [m^2/day].
    :type soil_alpha: float
    :param ka_params: Kasuda-Achenbach model parameters for estimating undisturbed underground temperature.
    :type ka_params: Mapping[str, float]
    :param kwargs: Keyword arguments for superclass initialization.
    :type kwargs: Mapping[str, Any]

    NOTE
    ----------
    This class returns undisturbed underground temperature readings, using the Kasuda-Achenbach model [1].

    References
    ----------
    [1] Earth Temperature and Thermal Diffusivity at Selected Stations in the United States. Kasuda, et al. 1965
    """ 
    def __init__(
            self,
            borehole_depth: float=10.0,
            soil_alpha: float=0.052,
            ka_params: Optional[Mapping[str, Union[str, float]]]=None,
            **kwargs: Mapping[str, Any]
        ):
        super().__init__(**kwargs)

        # Borehole depth
        self.borehole_depth = borehole_depth

        # Soil info
        assert soil_alpha > 0
        self.soil_alpha = soil_alpha

        # Kasuda-Achenbach model parameters
        self.ka_params = ka_params
 
    @property
    def alpha_si(self) -> float:
        """Soil thermal diffusivity [m^2/s]."""
        return self.soil_alpha / 86400.0

    @property
    def ka_params(self) -> Optional[Mapping[str, Union[int, float]]]:
        """Kasuda-Achenbach model parameters."""
        return self._ka_params

    @property
    def borehole_temperature(self) -> np.ndarray:
        """Underground temperature measured at the top of the borehole [C]."""
        return self._borehole_temperature

    @ka_params.setter
    def ka_params(self, params: Optional[Mapping[str, Union[int, float]]]):
        self._ka_params = params

    def reset(self):
        super().reset()
        self._borehole_temperature = np.zeros(self.episode_length, dtype=np.float32)

    def exchange(self, doy: float, t: Optional[int]=None, **kwargs):
        """
        Compute ground side thermal load exchanged at time step `t` and estimate its impact 
        on the underground temperature.
         
        Parameters
        ----------
        :param doy: Day of the Year (1-365) for Kasuda-Achenbach undisturbed temperature reading.
        :type doy: float
        :param t: Record time step (default `self.episode_time_step`)
        :type t: Optional[float]
        """
        t = self.episode_time_step if t is None else t
        assert 0 <= t <= self.episode_length, f"Invalid record time step {t}. Must be in [0,{self.episode_length}]."
        
        # Compute the undisturbed Kasuda-Achenbach reading
        temperature = self.kasuda_undisturbed_temperature(doy=doy)
        self._borehole_temperature[t] = temperature

    def temperature_bounds(self, doy: Optional[Iterable[int]]=None, **kwargs) -> Tuple[float, float]:
        """
        Return the minimum and maximum temperature values that can be measured.

        Returns
        ----------
        :return: the tuple (t_min, t_max) reading bounds.
        :rtype: Tuple[float, float]
        """
        doy = np.arange(1,366) if doy is None else np.asarray(doy)
        temps = self.kasuda_undisturbed_temperature(doy=doy)
        return temps.min(), temps.max()

    def kasuda_undisturbed_temperature(self, doy: Union[int, np.ndarray]) -> Union[float, np.ndarray]:
        """
        Compute the underground water temperature at `self.borehole_depth` level using the Kasuda-Archenbach model [1].
        
        Parameters
        ----------
        :param doy: Day of the year (1-365)
        :type doy: int
        :param update: Flag for updating sensor history.
        :type update: bool

        Returns
        ----------
        :return: the underground water temperature at `self.borehole_depth` level.
        :rtype: float

        References
        ----------
        [1] Earth Temperature and Thermal Diffusivity at Selected Stations in the United States. Kasuda, et al. 1965
        """
        if isinstance(doy, np.ndarray):
            z = np.array([self.borehole_depth]*len(doy), dtype=np.float32)
        else:
            z = self.borehole_depth
        
        omega = 2 * np.pi/365                              # Annual angular frequency
        decay = np.sqrt(np.pi / (365*self.soil_alpha))     # Spatial decay rate
        lag = 0.5 * np.sqrt(365 / (np.pi*self.soil_alpha)) # Phase lag coefficient

        damping = np.exp(-z * decay)
        phase = omega * (doy - self._ka_params['t0'] - z*lag)

        temperature = self._ka_params['mean'] - self._ka_params['amplitude']*damping*np.cos(phase)
        return temperature.astype(np.float32)
 
    def get_metadata(self) -> Mapping[str, Any]:
        return {
            'soil_alpha': self.soil_alpha,
            'borehole_height': self.borehole_depth
        }
 
 
class FiniteLineGroundLoop(BaseGroundLoop):
    """
    Single-borehole loop using Eskilson's finite line source g-function.
 
    Parameters
    ----------
    :param soil_conductivity: Soil thermal conductivity k [W/m/K].
    :type soil_conductivity: float
    :param borehole_height: Active length H of the borehole [m].
    :type borehole_height: float
    :param borehole_radius: Borehole radius r_b [m].
    :type borehole_radius: float
    :param n_gfunction_points: Number of log-spaced times at which the g-function is actually computed.
    :type n_gfunction_points: int
    :param borehole_resistance: Effective borehole thermal resistance R_b' [m*K/W].
    :type borehole_resistance: float
    :param kwargs: Arguments of `GroundLoop`.
    :type kwargs: Mapping[str, Any]

    NOTE
    ----------
    This class extends `BaseGroundLoop` by estimating the impact of the thermal load generated by the heat pump
    over time on the underground temperature, therefore the efficiency of the underground loop as thermal source.
    """ 
    def __init__(
            self,
            soil_conductivity: float=2.0,
            borehole_height: float=100.0,
            borehole_radius: float=0.075,
            borehole_resistance: float=0.1,
            n_gfunction_points: int=40,
            **kwargs
        ):
        super().__init__(**kwargs)

        # Soil conductivity
        self.soil_conductivity = soil_conductivity

        # Finite-line water loop info
        self.borehole_height = borehole_height
        self.borehole_radius = borehole_radius
        self.borehole_resistance = borehole_resistance
        
        # gfunction copmutation
        self.n_gfunction_points = n_gfunction_points
        self.kernel = self._build_kernel()

    @property
    def dt(self) -> float:
        """Duration of one control interval [s]."""
        return 3600.0 / self.controls_per_hour

    @property
    def cumulative_response(self) -> float:
        """Wall temperature change after 1 W/m held for the whole episode [K/(W/m)]."""
        return np.sum(self.kernel[:self.episode_length], dtype=np.float32)

    @property
    def load_history(self) -> np.ndarray:
        """Evolution of the heat injected per unit borehole length within an episode [W/m]."""
        return self._load

    @property
    def delta_history(self) -> np.ndarray:
        """Evolution of the borehole wall temperature perturbation within an episode [C]."""
        return self._delta_history

    @property
    def wall_temperature_delta(self) -> float:
        """Borehole wall temperature perturbation at the START of `step`, caused by the loads of steps 0..step-1 [C]."""
        if self.episode_time_step <= 0:
            return 0.0
            
        return np.dot(self._load[:self.episode_time_step], self.kernel[self.episode_time_step - 1::-1]).astype(np.float32)

    def reset(self):
        super().reset()
        self._load = np.zeros(self.episode_length, dtype=np.float32)
        self._delta_history = np.zeros(self.episode_length, dtype=np.float32)
        if len(self.kernel) < self.episode_length + 1:
            self.kernel = self._build_kernel()

    def exchange(self, output_power: float, cop: float, doy: float, t: Optional[int]=None, **kwargs):
        """
        Compute and store the ground side thermal load exchanged at time step `t`.

        Heating extracts Q * (1 - 1/CoP) from the ground, cooling rejects Q * (1 + 1/CoP) into it.
         
        Parameters
        ----------
        :param output_power: Thermal load output of the heat pump [kW] (negative = cooling).
        :type output_power: float
        :param cop: Coefficient of Performance achieved by the heat pump.
        :type cop: float
        :param doy: Day of the Year (1-365) for Kasuda-Achenbach undisturbed temperature reading.
        :type doy: float
        :param t: Record time step (default `self.episode_time_step`)
        :type t: Optional[float]
        """
        t = self.episode_time_step if t is None else t
        assert 0 <= t <= self.episode_length, f"Invalid record time step {t}. Must be in [0,{self.episode_length}]."

        # Compute and store ground side load
        ground_load = output_power * (1.0 + (np.sign(output_power)*1.0) / cop)
        self._load[t] = 1000.0 * ground_load / self.borehole_height
        
        # Compute temperature starting from undisturbed Kasuda-Achenbach reading
        undisturbed_temperature = self.kasuda_undisturbed_temperature(doy=doy)
        temperature = undisturbed_temperature + self.wall_temperature_delta + self._load[t]*self.borehole_resistance
        self._borehole_temperature[t] = temperature

    def temperature_bounds(
            self, 
            p_nom: float, 
            t_target: float,
            eta: float, 
            mode: str,  
            doy: Optional[Iterable[int]]=None
        ) -> Tuple[float, float]:
        """
        Return the minimum and maximum temperature values that can be measured.
    
        Returns
        ----------
        :param p_nom: Heat pump nominal power [kW].
        :type p_nom: float
        :param t_target: Heat Pump target operating temperature [C].
        :type t_target: float
        :param eta: Heat pump technical efficiency.
        :type eta: float
        :param mode: Heat pump mode.
        :type mode: str
        :return: the tuple (t_min, t_max) reading bounds.
        :rtype: Tuple[float, float]
        """
        # Beseline undisturbed Kasuda-Achenbach temperature
        doy = np.arange(1, 366) if doy is None else np.asarray(doy)
        temperature = self.kasuda_undisturbed_temperature(doy=doy)
        t_min, t_max = float(temperature.min()), float(temperature.max())

        # TODO: fix maximum swing simulation
        # Maximum CoP
        # t_source = t_max if mode == 'heating' else t_min
        # gap = (t_target - t_source) if mode == 'heating' else (t_source - t_target)
        # cop = min(eta * (t_target + 273.15) / max(gap, 1e-6), 20.0)

        # Largest ground load magnitude
        # max_ground_load = p_nom * max(cop - 1.0, 0.0) if mode == 'heating' else p_nom * (cop + 1.0)
        # q_max = 1000.0 * max_ground_load / self.borehole_height
        # swing = q_max * (self.cumulative_response + self.borehole_resistance)

        # return (t_min - swing, t_max) if mode == 'heating' else (t_min, t_max + swing)

        return (-t_max, t_max) if mode == 'heating' else (t_min, 2*t_max)
    
    def get_metadata(self) -> Mapping[str, Any]:
        return {
            **super().get_metadata(),
            'borehole_height': self.borehole_height,
            'borehole_radius': self.borehole_radius,
            'borehole_resistance': self.borehole_resistance,
            'n_gfunction_points': self.n_gfunction_points
        }

    def _build_kernel(self) -> np.ndarray:
        lags = self.dt * np.arange(1, self.episode_length + 2)
        step_response = np.concatenate(([0.0], self._gfunction(lags))) / (2.0 * np.pi * self.soil_conductivity)
        return np.diff(step_response)
 
    def _gfunction(self, times: np.ndarray) -> np.ndarray:
        # Copmutation points
        n_points = max(2, min(self.n_gfunction_points, len(times)))
        coarse = np.geomspace(times[0], times[-1], num=n_points)
        
        # 1x1 rectangular field to simulate a single borehole
        field = gt.borefield.Borefield.rectangle_field(
            N_1=1, N_2=1,
            B_1=1.0, B_2=1.0,
            H=self.borehole_height,
            D=self.borehole_depth,
            r_b=self.borehole_radius
        )

        gfunc = gt.gfunction.gFunction(field, self.alpha_si, time=coarse, method='equivalent')
        return np.interp(np.log(times), np.log(coarse), np.asarray(gfunc.gFunc, dtype=np.float64))
