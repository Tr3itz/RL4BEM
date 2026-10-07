# Gymnasium
import gymnasium as gym
from gymnasium import spaces

# Utils
import os
import json
import numpy as np
from matplotlib import pyplot as plt
from matplotlib import gridspec
from typing import Any, Optional, Union, Iterable, Tuple, List, Mapping, Dict, Callable
from typing_extensions import Self

# RL4BEM imports
from livinglab import devices
from livinglab.base import Environment
from livinglab.task import SimpleThermostat, SimpleOccupancy, Pricing
from livinglab.utils import reward
from livinglab.utils.ep_runner import EnergyPlusService
from livinglab.utils.preprocessing import Normalize, PeriodicNormalization
from livinglab.utils.functions import UtilsFunctions, KPIFunctions


class LivingLabEnv(gym.Env, Environment):
    """
    Official environment of **Benchmarking Reinforcement Learning for Multi-source HVAC Control and Building Energy Management**.

    Parameters
    ----------
    :param seed: Environment seed for experiment reproducibility.
    :type seed: int
    :param base_path: Base directory to retrieve simu lation data from.
    :type base_path: str
    :param ep_kwargs: Keyword arguments for `EnergyPlusRunner` initialization.
    :type ep_kwargs: Mapping[str, Any]
    :param rp_start: Starting point of EnergyPlus run period (default `None`, the run period of the building IDF file will be used).
    :type rp_start: Optional[Mapping[str, int]]
    :param rp_end: Ending point of EnergyPlus run period (default `None`, the run period of the building IDF file will be used).
    :type rp_end: Optional[Mapping[str, int]]
    :param controls_per_hour: Number of control actions to perform in one hour of simulation (default 1).
    :type controls_per_hour: int
    :param heat_pump_cfgs: Configurations for `HeatPump` initialization.
    :type heat_pump_cfgs: Mapping[str, Any]
    :param thermal_battery_cfgs: Configurations for `ThermalBattery` initialization (default `None`, only the heat pump will be controlled).
    :type thermal_battery_cfgs: Optional[Mapping[str, Any]]
    :param thermostat_cfgs: Configurations for `SimpleThermostat` initialization.
    :type thermostat_cfgs: Mapping[str, Any]
    :param occupancy_cfgs: Configurations for `SimpleOccupancy` initialization.
    :type occupancy_cfgs: Mapping[str, Any]
    :param pricing: Path to the file of pricing simulation.
    :type pricing: str
    :param active_observations: List of observation names returned by the enviornment at each timestep.
    :type active_observations: Iterable[str]
    :param inactive_observations: List of observation names hidden within the environment, and kept for reward calulation or other functions.
    :type inactive_observations: Iterable[str]
    :param observations_metadata: Observation information used for normalization (default `None`).
    :type observations_metadata: Optional[Mapping[str, Iterable[float]]]
    :param periodic_observations_metadata: Temporal observations information for periodic normalzation (default `None`).
    :type periodic_observations_metadata: Optional[Mapping[str, Iterable[float]]]

    References
    ----------
    [1]

    NOTE
    ----------
    The schema of `rp_start`/`rp_end` is:
    ```
    {
        "day": <run_period_day>,
        "month": <run_period_month>,
        "year": <run_period_year>
    }
    ```
    """
    def __init__(
            self,
            ep_kwargs: Mapping[str, Any],
            active_observations: Iterable[str],
            heat_pump_cfgs: Mapping[str, Any],
            thermostat_cfgs: Mapping[str, Any],
            occupancy_cfgs: Mapping[str, Any],
            pricing: str,
            reward_fn: Mapping[str, Any],
            seed: int=42, 
            base_path: str='../data',
            rp_start: Optional[Mapping[str, int]]=None,
            rp_end: Optional[Mapping[str, int]]=None,
            rp_split: Optional[Mapping[str, int]]=None,
            thermal_battery_cfgs: Optional[Mapping[str, Any]]=None,
            pv_sys_cfgs: Optional[Mapping[str, Any]]=None,
            controls_per_hour: int=1,
            inactive_observations: Iterable[str]=[],
            observations_metadata: Optional[Mapping[str, Iterable[float]]]=None,
            periodic_observations_metadata: Optional[Mapping[str, Iterable[float]]]=None,
            periodic_normalization: bool=False,
            render_dir: Optional[str]=None,
            render_ep_freq: int=1,
            render_step_freq: int=1
        ):
        super().__init__(seed=seed, controls_per_hour=controls_per_hour)

        # EnergyPlus thread runner
        ep_kwargs.update({
            'building_idf': os.path.join(base_path, ep_kwargs['building_idf'].lstrip('/')),
            'weather_epw': os.path.join(base_path, ep_kwargs['weather_epw'].lstrip('/'))
        })
        self.ep_service = EnergyPlusService(**ep_kwargs, rp_start=rp_start, rp_end=rp_end)
        assert self.ep_service.timesteps_per_hour >= self.controls_per_hour, \
            f"Number of control actions per hour ({self.controls_per_hour}) is greater than EnergyPlus hourly " + \
            f"simulation steps ({self.ep_service.timesteps_per_hour})"
        assert self.ep_service.timesteps_per_hour % self.controls_per_hour == 0, \
            f"Number of controls per hour ({self.controls_per_hour}) is not a divider of EnergyPlus hourly " + \
            f"simulation steps ({self.ep_service.timesteps_per_hour})"
        self.episode_length = self.ep_service.simulation_length*self.controls_per_hour

        # Calculate the split index
        self.eval_split_t = self._calculate_split_idx(rp_split=rp_split)

        # HVAC and devices
        self.heat_pump = self._load_device(cfgs=heat_pump_cfgs)
        self.thermal_battery = self._load_device(cfgs=thermal_battery_cfgs)
        self.pv_system = self._load_device(cfgs=pv_sys_cfgs)

        # Task variables
        self.thermostat = SimpleThermostat(**thermostat_cfgs.get('attributes', {}),  seed=self._seed, episode_length=self.episode_length, controls_per_hour=self.controls_per_hour)
        self.occupancy = SimpleOccupancy(**occupancy_cfgs.get('attributes', {}),  seed=self._seed, episode_length=self.episode_length, controls_per_hour=self.controls_per_hour)
        self.pricing = Pricing(
            path=os.path.join(base_path, pricing.lstrip('/')), 
            rp_start=self.ep_service.rp_start,
            rp_end=self.ep_service.rp_end,
            freq=self.controls_per_hour
        ) 

        # Observations metadata
        self.observations_metadata = observations_metadata
        self.periodic_observations_metadata = periodic_observations_metadata
        self.periodic_normalization = periodic_normalization

        # Active/Inactive observations
        self.active_observations = active_observations
        self.inactive_observations = inactive_observations

        # Observation/Action Space
        self.observation_space = self.estimate_observation_space()
        self.action_space = self.estimate_action_space()

        # Reward function
        reward_cls = getattr(reward, reward_fn['class'], None)
        assert reward_cls is not None, f"Unknown reward function {reward_cls}."
        reward_attrs = reward_fn.get('attributes', {})
        self.reward_fn: reward.RewardFunction = reward_cls(env_metadata=self.env_metadata, **reward_attrs)

        # Render option
        self.render_dir = render_dir
        self.render_ep_freq = render_ep_freq
        self.render_step_freq = render_step_freq

    @staticmethod
    def from_json(config: Union[str, Mapping[str, Any]], update: Optional[Mapping[str, Any]]=None, init: bool=True) -> Union[Self, Mapping[str, Any]]:
        """
        Load either an instance of `LivingLabEnv` or the initialization `kwargs` from a json configuration file.

        Parameters
        ----------
        :param config: Either the path to the configuration file or the configurations as mapping.
        :type config: Union[str, Mapping[str, Any]]
        :param update: Configurations to update with different values (defaulte is `None`).
        :type update: Optional[Mapping[str, Any]]
        :param init: Whether to returned an initialized environment.
        :type init: bool

        Returns
        ----------
        :return: the corresponding environment instance or the initialization `kwargs`.
        :rtype: Union[LivingLabEnv, Mapping[str, Any]]
        """
        kwargs = {}

        # Load JSON configuration file
        if isinstance(config, str):
            with open(config, 'r') as f:
                config = json.load(f)

        # Update configurations
        if update is not None:
            config.update(**update)

        # Manage EnergyPlus run period
        run_period = config.pop('run_period', {})
        for key, info in run_period.items():
            kwargs.update({f'rp_{key}': {**info}})

        # Manage observations
        observations_metadata = config.pop('observations_metadata')
        for key, metadata in observations_metadata.items():
            active_key = 'active' if metadata.get('active', False) else 'inactive'
            periodic = metadata.get('periodic', False)

            # Active/Inactive
            temp = kwargs.get(f'{active_key}_observations', [])
            kwargs.update({f'{active_key}_observations': temp + [key]})

            # (Non)-Periodic
            info = metadata.get('normalization_metadata', {})
            min_, max_ = info.get('min', None), info.get('max', None)
            assert not ((min_ is None) ^ (max_ is None)), f"Half-defined normalization metadata for {key}: ({min_, max_})."
            if periodic:
                temp = kwargs.get('periodic_observations_metadata', {})
                temp[key] = (min_, max_+1 if max_ is not None else max_)
                kwargs.update({'periodic_observations_metadata': temp})
            else:
                temp = kwargs.get('observations_metadata', {})
                temp[key] = (min_, max_)
                kwargs.update({'observations_metadata': temp})

        # ASSUMPTION: the rest of the configuration matches the class interface
        kwargs.update(**config)

        if init:
            return LivingLabEnv(**kwargs)
        else:
            return kwargs

    @property
    def terminated(self) -> bool:
        """LivingLabEnv termination signal. True when EnergyPlus successfully terminated its simulation."""
        return self.ep_service is not None and self.ep_service.simulation_ended

    @property
    def truncated(self) -> bool:
        """LivingLabEnv truncation signal. True when the training period terminates earlier than the run period."""
        if self._eval_split_t is None:
            return False
        return self.episode_time_step == self._eval_split_t

    @property
    def info(self) -> Dict[str, Any]:
        """Information dictionary returned upon calling `self.step()`."""
        _info = {}
        done = self.terminated or self.truncated

        # Slice
        if done and self.eval_split_t is not None:
            start_t = 0 if self.truncated else self.eval_split_t
            end_t = self.eval_split_t if self.truncated else self.episode_time_step+1
        else:
            start_t, end_t = 0, self.episode_time_step+1

        if done:
            # Reward
            _info['reward'] = {
                'min': self.episode_rewards[start_t:end_t].min().item(),
                'max': self.episode_rewards[start_t:end_t].max().item(),
                'sum': self.episode_rewards[start_t:end_t].sum().item(),
                'mean': self.episode_rewards[start_t:end_t].mean().item(),
            }

            # KPIs
            _info['kpis'] = self.get_kpis()

        return _info

    @property
    def observation_space(self) -> spaces.Box:
        """Gymnasium observation space."""
        return self._observation_space

    @property
    def action_space(self) -> spaces.Box:
        """Gymnasium action space."""
        return self._action_space

    @property
    def ep_service(self) -> Optional[EnergyPlusService]:
        """EnergyPlus backgound thread object."""
        return getattr(self, '_ep_service', None)

    @property
    def eval_split_t(self) -> int:
        """Train/eval split index in EnergyPlus simulation."""
        return self._eval_split_t

    @property
    def observations_metadata(self) -> Mapping[str, Tuple[float]]:
        """Observations min/max values for MinMax normalization."""
        return self._observations_metadata

    @property
    def periodic_observations_metadata(self) -> Mapping[str, Iterable]:
        """Periodic temporal observations min/max values for periodic normalization."""
        return self._periodic_observations_metadata

    @property
    def periodic_normalization(self) -> bool:
        """Flag to enable periodic normalization of temporal values prior to MinMax normalization."""
        return self._periodic_normalization

    @property
    def active_observations(self) -> Iterable[str]:
        """List of observation names returned at each `.reset()` or `.step()` call."""
        return self._active_observations

    @property
    def inactive_observations(self) -> Iterable[str]:
        """List of observation names hidden by `LivingLabEnv`, but possibly used behind the scenes."""
        return self._inactive_observations

    @property
    def observation_low_limit(self) -> Mapping[str, float]:
        """Non-normalized observation space low values."""
        return self._observation_low_limit
    
    @property
    def observation_high_limit(self) -> Mapping[str, float]:
        """Non-normalized observation space high values."""
        return self._observation_high_limit

    @property
    def render_dir(self) -> Optional[str]:
        """Path to the directory for saving rendering figures."""
        return self._render_dir

    @property
    def render_ep_freq(self) -> int:
        """Episode rendering frequency."""
        return self._render_ep_freq

    @property
    def render_step_freq(self) -> int:
        """Rendering frequency as in number of timesteps between two rendering figures."""
        return self._render_step_freq

    @property
    def render_step(self) -> bool:
        """Flag to definde whether to render the environment at the current `self.episode_timestep`."""
        return (
            self._render_dir is not None
            and (self._episode_counter % self._render_ep_freq == self._render_ep_freq - 1) 
            and (self.episode_time_step % self._render_step_freq == 0 or self.terminated)
        )

    @property
    def heat_pump(self) -> devices.SingleSourceHeatPump:
        """Heat Pump device for space conditioning."""
        return self._heat_pump

    @property
    def thermal_battery(self) -> Optional[devices.ThermalBattery]:
        """Thermal Battery device for thermal energy storage."""
        return self._thermal_battery

    @property
    def pv_system(self) -> Optional[devices.PVLibSystem]:
        """Photovoltaic System."""
        return self._pv_system

    @property
    def energy_from_heat_pump(self) -> np.ndarray:
        """Electricity consumed by the heat pump [kWh]."""
        return self.heat_pump.electricity_consumption

    @property
    def thermal_battery_soc(self) -> np.ndarray:
        """`self.thermal_battery` State of Charge (0.0 if None) [%]."""
        return np.zeros(self.episode_length, dtype=np.float32) if self.thermal_battery is None else self.thermal_battery.soc

    @property
    def energy_from_battery(self) -> np.ndarray:
        """Thermal energy drawn/generated by `self.thermal_battery` (0.0 if None) [kWh]."""
        return np.zeros(self.episode_length, dtype=np.float32) if self.thermal_battery is None else self.thermal_battery.energy_balance

    @property
    def battery_electrical_energy(self) -> np.ndarray:
        """Equivalent electrical energy consumed/saved by `self.thermal_battery` (0.0 if None) [kWh]."""
        return np.zeros(self.episode_length, dtype=np.float32) if self.thermal_battery is None else self.thermal_battery.equivalent_electrical_energy

    @property
    def solar_generation(self) -> np.ndarray:
        """Amount of electrical energy generated by the PV system (0.0 if None) [kWh]."""
        return np.zeros(self.episode_length, dtype=np.float32) if self.pv_system is None else self.pv_system.solar_generation

    @property
    def thermostat(self) -> SimpleThermostat:
        """Thermostat for user-defined comfort temperature setpoint."""
        return self._thermostat

    @property
    def occupancy(self) -> SimpleOccupancy:
        """Daily building's occupancy schedule."""
        return self._occupancy

    @property
    def latest_obs(self) -> Mapping[str, float]:
        """Latest named observations returned by `LivingLabEnv`."""
        return self._latest_obs

    @property
    def env_metadata(self) -> Mapping[str, Any]:
        """`LivingLabEnv`static information."""
        rp_start, rp_end = self.ep_service.run_period

        return {
            'run_period_start': rp_start,
            'run_period_end': rp_end,
            'active_observations': self._active_observations,
            'episode_length': self.episode_length,
            'eval_split_t': self._eval_split_t,
            'thermostat': self.thermostat.get_metadata(),
            'heat_pump': self.heat_pump.get_metadata(),
            'pv_system': (
                {} if self.pv_system is None
                else self.pv_system.get_metadata()
            ),
            'thermal_battery': (
                {} if self.thermal_battery is None
                else self.thermal_battery.get_metadata()
            ),
            'electricity_pricing': {
                'min': self.pricing.electricity_pricing.min(),
                'max': self.pricing.electricity_pricing.max()
            }
        }

    @property
    def episode_rewards(self) -> np.ndarray:
        """List of rewards achieved within an episode."""
        return self._episode_rewards

    @property
    def thermal_demand(self) -> np.ndarray:
        """Episodic thermal demand generated by controlling the Heat Pump [kWh]."""
        return self._thermal_demand

    @property
    def indoor_dry_bulb_temperature(self) -> np.ndarray:
        """Episodic indoor dry-bulb temperature evoultion [°C]."""
        return self._indoor_dry_bulb_temperature

    @property
    def outdoor_dry_bulb_temperature(self) -> np.ndarray:
        """Episodic indoor dry-bulb temperature evoultion [°C]."""
        return self._outdoor_dry_bulb_temperature

    @property
    def net_electricity_consumption(self) -> np.ndarray:
        """Total electricity imported from the grid at each `self.episode_time_step` [kWh]."""
        return self._net_electricity_consumption

    @property
    def net_electricity_consumption_cost(self) -> np.ndarray:
        """Total cost of the electricity imported from the grid at each `self.episode_time_step` [€/kWh]."""
        return self._net_electricity_consumption_cost

    @observation_space.setter
    def observation_space(self, space: spaces.Box):
        self._observation_space = space

    @action_space.setter
    def action_space(self, space: spaces.Box):
        self._action_space = space

    @ep_service.setter
    def ep_service(self, obj: EnergyPlusService):
        assert self.ep_service is None, "EnergyPlus runner already assigned."
        self._ep_service = obj

    @eval_split_t.setter
    def eval_split_t(self, t: Optional[int]):
        assert t is None or 0 < t < self.episode_length, f"Invalid eval split time step. Must be in (0, {self.episode_length})."
        self._eval_split_t = t

    @observations_metadata.setter
    def observations_metadata(self, metadata: Mapping[str, Any]):
        self._observations_metadata = metadata

    @periodic_observations_metadata.setter
    def periodic_observations_metadata(self, metadata: Mapping[str, Optional[Iterable[Union[int, float]]]]):
        if metadata is None:
            metadata = {
                'minute': range(1, 61),
                'hour': range(1, 25), 
                'month': range(1, 13), 
                'day_of_week': range(1, 8), 
                'day_of_month': range(1, 32), 
                'day_of_year': range(1, 366)
            }
    
        self._periodic_observations_metadata = {}
        for k, v in metadata.items():
            self._periodic_observations_metadata[k] = v if isinstance(v, range) else range(min(v), max(v))

    @periodic_normalization.setter
    def periodic_normalization(self, flag: bool):
        self._periodic_normalization = flag

    @active_observations.setter
    def active_observations(self, obs_list: Iterable[str]):
        assert len(obs_list) > 0, f'Provided empty list of observations.'
        self._active_observations = obs_list
        if hasattr(self, '_inactive_observations'):
            assert len(set(self._active_observations).intersection(self._inactive_observations)) == 0, \
                f'Found matching keys in both active and inactive observations: {self._active_observations.intersection(self._inactive_observations)}'

    @inactive_observations.setter
    def inactive_observations(self, obs_list: Iterable[str]):
        self._inactive_observations = obs_list
        if hasattr(self, '_active_observations'):
            assert len(set(self._active_observations).intersection(self._inactive_observations)) == 0, \
                f'Found matching keys in both active and inactive observations: {self._active_observations.intersection(self._inactive_observations)}'

    @render_dir.setter
    def render_dir(self, path: Optional[float]):
        if path is not None:
            os.makedirs(path, exist_ok=True)
        self._render_dir = path

    @render_ep_freq.setter
    def render_ep_freq(self, episodes: int):
        self._render_ep_freq = episodes

    @render_step_freq.setter
    def render_step_freq(self, steps: int):
        assert 0 < steps < self.episode_length, f'Invalid rendering frequency.'
        self._render_step_freq = steps

    @heat_pump.setter
    def heat_pump(self, device: devices.SingleSourceHeatPump):
        assert isinstance(device, devices.SingleSourceHeatPump), f"Invalid Heat Pump assignment. Found {type(device)}."
        if device.water_loop is not None:
            device.water_loop.ka_params = self.ep_service.extract_kasuda_parameters()
        self._heat_pump = device

    @thermal_battery.setter
    def thermal_battery(self, device: devices.ThermalBattery):
        assert device is None or isinstance(device, devices.ThermalBattery), f"Invalid Thermal Battery assignment. Found {type(device)}."
        self._thermal_battery = device

    @pv_system.setter
    def pv_system(self, sys: devices.PVLibSystem):
        assert sys is None or isinstance(sys, devices.PVLibSystem), f"Invalid Photovoltaic System assignment. Found {type(sys)}."
        self._pv_system = sys

    @thermostat.setter
    def thermostat(self, component: SimpleThermostat):
        assert isinstance(component, SimpleThermostat), f"Invalid thermostat assignment. Found {type(component)}."
        self._thermostat = component

    @occupancy.setter
    def occupancy(self, component: SimpleOccupancy):
        assert isinstance(component, SimpleOccupancy), f"Invalid occupancy assignment. Found {type(component)}."
        self._occupancy = component

    def reset(self, seed: Optional[int]=None, options: Optional[Mapping[str, Any]]=None):
        gym.Env.reset(self, seed=seed)
        Environment.reset(self)

        # Check options
        if options is None:
            options = {}

        # Update seed
        if seed is not None:
            self.seed = seed

        # Set EnergyPlus noise generator
        self.ep_service.rng = self.np_random

        # Reset devices
        self.heat_pump.reset()
        if self.pv_system is not None:
            self.pv_system.reset()
        if self.thermal_battery is not None:
            self.thermal_battery.reset()

        # Reset task variables
        self.thermostat.reset()
        self.occupancy.reset()

        # Reset internal simulation variables
        self._episode_rewards = np.zeros(self.episode_length, dtype=np.float32)
        self._thermal_demand = np.zeros(self.episode_length, dtype=np.float32)
        self._indoor_dry_bulb_temperature = np.zeros(self.episode_length, dtype=np.float32)
        self._outdoor_dry_bulb_temperature = np.zeros(self.episode_length, dtype=np.float32)
        self._net_electricity_consumption = np.zeros(self.episode_length, dtype=np.float32)
        self._net_electricity_consumption_cost = np.zeros(self.episode_length, dtype=np.float32)

        # Stop any lingering backround process
        if self.ep_service is not None:
            self.ep_service.stop()

        # Start a new EnergyPlus simulation
        self.ep_service.start()

        self._latest_obs = self.observations(include_all=True, periodic_normalization=False, names=True)
        return self.observations(raw_obs=self._latest_obs), {}

    def step(self, action: np.ndarray):
        """
        Run the environment's dynamics at the current `time_step`:
        1. apply `actions` to the controlled devices;
        2. update the building's dynamics to update the internal temperature;
        3. update internal variables to measure the effect of actions.

        Parameters
        ----------
        :param actions: Actions to apply to the devices.
        :type actions: Union[np.ndarray, List[float]]

        Returns
        ----------
        :return: a tuple containing next state observations, reward, termination signal and an info dictionary.
        :rtype: Tuple[np.ndarray, float, bool, bool, Mapping[str, Any]]
        """
        assert len(action) == self.action_space.low.shape[0], \
            f"Input action deos not match the environment's action space. Input: {len(action)} != Required: {self.action_space.low.shape[0]}" 
        if isinstance (action, np.ndarray):
            action = action.tolist()

        # Update the energy model w.r.t. actions
        self.update_energy_model(actions=action)

        sub_obs = []
        for _ in range(self.ep_service.timesteps_per_hour // self.controls_per_hour):
            # Send the generated thermal demand to EnergyPlus
            demand = self._thermal_demand[self.episode_time_step] * self.controls_per_hour * 1000 # -> from kWh to W
            self.ep_service.action_queue.put(demand if self.heat_pump.mode == 'heating' else -demand)
            # Retrieve new state from EnergyPlus
            sub_obs.append(self.observations(include_all=True, periodic_normalization=False, names=True, past=False))

        # Take the last sub-hour simulation step observation
        self._latest_obs = {k: sub_obs[-1][k] for k in sub_obs[0].keys()}

        # Compute reward
        reward = self.reward_fn.calculate(observations=self._latest_obs) / self.controls_per_hour
        self._episode_rewards[self.episode_time_step] = reward

        # Update internal variables
        self._indoor_dry_bulb_temperature[self.episode_time_step] = self._latest_obs['indoor_dry_bulb_temperature']
        self._outdoor_dry_bulb_temperature[self.episode_time_step] = self._latest_obs['outdoor_dry_bulb_temperature']

        # Advance to the next timestep
        self._next_time_step()

        # Render the environment
        if self.render_step:
            self.render()

        # Stop the EnergyPlus simulation
        if self.terminated:
            self.ep_service.stop()

        return self.observations(raw_obs=self._latest_obs), reward, self.terminated, self.truncated, self.info

    def evaluate(
            self, 
            policy: Any, 
            names: bool=False, 
            extract_fn: Optional[Callable]=None, 
            **kwargs: Mapping[str, Any]
        ) -> Dict[str, Any]:
        """
        Rollout an evaluation episode given a `policy`.

        Parameters
        ----------
        :param policy: Policy to evaluate
        :type policy: stable_baelines3.common.base_class.BaseAlgorithm
        :param names: Flag for passing named observations to the policy.
        :type names: bool
        :param extract_fn: Function to extract the action signal.
        :type extract_fn: Optional[Callable]
        :param kwargs: Keyword arguments to pass to `policy.predict()`
        :type kwargs: Mapping[str, Any]

        Returns
        ----------
        :return: `self.info` dictionary with evaluation results.
        :rtype: Dict[str, Any]

        NOTE
        ----------
        The `policy` has to have a method `.predict()` that given an observation returns the corresponding action.
        """
        assert hasattr(policy, 'predict'), "Policy has no `.predict()` method."
        if extract_fn is None:
            extract_fn = lambda x: x # Identity

        # Loop through the environment
        obs, _ = self.reset()
        terminated = False
        while not terminated:
            action = policy.predict(
                (obs if not names else self._latest_obs), 
                **kwargs
            )
            action = extract_fn(action)
            obs, _, terminated, _, info = self.step(action)

        return info

    def render(self):
        # Figure window
        min_t = max(0, self.episode_time_step - self.render_step_freq)
        max_t = min(self.episode_length, self.episode_time_step)
        window = max_t - min_t

        # Indoor State
        if isinstance(self.heat_pump, devices.MultiSourceHeatPump):
            fig1 = plt.figure(figsize=[10,13])
            gs = gridspec.GridSpec(3, 1, height_ratios=[2, 2, 1])

            # Indoor dry-bulb temperature and setpoint
            ax = fig1.add_subplot(gs[0])
            UtilsFunctions.render_indoor_state(
                ax=ax, 
                indoor_dry_bulb_temperature=self._indoor_dry_bulb_temperature[min_t:self.episode_time_step], 
                indoor_temperature_setpoint=self.thermostat.schedule[min_t:max_t], 
                comfort_band=np.array([self.thermostat.comfort_band]*window, dtype=np.float32), 
                occupant_count=self.occupancy.schedule[min_t:self.episode_time_step],
                time_steps=window
            )
                    
            # Thermal demand and Battery energy balance
            bx = fig1.add_subplot(gs[1])
            UtilsFunctions.render_device_control(
                ax=bx,
                thermal_demand=self._thermal_demand[min_t:self.episode_time_step],
                energy_from_battery=self.energy_from_battery[min_t:self.episode_time_step],
                time_steps=window
            )


            # MSHP source history
            cx = fig1.add_subplot(gs[2])
            UtilsFunctions.render_mshp_control(
                ax=cx,
                mshp_signal=self.heat_pump.source_history[min_t:self.episode_time_step],
                time_steps=window
            )
        else:
            fig1 = plt.figure(figsize=[10, 10])

            # Indoor dry-bulb temperature and setpoint
            ax = fig1.add_subplot(2,1,1)
            UtilsFunctions.render_indoor_state(
                ax=ax, 
                indoor_dry_bulb_temperature=self._indoor_dry_bulb_temperature[min_t:self.episode_time_step], 
                indoor_temperature_setpoint=self.thermostat.schedule[min_t:max_t], 
                comfort_band=np.array([self.thermostat.comfort_band]*window, dtype=np.float32), 
                occupant_count=self.occupancy.schedule[min_t:self.episode_time_step],
                time_steps=window
            )
            
            # Thermal demand and Battery energy balance
            bx = fig1.add_subplot(2,1,2)
            UtilsFunctions.render_device_control(
                ax=bx,
                thermal_demand=self._thermal_demand[min_t:self.episode_time_step],
                energy_from_battery=self.energy_from_battery[min_t:self.episode_time_step],
                time_steps=window
            )

        # Save the figure
        dir = os.path.join(self._render_dir, f'ep{self._episode_counter:04}', 'indoor_state')
        os.makedirs(dir, exist_ok=True)
        fig1.savefig(os.path.join(dir, f'step{self.episode_time_step:03}.png'), format='png')
        plt.close(fig=fig1)

        fig2 = plt.figure(figsize=[10,5])
        UtilsFunctions.render_battery_control(
            ax=fig2.gca(),
            energy_from_battery=self.energy_from_battery[min_t:self.episode_time_step],
            electricity_pricing=self.pricing.electricity_pricing[min_t:max_t],
            time_steps=window
        )

        # Save the figure
        dir = os.path.join(self._render_dir, f'ep{self._episode_counter:04}', 'battery_usage')
        os.makedirs(dir, exist_ok=True)
        fig2.savefig(os.path.join(dir, f'step{self.episode_time_step:03}.png'), format='png')
        plt.close(fig=fig2)


    def close(self):
        if self.ep_service is not None:
            self.ep_service.stop()

    def observations(
            self,
            raw_obs: Mapping[str, float]=None, 
            include_all: bool=False,
            normalize: bool=False,
            periodic_normalization: Optional[bool]=None,
            past: bool=True,
            names: bool=False
        ) -> Union[np.ndarray, Mapping[str, int|float]]:
        """
        Return observations.

        Parameters
        ----------
        :param raw_obs: Raw named observations to process (if `None`, retrieve from the synchronization queue).
        :type raw_obs: Mapping[str, float]
        :param include_all: Whether to include all observations in `self.observation_names`.
        :type include_all: bool
        :param normalize: Whether to normalize observations in [0,1] with min-max.
        :type normalize: bool
        :param periodic_normalization: Whether to normalize periodic temporal variables.
        :type periodic_normalization: bool
        :param names: Whether to return a dictionary with observation names.
        :type names: bool

        Returns
        ----------
        :return: the current observation vector.
        :rtype: Union[np.ndarray, Mapping[str, int|float]]
        """
        observations = {}
        if periodic_normalization is None:
            periodic_normalization = self.periodic_normalization

        # Retrieve raw observations from the synchronization queue
        if raw_obs is None:
            raw_obs = self.ep_service.obs_queue.get()
            assert raw_obs is not None, "None observations in the synchronization queue."

        # Update internal simulation variables
        past_t = max(0, self.episode_time_step-1) if past else self.episode_time_step
        raw_obs.update({
            'occupant_count': self.occupancy.occupant_count,
            'indoor_dry_bulb_temperature_setpoint': self.thermostat.indoor_dry_bulb_temperature_setpoint,
            'comfort_band': self.thermostat.comfort_band,
            'underground_temperature': self.heat_pump.get_borehole_temperature(doy=raw_obs['day_of_year'], t=past_t),
            'cop_air': self.heat_pump.get_cop(source_temperature=raw_obs['outdoor_dry_bulb_temperature']),
            'cop_water': (
                self.heat_pump.get_cop(source_temperature=self.heat_pump.get_borehole_temperature(doy=raw_obs['day_of_year'], t=past_t))
                if self.heat_pump.water_loop is not None else 0.0
            ),
            'electricity_pricing': self.pricing.electricity_pricing[self.episode_time_step],
            'thermal_demand': self._thermal_demand[past_t],
            'active_source': max(self.heat_pump.source_history[past_t], 0),
            'thermal_battery_soc': self.thermal_battery_soc[past_t],
            'energy_from_heat_pump': self.energy_from_heat_pump[past_t],
            'energy_from_battery': self.energy_from_battery[past_t],
            'battery_electrical_energy': self.battery_electrical_energy[past_t],
            'net_electricity_consumption': self._net_electricity_consumption[past_t],
            'net_electricity_consumption_cost': self._net_electricity_consumption_cost[past_t]
        })

        # Periodic normalization
        if periodic_normalization:
            pn = PeriodicNormalization(x_max=0)
            periodic_observations = self.periodic_observations_metadata
            for k, v in raw_obs.items():
                if include_all or k in self._active_observations: # <- Filter active observations
                    if k in periodic_observations:
                        pn.x_max = max(periodic_observations[k])
                        sin_x, cos_x = (pn * v).astype(dtype=np.float32)
                        observations[f'{k}_sin'] = sin_x
                        observations[f'{k}_cos'] = cos_x
                    else:
                        observations[k] = v
        else:
            # Filter active observations
            observations = dict(**raw_obs) if include_all else {k: v for k, v in raw_obs.items() if k in self._active_observations}

        # MinMax normalization within [0,1]
        if normalize:
            nm = Normalize(0.0, 1.0)
            for k,v in observations.items():
                nm.x_min = self._observation_low_limit[k]
                nm.x_max = self._observation_high_limit[k]
                observations[k] = nm * v

        # Return dictionary with observation names
        if names:
            return observations
        
        return np.array(list(observations.values()), dtype=np.float32)


    def estimate_observation_space(self, normalize: bool=False, periodic_normalization: Optional[bool]=None) -> spaces.Box:
        """
        Estimate observation space limits for each variable from simulation data.

        Parameters
        ----------
        :param periodic_normalization: whether to normalize periodic temporal variables
        :type periodic_normalization: bool

        Returns
        ----------
        :return: the estimated observation space limits
        :rtype: Tuple[Mapping[str, float], Mapping[str, float]]
        """
        if periodic_normalization is None:
            periodic_normalization = self.periodic_normalization

        # Get observations space limits
        self._observation_low_limit, self._observation_high_limit = self.estimate_observation_space_limits(periodic_normalization=periodic_normalization)
        if normalize:
            low = [0.0] * len(self._observation_low_limit)
            high = [1.0] * len(self._observation_high_limit)
        else:
            low, high = list(self._observation_low_limit.values()), list(self._observation_high_limit.values())

        return spaces.Box(low=np.array(low, dtype=np.float32), high=np.array(high, dtype=np.float32), dtype=np.float32)

    def estimate_action_space(self) -> spaces.Box:
        """
        Estimate action space from devices' specifications.

        Returns
        ----------
        :return: the estimated action space
        :rtype: gym.spaces.Box
        """
        # Heat Pump control
        if isinstance(self.heat_pump, devices.MultiSourceHeatPump):
            low, high = [0.0, 0.0], [1.0, 1.0]
        else:
            low, high = [0.0], [1.0]

        # Thermal Battery control
        if self.thermal_battery is not None:
            low.append(-1.0)
            high.append(1.0)
        
        return spaces.Box(low=np.array(low, dtype=np.float32), high=np.array(high, dtype=np.float32), dtype=np.float32)

    def estimate_observation_space_limits(self, periodic_normalization: Optional[bool]=None) -> Tuple[Mapping[str, float], Mapping[str, float]]:
        """
        Estimate observation space limits for each variable from simulation data.

        Parameters
        ----------
        :param periodic_normalization: whether to normalize periodic temporal variables
        :type periodic_normalization: bool

        Returns
        ----------
        :return: the estimated observation space limits
        :rtype: Tuple[Mapping[str, float], Mapping[str, float]]
        """
        if periodic_normalization is None:
            periodic_normalization = self.periodic_normalization

        # Run an EP simulation for computing space limits
        self.ep_service.start()
        while not self.terminated:
            self.ep_service.obs_queue.get()
            self.ep_service.action_queue.put(0.0)
        self.ep_service.stop()

        low, high = {}, {}
        for key in self._active_observations:

            # Periodic observation
            if key in self._periodic_observations_metadata.keys():
                period = self._periodic_observations_metadata[key]
                if periodic_normalization:
                    pn = PeriodicNormalization(max(period))
                    x_sin, x_cos = pn * np.array(period, dtype=np.float32)
                    low[f'{key}_sin'], high[f'{key}_sin'] = x_sin.min(), x_sin.max()
                    low[f'{key}_cos'], high[f'{key}_cos'] = x_cos.min(), x_cos.max()
                else:
                    low[key] = min(period)
                    high[key] = max(period)

            # Non-periodic observation
            elif key in self._observations_metadata.keys():
                min_, max_ = self._observations_metadata[key]
                assert not ((min_ is None) ^ (max_ is None)), f"Half-defined normalization metadata for {key}: ({min_, max_})."

                # Default boundaries
                if min_ == max_ == None:
                    if key == 'indoor_dry_bulb_temperature':
                        low[key] = self.ep_service.indoor_dry_bulb_temperature.min()
                        high[key] = self.ep_service.indoor_dry_bulb_temperature.max()
                    
                    elif key == 'indoor_relative_humidity':
                        low[key] = self.ep_service.indoor_relative_humidity.min()
                        high[key] = self.ep_service.indoor_relative_humidity.max()

                    elif key == 'outdoor_dry_bulb_temperature':
                        low[key] = self.ep_service.outdoor_dry_bulb_temperature.min()
                        high[key] = self.ep_service.outdoor_dry_bulb_temperature.max()

                    elif key == 'outdoor_relative_humidity':
                        low[key] = self.ep_service.outdoor_relative_humidity.min()
                        high[key] = self.ep_service.outdoor_relative_humidity.max()

                    elif key == 'wind_speed':
                        low[key] = self.ep_service.wind_speed.min()
                        high[key] = self.ep_service.wind_speed.max()

                    elif key == 'direct_normal_irradiance':
                        low[key] = self.ep_service.dni.min()
                        high[key] = self.ep_service.dni.max()

                    elif key == 'diffuse_horizontal_irradiance':
                        low[key] = self.ep_service.dhi.min()
                        high[key] = self.ep_service.dhi.max()

                    elif key == 'global_horizontal_irradiance':
                        low[key] = self.ep_service.ghi.min()
                        high[key] = self.ep_service.ghi.max()

                    elif key == 'thermal_demand':
                        if isinstance(self.heat_pump, devices.MultiSourceHeatPump):
                            water_min_temp, water_max_temp = self.heat_pump.water_loop.temperature_bounds(
                                p_nom=self._heat_pump.nominal_power,
                                t_target=self._heat_pump.target_temperature,
                                eta=self._heat_pump.efficiency,
                                mode=self._heat_pump.efficiency
                            )
                            air_min_temp = self.ep_service.outdoor_dry_bulb_temperature.min()
                            air_max_temp = self.ep_service.outdoor_dry_bulb_temperature.max()

                            air_cop_range = self.heat_pump.get_cop(source_temperature=[air_min_temp, air_max_temp])
                            water_cop_range = self.heat_pump.get_cop(source_temperature=[water_min_temp, water_max_temp])
                            max_cop = max(air_cop_range.max(), water_cop_range.max())
                        elif self.heat_pump.source == 'water':
                            t_min, t_max = self.heat_pump.water_loop.temperature_bounds(
                                p_nom=self._heat_pump.nominal_power,
                                t_target=self._heat_pump.target_temperature,
                                eta=self._heat_pump.efficiency,
                                mode=self._heat_pump.efficiency
                            )
                            cop_range = self.heat_pump.get_cop(source_temperature=[t_min, t_max])
                            max_cop = cop_range.max().item()
                        else:
                            t_min = self.ep_service.outdoor_dry_bulb_temperature.min()
                            t_max = self.ep_service.outdoor_dry_bulb_temperature.max()
                            cop_range = self.heat_pump.get_cop(source_temperature=[t_min, t_max])
                            max_cop = cop_range.max().item()

                        low[key] = 0.0
                        high[key] = self.heat_pump.nominal_power*self.wh_conversion_ratio*max_cop

                    elif key == 'active_source':
                        low[key] = 0.0
                        high[key] = 1.0

                    elif key == 'underground_temperature':
                        if self.heat_pump.water_loop is not None:
                            t_min, t_max = self.heat_pump.water_loop.temperature_bounds(
                                p_nom=self._heat_pump.nominal_power,
                                t_target=self._heat_pump.target_temperature,
                                eta=self._heat_pump.efficiency,
                                mode=self._heat_pump.efficiency
                            )
                            low[key] = t_min
                            high[key] = t_max
                        else:
                            low[key] = 0.0
                            high[key] = 1e-6

                    elif key == 'energy_from_heat_pump':
                        low[key] = 0.0
                        high[key] = self.heat_pump.nominal_power

                    elif key == 'energy_from_battery':
                        assert self.thermal_battery is not None, "`energy_from_battery` is active, but no battery device has been defined."
                        low[key] = -self.thermal_battery.capacity
                        high[key] = self.thermal_battery.capacity

                    elif key == 'battery_electrical_energy':
                        assert self.thermal_battery is not None, "`battery_electrical_energy` is active, but no battery device has been defined."
                        low[key] = -self.thermal_battery.capacity
                        high[key] = self.thermal_battery.capacity

                    elif key == 'thermal_battery_soc':
                        assert self.thermal_battery is not None, "`thermal_battery_soc` is active, but no battery device has been defined."
                        low[key] = 0.0
                        high[key] = 1.0

                    elif key == 'occupant_count':
                        if self.occupancy is not None:
                            low[key] = self.occupancy.schedule.min().item()
                            high[key] = self.occupancy.schedule.max().item()
                        else:
                            low[key] = 0.0
                            high[key] = 1e-6

                    elif key == 'indoor_dry_bulb_temperature_setpoint':
                        low[key] = self.thermostat.schedule.min().item()
                        high[key] = self.thermostat.schedule.max().item()

                    elif key == 'comfort_band':
                        low[key] = 0.0
                        high[key] = self.thermostat.comfort_band

                    elif key == 'electricity_pricing':
                        low[key] = self.pricing.electricity_pricing.min().item()
                        high[key] = self.pricing.electricity_pricing.max().item()

                    elif key == 'net_electricity_consumption':
                        low[key] = 0.0
                        high[key] = self.heat_pump.nominal_power

                    elif key == 'net_electricity_consumption_cost':
                        low[key] = 0.0
                        high[key] = self.heat_pump.nominal_power * self.pricing.electricity_pricing.max().item()

                # Provided boundaries
                else:
                    low[key], high[key] = min_, max_                    

            else:
                raise RuntimeError(f"Unknown observation `{key}`.")

        return low, high

    def update_energy_model(self, actions: List[float]):
        """
        Apply actions to the environment and simulate their impact by:
        - updating cooling/heating demand for the next time step;
        - charging/discharging the thermal battery.
    
        The order of execution depends on the polarity of the thermal battery action:
        - when discarching, `thermal_battery` is executed first;
        - when charging, `heat_pump` is executed first.
    
        This ensures that the discharged energy from the thermal battery is considered when allocating
        electricity for the heat pump to meet the LivingLab demand.
    
        Parameters
        ----------
        :param actions: List of actions to apply.
        :type actions: List[float]
        """
        # Parse actions
        if isinstance(self.heat_pump, devices.MultiSourceHeatPump):
            if self.thermal_battery is not None:
                heat_pump_action, source_action, thermal_battery_action = actions
            else:
                heat_pump_action, source_action = actions
                thermal_battery_action = None
        else:
            if self.thermal_battery is not None:
                heat_pump_action, thermal_battery_action = actions
            else:
                heat_pump_action = actions[0]
                thermal_battery_action = None

        # Change heat pump active source
        if isinstance(self.heat_pump, devices.MultiSourceHeatPump):
            self.heat_pump.active_source = 'air' if source_action >= 0.5 else 'water'

        # Default action priority
        action_dict: Mapping[str, Tuple[Callable, Any]] = {
            'cooling_demand': (self.update_thermal_demand, (heat_pump_action,)),
            'heat_pump': (self.update_energy_from_heat_pump, ()),
        }
        if thermal_battery_action is not None:
            action_dict.update({
                'thermal_battery': (self.update_thermal_battery, (thermal_battery_action,))
            })
        if self.heat_pump.water_loop is not None:
            action_dict.update({
                'water_loop': (self.update_water_loop, ())
            })
        priority_list = list(action_dict.keys())
    
        # Check priority of `thermal_battery_action`
        if thermal_battery_action is not None and thermal_battery_action < 0.0:
            heat_pump_idx = priority_list.index('heat_pump')
            thermal_battery_idx = priority_list.index('thermal_battery')
            priority_list[heat_pump_idx] = 'thermal_battery'
            priority_list[thermal_battery_idx] = 'heat_pump'
    
        # Apply actions according to the priority
        for key in priority_list:
            func, args = action_dict[key]
            func(*args)

        # Update system's consumption metrics
        self.update_system_consumption()      

    def update_thermal_demand(self, heat_pump_action: float):
        """
        Update the space cooling demand for both the current `time_step`.

        Parameters
        ----------
        :param heat_pump_action: fraction of the Heat Pump `nominal_power` made available for space cooling.
        :type heat_pump_action: float
        """
        # Calculate cooling demand according to the heat pump action
        output_power = heat_pump_action * self.heat_pump.nominal_power * self.wh_conversion_ratio
        self._thermal_demand[self.episode_time_step] = self.heat_pump.get_max_output_power(
            doy=self._latest_obs['day_of_year'],
            outdoor_dry_bulb_temperature=self._latest_obs['outdoor_dry_bulb_temperature'],
            underground_temperature=self._latest_obs['underground_temperature'],
            max_electric_power=output_power
        )

    def update_energy_from_heat_pump(self):
        """
        Update Heat Pump electricity consumption given the current `time_step` cooling demand.
        """
        # Retreive current observations
        demand = self._thermal_demand[self.episode_time_step]
        air_temperature = self._latest_obs['outdoor_dry_bulb_temperature']
        underground_temperature = self._latest_obs['underground_temperature']
        doy=self._latest_obs['day_of_year']
        thermal_battery_output = abs(min(self.energy_from_battery[self.episode_time_step], 0.0))

        # Maximum possible heat pump output
        max_hp_output = self.heat_pump.get_max_output_power(
            doy=doy,
            outdoor_dry_bulb_temperature=air_temperature,
            underground_temperature=underground_temperature,
            max_electric_power=None
        )        
        assert demand <= max_hp_output, f'[STEP:{self.episode_time_step}] Thermal demand exceeds Heat Pump maximum output ' + \
            f'(demand={demand} > max_output={max_hp_output})'

        # Actual Heat Pump output and consumption
        heat_pump_output = min(demand - thermal_battery_output, max_hp_output)
        electricity_consumption = self.heat_pump.get_input_power(
            output_power=heat_pump_output, 
            doy=doy, 
            outdoor_dry_bulb_temperature=air_temperature,
            underground_temperature=underground_temperature
        )
        assert electricity_consumption >= 0.0 or abs(electricity_consumption) < 1e-4, f'[STEP: {self.episode_time_step}] Negative electricity consumption for cooling demand. Found {electricity_consumption}'

        # Update
        self.heat_pump.update_electricity_consumption(electricity_consumption)
        self.net_electricity_consumption[self.episode_time_step] += self.energy_from_heat_pump[self.episode_time_step]

    def update_thermal_battery(self, thermal_battery_action: float):
        """
        Charge/Discharge the Thermal Battery for the current `time_step`.

        Parameters
        ----------
        :param thermal_battery_action: fraction of the Thermal Battery `capacity` to charge\discharge.
        :type thermal_battery_action: float
        """
        energy = thermal_battery_action * self.thermal_battery.capacity * self.wh_conversion_ratio
        temperature = self._latest_obs['outdoor_dry_bulb_temperature']
        underground_temperature = self._latest_obs['underground_temperature']
        doy=self._latest_obs['day_of_year']

        # Charge the Thermal Battery via the Heat Pump
        if energy > 0.0:
            max_hp_output = self.heat_pump.get_max_output_power(
                doy=doy, 
                outdoor_dry_bulb_temperature=temperature,
                underground_temperature=underground_temperature,
                max_electric_power=None
            )
            energy = min(energy, max_hp_output)

        # Supply the cooling demand via the Thermal Battery first
        else:
            demand = self._thermal_demand[self.episode_time_step]
            energy = max(energy, -demand)

        # Update the battery status
        self.thermal_battery.charge(energy)

        # Compute the required electricity to charge the battery
        # charged_energy = max(self.energy_from_battery[self.episode_time_step], 0.0)
        charged_energy = self.energy_from_battery[self.episode_time_step]
        electricity_consumption = self.heat_pump.get_input_power(
            output_power=charged_energy, 
            doy=doy, 
            outdoor_dry_bulb_temperature=temperature,
            underground_temperature=underground_temperature
        )
        self.thermal_battery.equivalent_electrical_energy[self.episode_time_step] = electricity_consumption
        self.net_electricity_consumption[self.episode_time_step] += max(electricity_consumption, 0.0)

    def update_water_loop(self):
        """Exchange the total thermal load generated by `self.heat_pump` with the underground water loop."""
        source = getattr(self._heat_pump, '_active_source', self.heat_pump.source)
        assert source is not None, f"Empty Water-to-Air heat pump source value."
    
        # Get the toal thermal load
        if source == 'water':
            total_thermal_load = self.thermal_demand[self.episode_time_step] + self.energy_from_battery[self.episode_time_step]
        else:
            total_thermal_load = 0.0

        # Exhange the total thermal load with the underground loop
        self.heat_pump.water_loop.exchange(
            doy=self._latest_obs['day_of_year'],
            output_power=(total_thermal_load if self.heat_pump.mode == 'cooling' else -total_thermal_load),
            cop=self.heat_pump.get_cop(source_temperature=self._latest_obs['underground_temperature'])
        )

    def update_system_consumption(self):
        """Compute the overall system's consumption metrics after updating the energy model."""
        # Subtract PV generation from total consumption
        if self._pv_system is not None:
               self._net_electricity_consumption[self.episode_time_step] = max(
                   0.0,
                   self._net_electricity_consumption[self.episode_time_step] - self.pv_system.get_solar_generation(
                        hour=self._latest_obs['hour'],
                        dom=self._latest_obs['day_of_month'],
                        month=self._latest_obs['month'],
                        year=self._latest_obs['year'],
                        dni=self._latest_obs['direct_normal_irradiance'],
                        dhi=self._latest_obs['diffuse_horizontal_irradiance'],
                        ghi=self._latest_obs['global_horizontal_irradiance'],
                        outdoor_dry_bulb_temperature=self._latest_obs['outdoor_dry_bulb_temperature'],
                        wind_speed=self._latest_obs['wind_speed'],
                        latitude=self.ep_service.latitude,
                        longitude=self.ep_service.longitude
                    )
                )

        # Compute electricity consumption costs
        self._net_electricity_consumption_cost[self.episode_time_step] = (
            self._net_electricity_consumption[self.episode_time_step]*self.pricing.electricity_pricing[self.episode_time_step]
        )

    def get_kpis(self) -> Dict[str, float]:
        """
        Get the Key Performance Indicator values at a given `time_step`
        (using the running `Environment.episode_time_step` if `None` is given).

        Parameters
        ----------
        :param time_step: Maximum time step to retreive values for KPIs calculation.
        :type time_step: Optional[int]

        Returns
        ----------
        :return: a dictionary `{kpi: value}`
        :rtype: Dict[str, float]
        """
        kpis = {}

        # Slice
        done = self.terminated or self.truncated
        if done and self.eval_split_t is not None:
            start_t = 0 if self.truncated else self.eval_split_t
            end_t = self.eval_split_t if self.truncated else self.episode_time_step+1
        else:
            start_t, end_t = 0, self.episode_time_step+1

        # Discomfort
        discomfort, min_temperature_delta, max_temperature_delta, avg_temperature_delta, avg_hot_temperature_delta, avg_cold_temperature_delta = KPIFunctions.discomfort(
            indoor_dry_bulb_temperature=self._indoor_dry_bulb_temperature[start_t:end_t],
            occupant_count=self.occupancy.schedule[start_t:end_t] if self.occupancy is not None else 1,
            indoor_dry_bulb_setpoint=self.thermostat.schedule[start_t:end_t],
            comfort_band=self.thermostat.comfort_band
        )
        kpis['discomfort'] = discomfort[-1]
        kpis['min_indoor_dry_bulb_temperature_delta'] = min_temperature_delta[-1]
        kpis['max_indoor_dry_bulb_temperature_delta'] = max_temperature_delta[-1]
        kpis['avg_indoor_dry_bulb_temperature_delta'] = avg_temperature_delta[-1]
        kpis['avg_indoor_hot_dry_bulb_temperature_delta'] = avg_hot_temperature_delta[-1]
        kpis['avg_indoor_cold_dry_bulb_temperature_delta'] = avg_cold_temperature_delta[-1]

        # Reshape energy quantities to match an hourly format
        hourly_electricity_consumption = UtilsFunctions.hourly_freq_array(arr=self.net_electricity_consumption[start_t:end_t], freq=self._controls_per_hour)
        hourly_electricity_consumption_cost = UtilsFunctions.hourly_freq_array(arr=self.net_electricity_consumption_cost[start_t:end_t], freq=self._controls_per_hour)
        hourly_energy_from_hp = UtilsFunctions.hourly_freq_array(arr=self.energy_from_heat_pump[start_t:end_t], freq=self._controls_per_hour)
        hourly_thermal_demand = UtilsFunctions.hourly_freq_array(arr=self._thermal_demand[start_t:end_t], freq=self._controls_per_hour)
        hourly_energy_from_battery = UtilsFunctions.hourly_freq_array(arr=self.energy_from_battery[start_t:end_t], freq=self._controls_per_hour)

        # Ramping
        ramping = KPIFunctions.ramping(net_electricity_consumption=hourly_electricity_consumption)
        kpis['ramping'] = ramping[-1]

        # Global and Daily peak
        daily_peak = KPIFunctions.peak(net_electricity_consumption=hourly_electricity_consumption, window=24)
        global_peak = KPIFunctions.peak(net_electricity_consumption=hourly_electricity_consumption, window=self.episode_length)
        kpis['avg_daily_peak'] = daily_peak[-1]
        kpis['avg_global_peak'] = global_peak[-1]

        # Net electricity consumption
        tot_electricity_consumption, avg_hourly_electricity_consumption = KPIFunctions.electricity_consumption(net_electricity_consumption=hourly_electricity_consumption)
        _, avg_daily_electricity_consumption = KPIFunctions.electricity_consumption(net_electricity_consumption=hourly_electricity_consumption, window=24)
        kpis['tot_electricity_consumption'] = tot_electricity_consumption
        kpis['avg_hourly_electricity_consumption'] = avg_hourly_electricity_consumption
        kpis['avg_daily_electricity_consumption'] = avg_daily_electricity_consumption

        # Net electricity consumption
        tot_electricity_consumption_cost, avg_hourly_electricity_consumption_cost = KPIFunctions.cost(cost=hourly_electricity_consumption_cost)
        _, avg_daily_electricity_consumption_cost = KPIFunctions.cost(cost=hourly_electricity_consumption_cost, window=24)
        kpis['tot_electricity_consumption_cost'] = tot_electricity_consumption_cost
        kpis['avg_hourly_electricity_consumption_cost'] = avg_hourly_electricity_consumption_cost
        kpis['avg_daily_electricity_consumption_cost'] = avg_daily_electricity_consumption_cost

        # Heat Pump electricity consumption
        tot_hp_consumption, avg_hourly_hp_consumption = KPIFunctions.electricity_consumption(net_electricity_consumption=hourly_energy_from_hp)
        _, avg_daily_hp_consumption = KPIFunctions.electricity_consumption(net_electricity_consumption=hourly_energy_from_hp, window=24)
        kpis['tot_hp_consumption'] = tot_hp_consumption
        kpis['avg_hourly_hp_consumption'] = avg_hourly_hp_consumption
        kpis['avg_daily_hp_consumption'] = avg_daily_hp_consumption

        # Generated thermal demand
        tot_thermal_demand, avg_hourly_thermal_demand = KPIFunctions.electricity_consumption(net_electricity_consumption=hourly_thermal_demand)
        _, avg_daily_thermal_demand = KPIFunctions.electricity_consumption(net_electricity_consumption=hourly_thermal_demand, window=24)
        kpis['tot_thermal_load'] = tot_thermal_demand
        kpis['avg_hourly_thermal_load'] = avg_hourly_thermal_demand
        kpis['avg_daily_thermal_load'] = avg_daily_thermal_demand

        # Battery consumption/generation
        tot_energy_from_battery, avg_hourly_energy_from_battery = KPIFunctions.electricity_consumption(net_electricity_consumption=hourly_energy_from_battery)
        _, avg_daily_energy_from_battery = KPIFunctions.electricity_consumption(net_electricity_consumption=hourly_energy_from_battery, window=24)
        kpis['tot_energy_from_battery'] = tot_energy_from_battery
        kpis['avg_hourly_energy_from_battery'] = avg_hourly_energy_from_battery
        kpis['avg_daily_energy_from_battery'] = avg_daily_energy_from_battery

        # Source utilization
        if isinstance(self.heat_pump, devices.MultiSourceHeatPump):
            air_frac, water_frac = KPIFunctions.source_utilization(
                thermal_demand=self._thermal_demand[start_t: end_t],
                energy_balance=self.energy_from_battery[start_t: end_t],
                source_history=self.heat_pump.source_history[start_t: end_t]
            )
            kpis['air_energy_fraction'] = air_frac
            kpis['water_energy_fraction'] = water_frac

        return kpis

    def _calculate_split_idx(self, rp_split: Optional[Mapping[str, int]]) -> int:
        if rp_split is None:
            return None
        
        # Check the soundess of the run period split
        rp_start, rp_end = self.ep_service.run_period
        start_day = rp_start['day']
        start_month = rp_start['month']
        start_year = rp_start['year']
        end_day = rp_end['day']
        end_month = rp_end['month']
        end_year = rp_end['year']
        assert (
            start_year <= rp_split['year'] <= end_year or
            start_month <= rp_split['month'] <= end_month or
            start_day < rp_split['day'] < end_day
        ), f"Invalid run period split: {rp_split}. It does not fall between start={rp_start} and end={rp_end}."

        # Calculate split index
        hourly_split = UtilsFunctions.run_period_in_hours(start=rp_start, end=rp_split) 
        return hourly_split*self.controls_per_hour

    def _load_device(self, cfgs: Optional[Mapping[str, Any]]):
        # Return None (valid only for `ThermalBattery` and `PVLibSystem`)
        if cfgs is None:
            return None

        # Get device class
        cls = getattr(devices, cfgs['class'], None)
        assert cls is not None, f"Unknown device class {cls.__name__}. Must be in {devices.__all__}."

        # Instantiate the device
        attrs = cfgs['attributes']
        device = cls(**attrs, seed=self._seed, episode_length=self.episode_length, controls_per_hour=self.controls_per_hour)

        return device

    def _next_time_step(self):
        # Advance all components
        self.heat_pump.step()
        self.thermostat.step()
        self.occupancy.step()
        if self.thermal_battery is not None:
            self.thermal_battery.step()

        # Increase `self.episode_time_step`
        Environment.step(self)