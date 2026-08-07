import os
import json
import gymnasium as gym
from gymnasium import spaces
import numpy as np
from typing import Any, Optional, Union, Iterable, Tuple, Set, Mapping
from typing_extensions import Self

from livinglab.utils.ep_runner import EnergyPlusRunner
from livinglab.utils.preprocessing import Normalize, PeriodicNormalization


class LivingLabEnv(gym.Env):
    """
    Official environment of **Benchmarking Reinforcement Learning for Multi-source HVAC Control and Building Energy Management**.

    Parameters
    ----------
    :param ep_kwargs: Keyword arguments for `EnergyPlusRunner` initialization.
    :type ep_kwargs: Mapping[str, Any]

    NOTE
    ----------
    [1]
    """
    def __init__(
            self,
            ep_kwargs: Mapping[str, Any],
            active_observations: Iterable[str],
            seed: int=42, 
            base_path: str='../data',
            rp_start: Optional[Mapping[str, int]]=None,
            rp_end: Optional[Mapping[str, int]]=None,
            observations_metadata: Optional[Mapping[str, Iterable[float]]]=None,
            periodic_observations_metadata: Optional[Mapping[str, Iterable[float]]]=None,
            periodic_normalization: bool=False,
            inactive_observations: Iterable[str]=[],
        ):
        super().__init__()

        # Random seed for reproducibility
        self.seed = seed

        # EnergyPlus thread runner
        ep_kwargs.update({
            'building_idf': os.path.join(base_path, ep_kwargs['building_idf'].lstrip('/')),
            'weather_epw': os.path.join(base_path, ep_kwargs['weather_epw'].lstrip('/'))
        })
        self.runner = EnergyPlusRunner(**ep_kwargs, rp_start=rp_start, rp_end=rp_end)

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
            info = metadata.get('normalization_metadata')
            min_, max_ = info['min'], info['max']
            if periodic:
                temp = kwargs.get('periodic_observations_metadata', {})
                temp[key] = (min_, max_+1)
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
        return self.runner is not None and self.runner.simulation_ended

    @property
    def truncated(self) -> bool:
        """LivingLabEnv truncation signal (always `False`)."""
        return False

    @property
    def observation_space(self) -> spaces.Box:
        """Gymnasium observation space."""
        return self._observation_space

    @property
    def action_space(self) -> spaces.Box:
        """Gymnasium action space."""
        return self._action_space

    @property
    def runner(self) -> Optional[EnergyPlusRunner]:
        """EnergyPlus backgound thread object."""
        return getattr(self, '_runner', None)

    @property
    def episode_length(self) -> int:
        """Episode length in timesteps [h]."""
        return self.runner.simulation_length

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
    def active_observations(self) -> Set[str]:
        """List of observation names returned at each `.reset()` or `.step()` call."""
        return self._active_observations

    @property
    def inactive_observations(self) -> Set[str]:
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
    def latest_obs(self) -> Mapping[str, float]:
        """Latest named observations returned by `LivingLabEnv`."""
        return self._latest_obs

    @observation_space.setter
    def observation_space(self, space: spaces.Box):
        self._observation_space = space

    @action_space.setter
    def action_space(self, space: spaces.Box):
        self._action_space = space

    @runner.setter
    def runner(self, obj: EnergyPlusRunner):
        assert self.runner is None, 'EnergyPlus runner already assigned.'
        self._runner = obj

    @observations_metadata.setter
    def observations_metadata(self, metadata: Mapping[str, Any]):
        self._observations_metadata = metadata

    @periodic_observations_metadata.setter
    def periodic_observations_metadata(self, metadata: Mapping[str, Optional[Iterable[Union[int, float]]]]):
        if metadata is None:
            metadata = {'hour': range(1, 25), 'month': range(1, 13), 'day_of_week': range(1, 8), 'day_of_month': range(1, 32)}
    
        self._periodic_observations_metadata = {}
        for k, v in metadata.items():
            self._periodic_observations_metadata[k] = v if isinstance(v, range) else range(min(v), max(v))

    @periodic_normalization.setter
    def periodic_normalization(self, flag: bool):
        self._periodic_normalization = flag

    @active_observations.setter
    def active_observations(self, obs_list: Iterable[str]):
        assert len(obs_list) > 0, f'Provided empty list of observations.'
        self._active_observations = set(obs_list)
        if hasattr(self, '_inactive_observations'):
            assert len(self._active_observations.intersection(self._inactive_observations)) == 0, \
                f'Found matching keys in both active and inactive observations: {self._active_observations.intersection(self._inactive_observations)}'

    @inactive_observations.setter
    def inactive_observations(self, obs_list: Iterable[str]):
        self._inactive_observations = set(obs_list)
        if hasattr(self, '_active_observations'):
            assert len(self._active_observations.intersection(self._inactive_observations)) == 0, \
                f'Found matching keys in both active and inactive observations: {self._active_observations.intersection(self._inactive_observations)}'

    def reset(self, seed: Optional[int]=None, options: Optional[Mapping[str, Any]]=None):
        super().reset()

        # Check options
        if options is None:
            options = {}

        # Update seed
        if seed is not None:
            self.seed = seed

        # Stop the EnergyPlus simulation
        if self.runner.simulation_started:
            self.runner.stop()

        # Start a new EnergyPlus simulation
        self.runner.start()

        self._latest_obs = self.observations(periodic_normalization=False, names=True)
        return self.observations(raw_obs=self._latest_obs, names=options.get('names', False)), {}

    def step(self, action: np.ndarray):
        action = np.clip(action, self.action_space.low, self.action_space.high)
        # TODO: convert action to thermal demand
        thermal_demand = 2000.0

        for _ in range(self.runner.timesteps_per_hour):
            # Send sensible heating/cooling commands to EnergyPlus
            self.runner.action_queue.put(thermal_demand)
            # Retrieve new state from EnergyPlus
            self._latest_obs = self.observations(include_all=True, names=True)

        # TODO: compute reward

        return self.observations(raw_obs=self._latest_obs), 0.0, self.terminated, self.truncated, {}

    def close(self):
        if self.runner is not None:
            self.runner.stop()

    def observations(
            self,
            raw_obs: Mapping[str, float]=None, 
            include_all: bool=False,
            normalize: bool=False,
            periodic_normalization: Optional[bool]=None,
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
        raw_obs = raw_obs if raw_obs is not None else self.runner.obs_queue.get()
        assert raw_obs is not None, "None observations in the synchronization queue."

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
        return spaces.Box(low=-1.0, high=1.0, shape=(2,), dtype=np.float32)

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

        low, high = {}, {}
        for key in self._active_observations:
            if key in self._observations_metadata.keys():
                low[key], high[key] = self._observations_metadata[key]
            elif key in self._periodic_observations_metadata.keys():
                period = self._periodic_observations_metadata[key]
                if periodic_normalization:
                    pn = PeriodicNormalization(max(period))
                    x_sin, x_cos = pn * np.array(period)
                    low[f'{key}_sin'], high[f'{key}_sin'] = x_sin.min(), x_sin.max()
                    low[f'{key}_cos'], high[f'{key}_cos'] = x_cos.min(), x_cos.max()
                else:
                    low[key] = min(period)
                    high[key] = max(period)
            else:
                # TODO
                raise NotImplementedError("Non-simulation variables not included, yet.")

        return low, high