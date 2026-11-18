# IDF, EPW and thread management
import threading
from eppy.modeleditor import IDF 
from pvlib.iotools.epw import read_epw

# Utils
import uuid
import queue
import os, sys
import numpy as np
from calendar import isleap
from typing import Any, Optional, Union, Tuple, List, Dict, Mapping


DAYS_PER_MONTH = {
    'regular': np.array([31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31], dtype=np.int32),
    'leap': np.array([31, 29, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31], dtype=np.int32),
}


class EnergyPlusService:
    """
    Helper class managing EnergyPlus execution thread and API callbacks for Gymnasium `step()` synchronization.

    Parameters
    ----------
    :param ep_path: EnergyPlus installation path.
    :type ep_path: str
    :param building_idf: Path to the IDF file of the building to simulate.
    :type building_idf: str
    :param weather_epw: Path to the EPW weather data file.
    :type weather_epw: str
    :param out_dir: Directory to store output EnergyPlus simulation results.
    :type out_dir: str
    :param noise_std: Standard Deviation of the Gaussian noise to introduce into variable readings.
    :type noise_std: Optional[float]
    """
    def __init__(
            self, 
            ep_path: str, 
            building_idf: str, 
            weather_epw: str, 
            out_dir: str='.',
            id: Optional[str | int]=None,
            rp_start: Optional[Mapping[str, int]]=None,
            rp_end: Optional[Mapping[str, int]]=None,
            rp_split: Optional[Mapping[str, int]]=None,
            noise_std: Optional[float]=None
        ):
        # Link to EnergyPlus API
        self.ep_path = ep_path
        try:
            sys.path.insert(0, self._ep_path)
            from pyenergyplus.api import EnergyPlusAPI
        except ImportError:
            raise ImportError(f"EnergyPlus API is not accessible from installation path {self._ep_path}.")

        # Unique ID
        self.id = id

        # EnergyPlus
        self.api = EnergyPlusAPI()
        self.building_idf = building_idf
        self.weather_epw = weather_epw
        self.out_dir = out_dir

        # Metadata
        IDF.setiddname(os.path.join(self._ep_path, 'Energy+.idd'))
        self._idf_obj = IDF(self._building_idf)

        # Run period
        self._set_run_period(rp_start=rp_start, rp_end=rp_end, rp_split=rp_split)
        self._simulation_length = self.run_period_in_hours()

        # Thermal load input
        self._set_other_equipment()

        # Gaussian noise
        self.noise_std = noise_std

        # Synchronization queues
        self.obs_queue = queue.Queue(maxsize=1)
        self.action_queue = queue.Queue(maxsize=1)

        # EnergyPlus thread
        self.state: Optional[Any] = None
        self.ep_thread: Optional[threading.Thread] = None

    @property
    def id(self) -> str | int:
        """Energy Plus runner unique ID."""
        return self._id

    @property
    def ep_path(self) -> str:
        """Path to the EnergyPlus distro."""
        return self._ep_path

    @property
    def building_idf(self) -> str:
        """Path to the IDF file of the building to simulate."""
        return self._building_idf

    @property
    def weather_epw(self) -> str:
        """Path to the EPW weather data file."""
        return self._weather_epw

    @property
    def run_period(self) -> Tuple[Dict[str, int]]:
        """Simulation period start/end."""
        return self._rp_start, self._rp_end

    @property
    def rp_start(self) -> Mapping[str, int]:
        """Run period starting date."""
        return self._rp_start

    @property
    def rp_end(self) -> Mapping[str, int]:
        """Run period ending date."""
        return self._rp_end

    @property
    def rp_split(self) -> Mapping[str, int]:
        """Run period split date."""
        return self._rp_split

    @property
    def noise_std(self) -> float:
        """Standard deviation of the gaussian noise to introduce into variable readings."""
        return self._noise_std

    @property
    def rng(self) -> np.random.Generator:
        """Noise randomization source."""
        return getattr(self, '_rng', np.random)
    
    @property
    def simulation_length(self) -> int:
        """Simulation length in hours."""
        return self._simulation_length

    @property
    def simulation_steps(self) -> int:
        """Total number of simulation steps EnergyPlus performs."""
        return self._simulation_length*self.timesteps_per_hour + 1

    @property
    def out_dir(self) -> str:
        """Directory to store output EnergyPlus simulation results."""
        return self._out_dir

    @property
    def timesteps_per_hour(self) -> int:
        """Number of EnergyPlus simulation timesteps per `LivingLabEnv.step()` call."""
        return self._idf_obj.idfobjects['TIMESTEP'][0].Number_of_Timesteps_per_Hour

    @property
    def var_handles(self) -> Optional[Dict[str, int]]:
        """EnergyPlus handles to retrieve variable readings from."""
        return getattr(self, '_var_handles', None)

    @property
    def actuator_handle(self) -> Optional[int]:
        """EnergyPlus actuator handles to send thermal load commands to."""
        return self._actuator_handle

    @property
    def simulation_time_step(self) -> int:
        """In-class EnergyPlus simulation timestep counter."""
        return self._simulation_time_step

    @property
    def simulation_started(self) -> bool:
        """Flag for indicating that EnergyPlus started simulating."""
        return getattr(self, '_simulation_started', False)

    @property
    def simulation_ended(self) -> bool:
        """Flag for indicating that EnergyPlus ended the current simulation."""
        return getattr(self, '_simulation_ended', False)

    @property
    def latitude(self) -> float:
        """Latitude value of the building location [°]."""
        return self._idf_obj.idfobjects['SITE:LOCATION'][0].Latitude

    @property
    def longitude(self) -> float:
        """Longitude value of the building location [°]."""
        return self._idf_obj.idfobjects['SITE:LOCATION'][0].Longitude

    @property
    def indoor_dry_bulb_temperature(self) -> np.ndarray:
        """Indoor dry-bulb temperature hourly evolution [°C]."""
        return self._indoor_dry_bulb_temperature[::self.timesteps_per_hour]

    @property
    def indoor_relative_humidity(self) -> np.ndarray:
        """Indoor relative humidity hourly evolution [%]."""
        return self._indoor_relative_humidity[::self.timesteps_per_hour]

    @property
    def outdoor_dry_bulb_temperature(self) -> np.ndarray:
        """Outdoor dry-bulb temperature hourly evolution [°C]."""
        return self._outdoor_dry_bulb_temperature[::self.timesteps_per_hour]

    @property
    def outdoor_relative_humidity(self) -> np.ndarray:
        """Outdoor relative humidity hourly evolution [%]."""
        return self._outdoor_relative_humidity[::self.timesteps_per_hour]

    @property
    def wind_speed(self) -> np.ndarray:
        """Site wind speed hourly evolution [m/s]."""
        return self._wind_speed[::self.timesteps_per_hour]

    @property
    def dni(self) -> np.ndarray:
        """Solar Direct Normal Irradiance hourly evolution [W/m^2]."""
        return self._dni

    @property
    def dhi(self) -> np.ndarray:
        """Solar Diffuse Horizontal Irradiance hourly evolution [W/m^2]."""
        return self._dhi

    @property
    def ghi(self) -> np.ndarray:
        """Solar Global Horizontal Irradiance hourly evolution [W/m^2]."""
        return self._ghi

    @id.setter
    def id(self, new_id: Optional[str | int]):
        self._id = uuid.uuid4().hex[:8] if new_id is None else new_id

    @ep_path.setter
    def ep_path(self, path: str):
        assert os.path.exists(path), f"EnergyPlus distro at {path} not found."
        self._ep_path = path

    @building_idf.setter
    def building_idf(self, path: str):
        assert os.path.exists(path), f"Invalid path to building IDF file {path}."
        self._building_idf = path

    @weather_epw.setter
    def weather_epw(self, path: str):
        assert os.path.exists(path), f"Invalid path to weather EPW file {path}."
        self._weather_epw = path

    @noise_std.setter
    def noise_std(self, val: Optional[float]):
        self._noise_std = 0.0 if val is None else val

    @rng.setter
    def rng(self, generator: np.random.Generator):
        self._rng = generator

    @out_dir.setter
    def out_dir(self, path: str):
        self._out_dir = os.path.join(path, f'ep_output_{self._id}')
        os.makedirs(self._out_dir, exist_ok=True)

    @var_handles.setter
    def var_handles(self, handles: Optional[Dict[str, int]]):
        if handles is not None:
            assert len(handles) > 0, "No output variables provided."
            assert all(i >= 0 for i in handles.values()), f"No handles found for output variables: {[k for k, v in handles.items() if v < 0]}"
        self._var_handles = handles

    @actuator_handle.setter
    def actuator_handle(self, handle: int):
        assert handle >= 0, "No handle found for actuator."
        self._actuator_handle = handle

    @simulation_time_step.setter
    def simulation_time_step(self, ts: int):
        assert 0 <= ts < self.simulation_steps, f"Invalid simulation time step {ts}. Must be in [0, {self.simulation_steps})."
        self._simulation_time_step = ts

    @simulation_started.setter
    def simulation_started(self, flag: bool):
        self._simulation_started = flag

    @simulation_ended.setter
    def simulation_ended(self, flag: bool):
        self._simulation_ended = flag

    def start(self):
        """Start EnergyPlus backgorund thread."""
        # Reset simulation time step counter
        self.simulation_time_step = 0

        # Reset variable history
        arr_len = self.simulation_steps
        self._indoor_dry_bulb_temperature = np.zeros(arr_len, dtype=np.float32)
        self._indoor_relative_humidity = np.zeros(arr_len, dtype=np.float32)
        self._outdoor_dry_bulb_temperature = np.zeros(arr_len, dtype=np.float32)
        self._outdoor_relative_humidity = np.zeros(arr_len, dtype=np.float32)
        self._wind_speed = np.zeros(arr_len, dtype=np.float32)
        self._dni = np.zeros(arr_len, dtype=np.float32)
        self._dhi = np.zeros(arr_len, dtype=np.float32)
        self._ghi = np.zeros(arr_len, dtype=np.float32)

        # Reset simulation flags
        self._simulation_started = False
        self._simulation_ended = False

        # Start EP background thread 
        self.ep_thread = threading.Thread(target=self._run_ep, daemon=True)
        self.ep_thread.start()

    def stop(self):
        """Safely terminate EnergyPlus process."""
        # Stop EnergyPlus background process
        if self.ep_thread is not None and self.ep_thread.is_alive():
            self.action_queue.put(None)
            self.ep_thread.join(timeout=2.0)

        # Delete EnergyPlus state
        if self.state is not None:
            self.api.state_manager.delete_state(self.state)
            self.state = None

        # Clear queues
        with self.obs_queue.mutex:
            self.obs_queue.queue.clear()
        with self.action_queue.mutex:
            self.action_queue.queue.clear()

    def get_variable_value(self, handle_key: str, temp: bool=False, noise: bool=False) -> float:
        """
        Get the value of an output variable at the current `EnergyPlusRunner.simulation_time_step`.

        Parameters
        ----------
        :param handle_key: Observation name associated to the handle to query.
        :type handle_key: str
        :param temp: Whether to retrieve a temporal variable
        :type temp: bool
        :param noise: Whether to introudce white noise in the variable reading.
        :type noise: bool

        Returns
        ----------
        :return: the current value of the observation. 
        :rtype: float
        """
        if temp:
            handle = getattr(self.api.exchange, handle_key)
            assert handle is None, f"Temporal variable {handle_key} not found."
            value = handle(self.state)
        else:
            handle = self.var_handles.get(handle_key, None)
            assert handle is not None, f"Invalid variable name `{handle_key}`."
            value = self.api.exchange.get_variable_value(self.state, handle) 
        
        return value if not noise else value + self.rng.normal(scale=self._noise_std)

    def extract_kasuda_parameters(self) -> Mapping[str, Union[int, float]]:
        """
        Extract the required parameters for estimating the underground temperature through the Kasuda model.

        Return
        ----------
        :return: a dictionary containing the Kasuda parameters.
        :rtype: Mapping[str, Union[int, float]]
        """
        # Load the epw file
        epw_df, _ = read_epw(self._weather_epw)
    
        # Extract required data
        t_air = np.array(epw_df['temp_air'], dtype=np.float32)
        ghi = np.array(epw_df['ghi'], dtype=np.float32)
    
        # Compute annual Sol-Air temperature and parameters
        t_ground = self.sol_air_temperature(t_air=t_air, ghi=ghi)
        t_mean = t_ground.mean()
        amplitude = (t_ground.max() - t_ground.min()) / 2
        min_day = int((t_ground.argmin() + 1) / 24) # <- ASSUMPTION: hourly observations
    
        return {'mean': t_mean, 'amplitude': amplitude, 't0': min_day}

    def sol_air_temperature(
            self,
            t_air: Union[np.ndarray, List[float]], 
            ghi: Union[np.ndarray, List[float]],
            alpha: float=0.75, 
            h_e: float=23.0
        ) -> np.ndarray:
        """
        Compute the **temperature of the ground at a surface level** as a function of the 
        _air temperature_ and the _solar irradiance_, following the Sol-Air formula [1]:

                            T_sa = T_air + (alpha*G_tot) / h_e

        Parameters
        ----------
        :param alpha: Surface solar absorptivity [W/m^2] (default=0.6 for bare soil).
        :type alpha: float
        :param h_e: External combined heat transfer coefficient [W/m^2K] (default=23.0 [1]).
        :type h_e: float

        References
        ----------
        [1] ASHRAE Handbook - Fundamentals, Ch. 18 (2021).
        """
        # Convert data to numpy arrays
        t_air = np.asarray(t_air, dtype=np.float32)
        ghi = np.asarray(ghi, dtype=np.float32)
        
        # Calclculate surface level temperature
        ground_surface_temperature = t_air + (alpha*ghi) / h_e
        return ground_surface_temperature

    def run_period_in_hours(
            self, 
            rp_start: Optional[Mapping[str, int]]=None, 
            rp_end: Optional[Mapping[str, int]]=None
        ) -> int:
        """
        Returns the length of an EnergyPlus run period in hours.

        Parameters
        ----------
        :param start: Simulation start information.
        :type start: Optional[Mapping[str, int]] 
        :param end: Simulation end information.
        :type end: Optional[Mapping[str, int]] 

        Returns
        ----------
        :return: the amount of ours between `start` and `end`.
        :rtype: int
        """
        rp_start = self._rp_start if rp_start is None else rp_start
        rp_end = self._rp_end if rp_end is None else rp_end

        missing = [
            k for k in ['day', 'month', 'year']
            if k not in rp_start.keys() or k not in rp_end.keys()
        ]
        assert len(missing) == 0, f'Missing required information {missing} in either `start` or `end`.'

        # Information
        start_day = rp_start['day']
        start_month = rp_start['month']
        start_year = rp_start['year']
        end_day = rp_end['day']
        end_month = rp_end['month']
        end_year = rp_end['year']

        # Sanity check
        assert (
            start_year < end_year or
            start_month < end_month or
            start_day < end_day
        ), f"Invalid run period. Simulation starting point comes before the simulation end point."

        # Within-year simulaton
        if start_year == end_year:
            # Regular or leap year
            key = 'regular' if not isleap(start_year) else 'leap'
            dpm = DAYS_PER_MONTH[key]

            # One month simulation
            if start_month == end_month:
                return (end_day - start_day + 1) * 24

            # Duration in days
            days_period = dpm[start_month-1:end_month].copy()
            days_period[0] = days_period[0] - start_day + 1
            days_period[-1] = end_day
            total_days = days_period.sum()

            return total_days * 24

        # Cross-year simulation
        else:
            # Start year
            start_key = 'regular' if not isleap(start_year) else 'leap'
            sy_dpm = DAYS_PER_MONTH[start_key][start_month-1:]
            sy_dpm[0] = sy_dpm[0] - start_day + 1
            total_hours = sy_dpm.sum()*24

            # Years within
            for wy in range(start_year+1, end_year):
                within_key = 'regular' if not isleap(wy) else 'leap'
                total_hours += DAYS_PER_MONTH[within_key].sum()*24

            # End year
            end_key = 'regular' if not isleap(end_year) else 'leap'
            ey_dpm = DAYS_PER_MONTH[end_key][:end_month]
            ey_dpm[-1] = end_day
            total_hours += ey_dpm.sum()*24

            return total_hours

    def _set_run_period(
            self, 
            rp_start: Optional[Mapping[str, int]], 
            rp_end: Optional[Mapping[str, int]],
            rp_split: Optional[Mapping[str, int]]
        ):
        # Retrieve run period information from the building IDF
        rp = self._idf_obj.idfobjects['RUNPERIOD'][0]

        # Update the run period starting point
        if rp_start is not None:
            rp.Begin_Month = rp_start.get('month', rp.Begin_Month)
            rp.Begin_Day_of_Month = rp_start.get('day', rp.Begin_Day_of_Month)
            rp.Begin_Year = rp_start.get('year', rp.Begin_Year)

        # Update the run period ending point
        if rp_end is not None:
            rp.End_Month = rp_end.get('month', rp.End_Month)
            rp.End_Day_of_Month = rp_end.get('day', rp.End_Day_of_Month)
            rp.End_Year = rp_end.get('year', rp.End_Year)

        # Sanity check
        assert (
            rp.Begin_Year < rp.End_Year or
            rp.Begin_Month < rp.End_Month or
            rp.Begin_Day_of_Month < rp.End_Day_of_Month
        ), f"Invalid run period. Simulation starting point comes before the simulation end point."

        # Save the IDF with custom run period
        if rp_start is not None or rp_end is not None:
            path_to_idf = self._building_idf.split('/')[:-1]
            base_idf = self._building_idf.split('/')[-1].split('.')[0]
            self._building_idf = os.path.join('/'.join(path_to_idf), f'{base_idf}_custom_rp_{self._id}.idf')
            self._idf_obj.saveas(self._building_idf)

        # Set the run period attributes
        self._rp_start = {
            'day': rp.Begin_Day_of_Month,
            'month': rp.Begin_Month,
            'year': rp.Begin_Year
        }
        self._rp_end = {
            'day': rp.End_Day_of_Month,
            'month': rp.End_Month,
            'year': rp.End_Year
        }

        # Set and check split run period date
        self._rp_split = rp_split
        if self._rp_split is not None:
            assert (
                rp.Begin_Year <= rp_split['year'] <= rp.End_Year or
                rp.Begin_month <= rp_split['month'] <= rp.End_Month or
                rp.Begin_Day_of_Month < rp_split['day'] < rp.End_Day_of_Month
            ), f"Invalid run period split: {rp_split}. It does not fall between start={rp_start} and end={rp_end}."

    def _set_other_equipment(self):
        # Retrieve current objects from the IDF
        objs = self._idf_obj.idfobjects['OTHEREQUIPMENT']
        flag = len(objs) > 0 or any(obj.Name == 'LivingLab_Thermal_Demand' for obj in objs)

        # Insert the object if missing
        if not flag:
            self._idf_obj.newidfobject(
                'OTHEREQUIPMENT',
                Name='LivingLab_Thermal_demand',
                Zone_or_ZoneList_or_Space_or_SpaceList_Name='LivingLab',
                Fuel_Type='Electricity',
                Schedule_Name='AlwaysOn',
                Design_Level_Calculation_Method='EquipmentLevel',
                Design_Level=0.0,
                Fraction_Latent=0.0,
                Fraction_Radiant=0.0,
                Fraction_Lost=0.0
            )

            path_to_idf = self._building_idf.split('/')[:-1]
            base_idf = self._building_idf.split('/')[-1].split('.')[0]
            self._building_idf = os.path.join('/'.join(path_to_idf), f'{base_idf}_with_eq.idf')
            self._idf_obj.saveas(self._building_idf)


    def _register_handles(self, state: Any):
        # Observation Handles
        tmp = {}
        tmp['indoor_dry_bulb_temperature'] = self.api.exchange.get_variable_handle(
            state, 'Zone Air Temperature', 'LivingLab'
        )
        tmp['indoor_relative_humidity'] = self.api.exchange.get_variable_handle(
            state, 'Zone Air Relative Humidity', 'LivingLab'
        )
        tmp['outdoor_dry_bulb_temperature'] = self.api.exchange.get_variable_handle(
            state, 'Site Outdoor Air Drybulb Temperature', 'Environment'
        )
        tmp['outdoor_relative_humidity'] = self.api.exchange.get_variable_handle(
            state, 'Site Outdoor Air Relative Humidity', 'Environment'
        )
        tmp['wind_speed'] = self.api.exchange.get_variable_handle(
            state, 'Site Wind Speed', 'Environment'
        )
        tmp['direct_normal_irradiance'] = self.api.exchange.get_variable_handle(
            state, 'Site Direct Solar Radiation Rate per Area', 'Environment'
        )
        tmp['diffuse_horizontal_irradiance'] = self.api.exchange.get_variable_handle(
            state, 'Site Diffuse Solar Radiation Rate per Area', 'Environment'
        )
        tmp['solar_altitude'] = self.api.exchange.get_variable_handle(
            state, 'Site Solar Altitude Angle', 'Environment'
        )
        self.var_handles = {**tmp}

        # Action Handles
        self.actuator_handle = self.api.exchange.get_actuator_handle(
            state, 'OtherEquipment', 'Power Level', 'LivingLab_Thermal_Demand'
        )

    def _get_observations_data(self, state: Any=None) -> Dict[str, float]:
        state = state if state is not None else self.state
        assert state is not None, "Cannot query EnergyPlus without state."

        # Global Horizontal Irradiance
        dni = max(0.0, self.get_variable_value(handle_key='direct_normal_irradiance', noise=True))
        dhi = max(0.0, self.get_variable_value(handle_key='diffuse_horizontal_irradiance', noise=True))
        solar_alt = max(0.0, self.get_variable_value(handle_key='solar_altitude', noise=True))
        ghi = dhi + (dni * np.sin(np.radians(solar_alt)))

        # Update variables history
        time_step = self._simulation_time_step
        self._indoor_dry_bulb_temperature[time_step] = self.get_variable_value(handle_key='indoor_dry_bulb_temperature', noise=True)
        self._indoor_relative_humidity[time_step] = self.get_variable_value(handle_key='indoor_relative_humidity', noise=True)
        self._outdoor_dry_bulb_temperature[time_step] = self.get_variable_value(handle_key='outdoor_dry_bulb_temperature', noise=True)
        self._outdoor_relative_humidity[time_step] = self.get_variable_value(handle_key='outdoor_relative_humidity', noise=True)
        self._wind_speed[time_step] = self.get_variable_value(handle_key='wind_speed', noise=True)
        self._dni[time_step] = dni
        self._dhi[time_step] = dhi
        self._ghi[time_step] = ghi

        # Query EnergyPlus
        return {
            'minute': self.api.exchange.minutes(state),
            'hour': self.api.exchange.hour(state),
            'day_of_week': self.api.exchange.day_of_week(state),
            'day_of_month': self.api.exchange.day_of_month(state),
            'day_of_year': self.api.exchange.day_of_year(state),
            'month': self.api.exchange.month(state),
            'year': self.api.exchange.year(state),
            'indoor_dry_bulb_temperature': self._indoor_dry_bulb_temperature[time_step],
            'indoor_relative_humidity': self._indoor_relative_humidity[time_step],
            'outdoor_dry_bulb_temperature': self._outdoor_dry_bulb_temperature[time_step],
            'outdoor_relative_humidity': self._outdoor_relative_humidity[time_step],
            'wind_speed': self._wind_speed[time_step],
            'direct_normal_irradiance': self._dni[time_step],
            'diffuse_horizontal_irradiance': self._dhi[time_step],
            'global_horizontal_irradiance': self._ghi[time_step],
        }

    def _run_ep(self):
        self.state = self.api.state_manager.new_state()
        self.api.runtime.set_console_output_status(self.state, False)
        
        # Register callback before heat balance is computed
        self.api.runtime.callback_begin_zone_timestep_before_init_heat_balance(
            self.state, self._timestep_callback
        )

        # Start EnergyPlus simulation
        self._simulation_started = True
        args = [
            '-d', self._out_dir,
            '-w', self._weather_epw,
            self._building_idf
        ]
        self.api.runtime.run_energyplus(self.state, args)

        # End of simulation
        self._simulation_ended = True
        final_obs = self._get_observations_data()
        self.obs_queue.put(final_obs)

    def _timestep_callback(self, state: Any):
        if not self.api.exchange.warmup_flag(state):
            if self.var_handles is None:
                self._register_handles(state)

            # Query the current state of the building
            obs = self._get_observations_data(state)

            # Send observations to the Gym env via the queue
            self.obs_queue.put(obs)

            # Wait for the action signal from the Gym env
            action = self.action_queue.get()
            if action is None:
                self.api.runtime.stop_simulation(state)
                return

            # Apply thermal demand actions into EnergyPlus
            self.api.exchange.set_actuator_value(
                state, self.actuator_handle, action
            )

            # Increase simulation time step
            self.simulation_time_step += 1