import os, sys
import threading
import queue
import time
from typing import Any, Optional, Dict


class EnergyPlusRunner:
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
    """ 
    def __init__(self, ep_path: str, building_idf: str, weather_epw: str, out_dir: str):
        # Link to EnergyPlus API
        assert os.path.exists(ep_path), f"EnergyPlus distro at {ep_path} not found."
        try:
            sys.path.insert(0, ep_path)
            from pyenergyplus.api import EnergyPlusAPI
        except ImportError:
            raise ImportError(f"EnergyPlus API is not accessible from installation path {ep_path}.")

        # EnergyPlus
        self.api = EnergyPlusAPI()
        self.building_idf = building_idf
        self.weather_epw = weather_epw
        self.out_dir = out_dir

        # Synchronization queues
        self.obs_queue = queue.Queue(maxsize=1)
        self.action_queue = queue.Queue(maxsize=1)

        # EnergyPlus thread
        self.state: Optional[Any] = None
        self.ep_thread: Optional[threading.Thread] = None

    @property
    def building_idf(self) -> str:
        """Path to the IDF file of the building to simulate."""
        return self._building_idf

    @property
    def weather_epw(self) -> str:
        """Path to the EPW weather data file."""
        return self._weather_epw

    @property
    def out_dir(self) -> str:
        """Directory to store output EnergyPlus simulation results."""
        return self._out_dir

    @property
    def timesteps_per_hour(self) -> int:
        """Number of EnergyPlus simulation timesteps per `LivingLabEnv.step()` call."""
        return self.api.exchange.num_time_steps_in_hour(self.state)

    @property
    def var_handles(self) -> Optional[Dict[str, int]]:
        return self._var_handles

    @property
    def actuator_handle(self) -> Optional[int]:
        return self._actuator_handle

    @property
    def simulation_started(self) -> bool:
        """Flag for indicating that EnergyPlus started simulating."""
        return getattr(self, '_simulation_started', False)

    @property
    def simulation_ended(self) -> bool:
        """Flag for indicating that EnergyPlus ended the current simulation."""
        return getattr(self, '_simulation_ended', False)

    @building_idf.setter
    def building_idf(self, path: str):
        assert os.path.exists(path), f"Invalid path to building IDF file {path}."
        self._building_idf = path

    @weather_epw.setter
    def weather_epw(self, path: str):
        assert os.path.exists(path), f"Invalid path to weather EPW file {path}."
        self._weather_epw = path

    @out_dir.setter
    def out_dir(self, path: str):
        os.makedirs(path, exist_ok=True)
        self._out_dir = path

    @var_handles.setter
    def var_handles(self, handles: Dict[str, int]):
        assert len(handles) > 0, "No output variables provided."
        assert all(i >= 0 for i in handles.values()), f"No handles found for output variables: {[k for k, v in handles.items() if v < 0]}"
        self._var_handles = handles

    @actuator_handle.setter
    def actuator_handle(self, handle: int):
        assert handle >= 0, "No handle found for actuator."
        self._actuator_handle = handle

    @simulation_started.setter
    def simulation_started(self, flag: bool):
        assert self.simulation_started != flag, f'Invalid flag assignment: self._simulation_started={self.simulation_started} == flag={flag}.'
        self._simulation_started = flag

    @simulation_ended.setter
    def simulation_ended(self, flag: bool):
        assert self.simulation_ended != flag, f'Invalid flag assignment: self._simulation_ended={self.simulation_ended} == flag={flag}.'
        self._simulation_ended = flag

    def start(self):
        """Start EnergyPlus backgorund thread."""
        self.ep_thread = threading.Thread(target=self._run_ep, daemon=True)
        self.ep_thread.start()
        print("[EnergyPlusRunner.start()] Started background thread")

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

        # Reset simulation variables
        self.simulation_started = False
        self.simulation_ended = False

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
        self.var_handles = {**tmp}

        # Action Handles
        self.actuator_handle = self.api.exchange.get_actuator_handle(
            state, 'OtherEquipment', 'Power Level', 'LivingLab_Thermal_Demand'
        )

    def _get_observations_data(self, state: Any=None) -> Dict[str, float]:
        state = state if state is not None else self.state
        assert state is not None, "Cannot query EnergyPlus without state."

        # Query EnergyPlus
        return {
            'hour': self.api.exchange.hour(state),
            'day_of_week': self.api.exchange.day_of_week(state),
            'day_of_month': self.api.exchange.day_of_month(state),
            'month': self.api.exchange.month(state),
            'indoor_dry_bulb_temperature': self.api.exchange.get_variable_value(state, self.var_handles['indoor_dry_bulb_temperature']),
            'indoor_relative_humidity': self.api.exchange.get_variable_value(state, self.var_handles['indoor_relative_humidity']),
            'outdoor_dry_bulb_temperature': self.api.exchange.get_variable_value(state, self.var_handles['outdoor_dry_bulb_temperature']),
            'outdoor_relative_humidity': self.api.exchange.get_variable_value(state, self.var_handles['outdoor_relative_humidity']),
        }

    def _run_ep(self):
        self.state = self.api.state_manager.new_state()

        # Register callback before heat balance is computed
        self.api.runtime.callback_begin_zone_timestep_before_init_heat_balance(
            self.state, self._timestep_callback
        )

        # Start EnergyPlus simulation
        args = [
            '-d', self._out_dir,
            '-w', self._weather_epw,
            self._building_idf
        ]
        self.api.runtime.run_energyplus(self.state, args)

        # End of simulation
        self.simulation_ended = True
        final_obs = self._get_observations_data()
        self.obs_queue.put(final_obs)

    def _timestep_callback(self, state: Any):
        if not self.api.exchange.warmup_flag(state):
            if not self.simulation_started:
                self._register_handles(state)
                self.simulation_started = True

            # Query the current state of the building
            obs = self._get_observations_data(state)

            # Send observations to the Gym env via the queue
            self.obs_queue.put(obs)

            # Wait for the action signal from the Gym env
            action = self.action_queue.get()
            if action is None:
                return

            # Apply thermal demand actions into EnergyPlus
            self.api.exchange.set_actuator_value(
                state, self.actuator_handle, action
            )