# Math and plots
import numpy as np
import pandas as pd
from matplotlib.axes import Axes

# Utils
from calendar import isleap
from typing import Union, Tuple, List, Mapping


DAYS_PER_MONTH = {
    'regular': np.array([31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31], dtype=np.int32),
    'leap': np.array([31, 29, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31], dtype=np.int32),
}


class UtilsFunctions:
    """
    Collection of utility functions.
    """

    @staticmethod
    def run_period_in_hours(start: Mapping[str, int], end: Mapping[str, int]) -> int:
        """
        Returns the length of an EnergyPlus run period in hours.

        Parameters
        ----------
        :param start: Simulation start information.
        :type start: Mapping[str, int] 
        :param end: Simulation end information.
        :type end: Mapping[str, int] 

        Returns
        ----------
        :return: the amount of ours between `start` and `end`.
        :rtype: int
        """
        missing = [
            k for k in ['day', 'month', 'year']
            if k not in start.keys() or k not in end.keys()
        ]
        assert len(missing) == 0, f'Missing required information {missing} in either `start` or `end`.'

        # Information
        start_day = start['day']
        start_month = start['month']
        start_year = start['year']
        end_day = end['day']
        end_month = end['month']
        end_year = end['year']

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

    @staticmethod
    def hourly_freq_array(arr: np.ndarray, freq: int) -> np.ndarray:
        """
        Convert an array with any given frequency in its hourly format.

        Parameters
        ----------
        :param arr: The array to convert to hourly frequency.
        :type arr: np.ndarray
        :param freq: The frequency as in number of elements per hour of `arr`.
        :type freq: int

        Returns
        ---------
        :return: the array in its hourly frequency
        :rtype: np.ndarray
        """

        hourly_arr = arr.reshape(len(arr) // freq, freq)
        return hourly_arr.sum(axis=1, dtype=arr.dtype)

    @staticmethod
    def render_indoor_state(
        ax: Axes, 
        indoor_dry_bulb_temperature: np.ndarray, 
        indoor_temperature_setpoint: np.ndarray,
        comfort_band: np.ndarray,
        occupant_count: np.ndarray,
        time_steps: int,
    ):
        """
        Render the current indoor state fo the Living Lab.

        Parameters
        ----------
        :param ax: `matplotlib.Axes`
        :type: Axes
        :param indoor_dry_bulb_temperature: Current history of the indoor dry-bulb temperature
        :type indoor_dry_bulb_temperature: np.ndarray
        :param indoor_temperature_setpoint: User-defined setpoint throughout simulation.
        :type indoor_temperature_setpoint: np.ndarray
        :param comfort_band: Maximum deviation from the setpoint in terms of degrees to define comfort.
        :type comfort_band: np.ndarray
        :param occupant_count: Current history of occupants
        :type occupant_count: np.ndarray
        :param time_steps: Simulation length
        :type time_steps: int 
        """
        def _align_yaxis(ax1: Axes, ax2: Axes):
            y1_lims = ax1.get_ylim()
            y2_lims = ax2.get_ylim()

            y1_frac = (0 - y1_lims[0]) / (y1_lims[1] - y1_lims[0])
            y2_frac = (0 - y2_lims[0]) / (y2_lims[1] - y2_lims[0])

            if y1_frac != y2_frac:
                span = y2_lims[1] - y2_lims[0]
                new_bottom = y2_lims[0] + (y2_frac - y1_frac) * span
                new_top = new_bottom + span
                ax2.set_ylim(new_bottom, new_top)

        # Current indoor/setpoint dry-bulb temperature
        ax.plot(range(len(indoor_dry_bulb_temperature)), indoor_dry_bulb_temperature, linewidth=3.0, label='Indoor', color='orange')
        ax.plot(range(len(indoor_temperature_setpoint)), indoor_temperature_setpoint, linestyle='--', linewidth=1.5, label='Setpoint', color='green')

        # Setpoint and comfort band
        ax.fill_between(
            range(time_steps),
            indoor_temperature_setpoint + comfort_band,
            indoor_temperature_setpoint - comfort_band,
            color='g',
            alpha=0.15,
            label='Comfort band',
        )
        ax.set_ylabel('[°C]', fontsize=15)
        # ax.legend(ncols=3, bbox_to_anchor=(0.825, 1.15), fontsize=15)

        # Energy from battery
        ax_twin = ax.twinx()
        ax_twin.bar(range(len(occupant_count)), occupant_count, color='xkcd:cerulean')
        ax_twin.set_ylabel('Occupant Count [n]', fontsize=15)
        ax_twin.yaxis.label.set_color('xkcd:cerulean')
        
        # Aligning plots
        ax.set_ylim(bottom=0)
        ax_twin.set_ylim(top=ax_twin.get_ylim()[1]*2)
        _align_yaxis(ax, ax_twin)
        ax.grid('on')

    @staticmethod
    def render_device_control(ax: Axes, thermal_demand: np.ndarray, energy_from_battery: np.ndarray, time_steps: int):
        """
        Render the current device control.

        Parameters
        ----------
        :param ax: `matplotlib.Axes`
        :type: Axes
        :param thermal_demand: Current thermal demand history due to MSHP control.
        :type thermal_demand: np.ndarray
        :param energy_from_battery: Current thermal battery energy balance evolution.
        :type energy_from_battery: np.ndarray
        :param time_steps: Simulation length
        :type time_steps: int 
        """

        def _align_yaxis(ax1: Axes, ax2: Axes):
            y1_lims = ax1.get_ylim()
            y2_lims = ax2.get_ylim()

            y1_frac = (0 - y1_lims[0]) / (y1_lims[1] - y1_lims[0])
            y2_frac = (0 - y2_lims[0]) / (y2_lims[1] - y2_lims[0])

            if y1_frac != y2_frac:
                span = y2_lims[1] - y2_lims[0]
                new_bottom = y2_lims[0] + (y2_frac - y1_frac) * span
                new_top = new_bottom + span
                ax2.set_ylim(new_bottom, new_top)

        # Thermal demand 
        ax.plot(range(len(thermal_demand)), thermal_demand, color='xkcd:soft blue')
        ax.fill_between(
            range(len(thermal_demand)),
            np.zeros_like(thermal_demand),
            thermal_demand,
            color='xkcd:soft blue',
            alpha=0.2
        )
        ax.set_ylabel('Thermal Load [kWh]', fontsize=15)
        ax.yaxis.label.set_color('xkcd:soft blue')

        # Energy from battery
        ax_twin = ax.twinx()
        colors = np.where(energy_from_battery >= 0, 'red', 'green')
        battery_signal = np.abs(energy_from_battery)
        ax_twin.bar(range(len(battery_signal)), battery_signal, color=colors)
        ax_twin.set_ylabel('Thermal Battery (Dis)Charge [kWh]', fontsize=13)

        # Aligning plots
        _align_yaxis(ax, ax_twin)
        ax.plot(np.zeros(time_steps), color='black', linestyle='--')
        ax.grid('on')

    @staticmethod
    def render_mshp_control(
        ax: Axes,
        mshp_signal: np.ndarray,
        time_steps: int
    ):
        """
        Render heat pump source utilization.

        Parameters
        ----------
        :param ax: `matplotlib.Axes`
        :type: Axes
        :param mshp_signal: Thermal source utilization history.
        :type mshp_signal: np.ndarray
        :param time_steps: Simulation length
        :type time_steps: int 
        """
        signal = np.clip(mshp_signal, 0, 1)
        # Heat Pump signal
        ax.plot(np.zeros(time_steps)+0.5, color='black', linestyle='--')
        ax.plot(range(len(signal)), signal, linewidth=2.0, color='xkcd:orange')
        ax.fill_between(
            range(time_steps),
            np.zeros(time_steps)+0.5,
            np.ones(time_steps),
            color='xkcd:light purple',
            alpha=0.1,
            label='Air'
        )
        ax.fill_between(
            range(time_steps),
            np.zeros(time_steps)+0.5,
            np.zeros(time_steps),
            color='xkcd:baby blue',
            alpha=0.1,
            label='Water'
        )
        # ax.set_ylabel('Source Signal', fontsize=15)
        ax.grid('on')

    @staticmethod
    def render_battery_control(
        ax: Axes, 
        energy_from_battery: np.ndarray,
        electricity_pricing: np.ndarray,
        time_steps: int
    ):
        """
        Render battery control against electricity pricing.
        
        Parameters
        ----------
        :param ax: `matplotlib.Axes`
        :type: Axes
        :param energy_from_battery: Current thermal battery energy balance evolution.
        :type energy_from_battery: np.ndarray
        :param elecricity_pricing: evolution of the price of electrical enegery consumption.
        :type elecricity_pricing: np.ndarray
        :param time_steps: Simulation length
        :type time_steps: int 
        """
        # Electricity pricing 
        ax.plot(range(len(electricity_pricing)), electricity_pricing, color='xkcd:royal blue')
        ax.set_ylabel('Electricity Pricing [€/kWh]', fontsize=15)
        ax.yaxis.label.set_color('xkcd:royal blue')
        
        # Energy from battery
        ax_twin = ax.twinx()
        colors = np.where(energy_from_battery >= 0, 'red', 'green')
        battery_signal = np.abs(energy_from_battery)
        ax_twin.bar(range(len(battery_signal)), battery_signal, color=colors)
        ax_twin.set_ylabel('Thermal Battery (Dis)Charge [kWh]', fontsize=13)
        
        # Aligning plots
        ax.set_ylim(bottom=0.0)
        ax.plot(np.zeros(time_steps), color='black', linestyle='--')
        ax.grid('on')
                    

class KPIFunctions:
    """
    Cost and flexibility functions to evaluate control performance.
    """
    
    @staticmethod
    def ramping(net_electricity_consumption: Union[np.ndarray, List[float]]) -> np.ndarray:
        """
        Compute the rolling sum of absolute difference in net electric consumption between consecutive time steps.

        Parameters
        ----------
        :param net_electricity_consumption: Electricity consumption time series.
        :type net_electricity_consumption: Union[np.ndarray, List[float]]

        Returns
        ----------
        :return: Ramping cost time series.
        :rtype: np.ndarray
        """ 

        # Compute ramoing between consecutive time steps
        data = pd.DataFrame({'net_electricity_consumption':np.asarray(net_electricity_consumption, dtype=np.float32)})
        data['ramping'] = data['net_electricity_consumption'] - data['net_electricity_consumption'].shift(1)

        # Avoid down ramping
        data['ramping'] = data['ramping'].clip(lower=0)

        # Compute rolling sum of ramping
        data['ramping'] = data['ramping'].rolling(window=data.shape[0],min_periods=1).sum()        
        return data['ramping'].to_numpy(dtype=np.float32)
    
    @staticmethod
    def peak(net_electricity_consumption: Union[np.ndarray, List[float]], window: int=24) -> np.ndarray:
        """
        Compute the average net electricity consumption peak over a specified `window`.

        Parameters
        ----------
        :param net_electricity_consumption: Electricity consumption time series.
        :type net_electricity_consumption: Union[np.ndarray, List[float]]
        :param window: Period window/time steps to find peaks (default is 24).
        :type window: int
            
        Returns
        -------
        :return: average peak over `window` cost.
        :rtype: np.ndarray
        """

        # Group data by window
        data = pd.DataFrame({'net_electricity_consumption':np.asarray(net_electricity_consumption, dtype=np.float32)})
        data['group'] = (data.index/window).astype(int)
        data = data.groupby(['group'])[['net_electricity_consumption']].max()

        # Compute the rolling mean of peak electricity consumption
        data['net_electricity_consumption'] = data['net_electricity_consumption'].rolling(window=data.shape[0],min_periods=1).mean()        
        return data['net_electricity_consumption'].to_numpy(dtype=np.float32)

    @staticmethod
    def electricity_consumption(net_electricity_consumption: Union[np.ndarray, List[float]], window: int=1) -> np.ndarray:
        """
        Compute the rolling statistics about electricity consumption.

        Parameters
        ----------
        :param net_electricity_consumption: Electricity consumption time series.
        :type net_electricity_consumption: Union[np.ndarray, List[float]]
        :param window: Period window to compute statistics (default is 1 - hourly window)
        :type window: int
            
        Returns
        ----------
        :return: cumulative electricity consumption cost time-series.
        :rtype: np.ndarray

        NOTE
        ----------
        Considers also negative net electricity consumption cases representing the export 
        of electical energy to the grid.
        """

        # Reshape w.r.t. window size
        N = len(net_electricity_consumption)
        net_electricity_consumption = net_electricity_consumption.reshape(N // window, window)

        # Compute statistics
        tot_electricity_consumption = net_electricity_consumption.sum(axis=1)       
        return (
            tot_electricity_consumption.sum(dtype=net_electricity_consumption.dtype),
            tot_electricity_consumption.mean(dtype=net_electricity_consumption.dtype)
        )
    
    @staticmethod
    def cost(cost: Union[np.ndarray, List[float]], window: int=1) -> np.ndarray:
        """
        Copmute the rolling sum of monetary costs/earnings due to importing/exporting electricity consumption.

        Parameters
        ----------
        :param cost: Monetary costs time series.
        :type cost: Union[np.ndarray, List[float]]
        :param window: Period window to compute statistics (default is 1 - hourly window)
        :type window: int
            
        Returns
        ----------
        :return: cumulative monetary costs time-series.
        :rtype: np.ndarray

        NOTE
        ----------
        Considers also negative net electricity consumption cases representing the export 
        of electical energy to the grid.
        """

        # Reshape w.r.t. window size
        N = len(cost)
        cost = cost.reshape(N // window, window)

        # Compute statistics
        tot_electricity_consumption = cost.sum(axis=1)       
        return (
            tot_electricity_consumption.sum(dtype=cost.dtype),
            tot_electricity_consumption.mean(dtype=cost.dtype)
        )
    
    @staticmethod
    def source_utilization(
        thermal_demand: Union[np.ndarray, List[float]], 
        energy_balance: Union[np.ndarray, List[float]], 
        source_history: Union[np.ndarray, List[float]]
    ) -> Tuple[float]:
        """
        Compute the fraction of the total thermal energy generated by the heat pump sourced from each thermal source.

        Parameters
        ----------
        :param thermal_demand: Thermal load input in the building.
        :type thermal_demand: Union[np.ndarray, List[float]]
        :param energy_balance: Thermal tenergy (dis)charged (from)to the thermal battery.
        :type energy_balance: Union[np.ndarray, List[float]]
        :param source_history: Source historical usage.
        :type source_history: Union[np.ndarray, List[float]]

        Returns
        ----------
        :return: the fraction of the total thermal energy generated sourcing form each thermal source.
        :rtype: Tuple[float]
        """
        # Convert to NumPy arrays
        thermal_demand = np.asarray(thermal_demand, dtype=np.float32)
        energy_balance = np.asarray(energy_balance, dtype=np.float32)
        source_history = np.asarray(source_history, dtype=np.float32)

        # Total generated thermal energy
        thermal_energy = thermal_demand + energy_balance
        thermal_energy[thermal_energy < 0.0] = 0.0
        total_energy = max(thermal_energy.sum().item(), 1e-6)

        # Source-specific thermal energy
        air_energy = np.where(source_history == 1, thermal_energy, 0.0)
        water_energy = np.where(source_history == -1, thermal_energy, 0.0)

        # Compute fractions
        air_frac = air_energy.sum().item() / total_energy
        water_frac = water_energy.sum().item() / total_energy

        return air_frac, water_frac

    
    @staticmethod
    def discomfort(
        indoor_dry_bulb_temperature: Union[np.ndarray, List[float]], 
        occupant_count: Union[np.ndarray, List[float]],
        indoor_dry_bulb_setpoint: Union[np.ndarray, List[float]], 
        comfort_band: Union[float, np.ndarray, List[float]]
    ) -> Tuple[np.ndarray]:        
        """
        Compute the rolling discomfort percentage and minimum, maximum and average temperature delta.

        Parameters
        ----------
        :param indoor_dry_bulb_temperature: Indoor temperature time-series.
        :type indoor_dry_bulb_temperature: Union[np.ndarray, List[float]]
        :param indoor_dry_bulb_setpoint: Indoor temperature set point time-series.
        :type indoor_dry_bulb_setpoint: Union[np.ndarray, List[float]]
        :param comfort_band: Maximum difference between indoor temperature and setpoint to define comfort.
        :type comfort_band: Union[float, np.ndarray, List[float]]
        """

        # Prepare data
        data = pd.DataFrame({
            'indoor_dry_bulb_temperature': np.asarray(indoor_dry_bulb_temperature, dtype=np.float32),
            'occupant_count': np.asarray(occupant_count, dtype=np.float32),
            'indoor_dry_bulb_setpoint': np.asarray(indoor_dry_bulb_setpoint, dtype=np.float32),
            'comfort_band': comfort_band
        })

        # Compute indoor temperature delta
        data['temperature_delta'] = (data['indoor_dry_bulb_temperature'] - data['indoor_dry_bulb_setpoint']).abs()
        data['hot_temperature_delta'] = data['indoor_dry_bulb_temperature'] - data['indoor_dry_bulb_setpoint']
        data['cold_temperature_delta'] = data['indoor_dry_bulb_setpoint'] - data['indoor_dry_bulb_temperature']

        # Focus in occupied timesteps
        data.loc[data['occupant_count'] == 0.0, ['temperature_delta', 'hot_temperature_delta', 'cold_temperature_delta']] = 0.0

        # Compute discomfort over occupied scenarios
        data['discomfort'] = 0
        data.loc[data['temperature_delta'] > data['comfort_band'], 'discomfort'] = 1
        data['discomfort'] = data['discomfort'].rolling(window=data.shape[0],min_periods=1).sum() / data.loc[data['occupant_count'] > 0.0].shape[0]

        # Hot/cold temperature deltas
        data.loc[data['hot_temperature_delta'] <= 0.0, 'hot_temperature_delta'] = 0.0
        data.loc[data['cold_temperature_delta'] <= 0.0, 'cold_temperature_delta'] = 0.0

        # Compute minimum, maximum and average rolling temperature delta
        data['min_temperature_delta'] = data['temperature_delta'].rolling(window=data.shape[0], min_periods=1).min()
        data['max_temperature_delta'] = data['temperature_delta'].rolling(window=data.shape[0], min_periods=1).max()
        data['avg_temperature_delta'] = data['temperature_delta'].rolling(window=data.shape[0], min_periods=1).mean()
        data['avg_hot_temperature_delta'] = data['hot_temperature_delta'].rolling(window=data.shape[0], min_periods=1).sum() / data[data['hot_temperature_delta'] > 0.0].shape[0]
        data['avg_cold_temperature_delta'] = data['cold_temperature_delta'].rolling(window=data.shape[0], min_periods=1).sum() / data[data['cold_temperature_delta'] > 0.0].shape[0]

        # Fill NaN values
        data['avg_hot_temperature_delta'] = data['avg_hot_temperature_delta'].fillna(value=0.0)
        data['avg_cold_temperature_delta'] = data['avg_cold_temperature_delta'].fillna(value=0.0)

        return (
            data['discomfort'].to_numpy(dtype=np.float32),
            data['min_temperature_delta'].to_numpy(dtype=np.float32),
            data['max_temperature_delta'].to_numpy(dtype=np.float32),
            data['avg_temperature_delta'].to_numpy(dtype=np.float32),
            data['avg_hot_temperature_delta'].to_numpy(dtype=np.float32),
            data['avg_cold_temperature_delta'].to_numpy(dtype=np.float32),
        )        