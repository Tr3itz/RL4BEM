import numpy as np
import pandas as pd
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
            days_period = dpm[start_month-1:end_month]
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
    def cost(cost: Union[np.ndarray, List[float]]) -> np.ndarray:
        """
        Copmute the rolling sum of monetary costs/earnings due to importing/exporting electricity consumption.

        Parameters
        ----------
        :param cost: Monetary costs time series.
        :type cost: Union[np.ndarray, List[float]]
            
        Returns
        ----------
        :return: cumulative monetary costs time-series.
        :rtype: np.ndarray

        NOTE
        ----------
        Considers also negative net electricity consumption cases representing the export 
        of electical energy to the grid.
        """

        data = pd.DataFrame({'cost':np.asarray(cost, dtype=np.float32)})
        data['cost'] = data['cost'].rolling(window=data.shape[0],min_periods=1).sum()
        
        return data['cost'].to_numpy(dtype=np.float32)
    
    @staticmethod
    def carbon_emissions(carbon_emissions: Union[np.ndarray, List[float]]) -> np.ndarray:
        """
        Copmute the rolling sum of carbon emissions due to electricity import from the grid.

        Parameters
        ----------
        :param carbon_emissions: Carbon emissions time series.
        :type carbon_emissions: Union[np.ndarray, List[float]]
            
        Returns
        ----------
        :return: cumulative carbon emissions cost time-series.
        :rtype: np.ndarray
        """

        # Clip only positive values
        data = pd.DataFrame({'carbon_emissions':np.asarray(carbon_emissions, dtype=np.float32).clip(min=0)})
        data['carbon_emissions'] = data['carbon_emissions'].rolling(window=data.shape[0],min_periods=1).sum()
        
        return data['carbon_emissions'].to_numpy(dtype=np.float32)
    
    @staticmethod
    def discomfort(indoor_dry_bulb_temperature: Union[np.ndarray, List[float]], indoor_dry_bulb_setpoint: Union[np.ndarray, List[float]], comfort_band: Union[float, np.ndarray, List[float]]) -> Tuple[np.ndarray]:        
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
            'indoor_dry_bulb_setpoint': np.asarray(indoor_dry_bulb_setpoint, dtype=np.float32),
            'comfort_band': comfort_band
        })

        # Compute indoor temperature delta
        data['temperature_delta'] = (data['indoor_dry_bulb_temperature'] - data['indoor_dry_bulb_setpoint']).abs()
        data['hot_temperature_delta'] = data['indoor_dry_bulb_temperature'] - data['indoor_dry_bulb_setpoint']
        data['cold_temperature_delta'] = data['indoor_dry_bulb_setpoint'] - data['indoor_dry_bulb_temperature']

        # Compute discomfort over occupied scenarios
        data['discomfort'] = 0
        data.loc[data['temperature_delta'] > data['comfort_band'], 'discomfort'] = 1
        data['discomfort'] = data['discomfort'].rolling(window=data.shape[0],min_periods=1).sum()/data.shape[0]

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