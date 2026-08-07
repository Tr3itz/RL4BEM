import numpy as np
from calendar import isleap
from typing import Mapping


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
        # TODO: implement cross-year simulation
        assert start_year == end_year, f'Cross-year simulation has not been implemented, yet.'

        # Regular or leap year
        key = 'regular' if not isleap(start_year) else 'leap'
        dpm = DAYS_PER_MONTH[key]

        # One month simulation
        if start_month == end_month:
            return (end_day - start_day + 1) * 24

        # Duration in days
        days_period = dpm[start_month-1:end_month+1]
        days_period[0] = days_period[0] - start_day + 1
        days_period[-1] = end_day
        total_days = days_period.sum()

        return total_days * 24
        