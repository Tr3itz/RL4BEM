# Utils
from gymnasium.spaces import Space
from abc import ABC, abstractmethod
from typing import Any, Mapping

# RL4BEM imports
from rl4bem.base import Environment


class Device(Environment, ABC):
    """
    Device base class.

    Parameters
    ----------
    :param **kwargs: Keyword arguments to initialize `rl4bem.base.Environment`.
    :type **kwargs: Mapping[str, Any]
    """
    def __init__(self, **kwargs: Mapping[str, Any]):
        super().__init__(**kwargs)

    @abstractmethod
    def get_metadata(self) -> Mapping[str, Any]:
        """
        Get static information of the device.

        Returns
        ----------
        :return: a dictionary with static information of the device.
        :rtype: Mapping[str, Any]
        """
        pass


class ControllableDevice(Device, ABC):
    """
    Device controlled by agents.

    Parameters
    ----------
    :param efficiency: Device technincal efficiency.
    :type efficiency: float
    :param **kwargs: Keyword arguments to initialize `rl4bem.base.Environment`.
    :type **kwargs: Mapping[str, Any]
    """
    def __init__(self, efficiency: float, **kwargs):
        super().__init__(**kwargs)

        # Device technical efficiency
        self.efficiency = efficiency

    @property
    @abstractmethod
    def action_space(self) -> Space:
        """Portion of the action space related to the device."""
        pass

    @property
    def efficiency(self) -> float:
        return self._efficiency

    @efficiency.setter
    def efficiency(self, val: float):
        assert val > 0, f"Invalid device technical efficiency {val}. Must be > 0."
        self._efficiency = val

    @abstractmethod
    def get_metadata(self):
        return {
            'efficiency': self._efficiency
        }