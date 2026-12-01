# Logging and HPO
import wandb
import optuna
from stable_baselines3.common.callbacks import BaseCallback

# Utils
from tabulate import tabulate
from collections import defaultdict, deque
from typing import Dict

# RL4BEM imports
from rl4bem.envs.livinglab_env import LivingLabEnv


class SB3Callback(BaseCallback):
    """
    Custom `stable_baselines3` callback.

    Parameters
    ----------
    :param eval_env: Optional evaluation environment.
    :type eval_env: LivingLabEnv
    :param eval_freq: Evaluation frequency as in the number of training timesteps within evaluations.
    :type eval_freq: int
    :param hpo_trial: Optional `optuna` trial fro hyperparameter optimization.
    :type hpo_trial: optuna.Trial
    :param window_len: Window for results logging.
    :type window_len: int
    :param wandb: Flag for Wandb logging.
    :type wandb: bool
    :param verbose: `BaseCallback` verbosity level.
    :type verbose: int
    """
    def __init__(
            self,
            eval_env: LivingLabEnv=None,
            eval_freq: int=0,
            hpo_trial: optuna.Trial=None,
            window_len: int=100,
            wandb: bool=True,
            verbose: int=0
        ):
        super().__init__(verbose)

        self.READABLE_KPIS = {
            'discomfort': 'Discomfort [%]',
            'min_indoor_dry_bulb_temperature_delta': 'Minimum Temperature Delta [°C]',
            'max_indoor_dry_bulb_temperature_delta': 'Maximum Temperature Delta [°C]',
            'avg_indoor_dry_bulb_temperature_delta': 'Average Temperature Delta [°C]',
            'avg_indoor_hot_dry_bulb_temperature_delta': 'Average Hot Temperature Delta [°C]',
            'avg_indoor_cold_dry_bulb_temperature_delta': 'Average Cold Temperature Delta [°C]',
            'ramping': 'Ramping [kWh]',
            'avg_daily_peak': 'Average Daily Peak [kWh]',
            'avg_global_peak': 'Average Global Peak [kWh]',
            'tot_electricity_consumption_cost': 'Total Electricity Consumption Cost [€/kWh]',
            'avg_hourly_electricity_consumption_cost': 'Average Hourly Electricity Consumption Cost [€/kWh]',
            'avg_daily_electricity_consumption_cost': 'Average Daily Electricity Consumption Cost [€/kWh]',
            'tot_electricity_consumption': 'Total Electricity Consumption [kWh]',
            'avg_hourly_electricity_consumption': 'Average Hourly Electricity Consumption [kWh]',
            'avg_daily_electricity_consumption': 'Average Daily Electricity Consumption [kWh]',
            'tot_hp_consumption': 'Total Heat Pump Consumption [kWh]',
            'avg_hourly_hp_consumption': 'Average Hourly Heat Pump Consumption [kWh]',
            'avg_daily_hp_consumption': 'Average Daily Heat Pump Consumption [kWh]',
            'tot_thermal_load': 'Total Thermal Load [kWh]',
            'avg_hourly_thermal_load': 'Average Hourly Thermal Load [kWh]',
            'avg_daily_thermal_load': 'Average Daily Thermal Load [kWh]',
            'tot_energy_from_battery': 'Total Battery Energy Balance [kWh]',
            'avg_hourly_energy_from_battery': 'Average Hourly Battery Energy Balance [kWh]',
            'avg_daily_energy_from_battery': 'Average Daily Battery Energy Balance [kWh]',
            'air_energy_fraction': 'Air-source Thermal Energy Fraction [%]',
            'water_energy_fraction': 'Ground-source Thermal Energy Fraction [%]'
        }
        assert not (eval_freq > 0 and eval_env is None), "No environment is provided for evaluation."
        assert not (eval_freq == 0 and hpo_trial is not None), "Trying to set an Optuna trial without evaluation."

        # Evaluation info
        self.eval_env = eval_env
        self.eval_freq = eval_freq
        self.hpo_trial = hpo_trial
        self.eval_idx = 0
        self.eval_rewards = []

        # Wandb logging
        self.wandb = wandb
        self.log_fn = lambda x: sum(x)/len(x)

        # Episodic info
        self.ep_count = 0
        self.ep_rewards = deque(maxlen=window_len)
        self.ep_lengths = deque(maxlen=window_len)

        # KPIs info
        self.kpis_h = defaultdict(lambda: deque(maxlen=window_len))
        self.eval_kpis = []

    @property
    def is_pruned(self):
        return False if self.hpo_trial is None else self.hpo_trial.should_prune()

    @property
    def best_eval_reward(self) -> float:
        return max(self.eval_rewards)

    @property
    def last_eval_reward(self) -> float:
        return self.eval_rewards[-1]

    @property
    def last_eval_kpis(self) -> Dict[str, float]:
        kpis = self.eval_kpis[-1]
        return {f'Final/{k}': v for k, v in kpis.items()}

    def _on_step(self) -> bool:
        info = self.locals['infos'][0]
        if self.locals['dones'][0]:
            # Retrieve episodic info
            ep_info = info['episode']
            self.ep_rewards.append(ep_info['r'])
            self.ep_lengths.append(ep_info['l'])
            wandb_log = {
                'TotalEnvSteps': self.num_timesteps,
                'Training/EpReward': self.log_fn(self.ep_rewards),
                'Training/EpLength': self.log_fn(self.ep_lengths)
            }

            # Console table
            table = []

            # Retrieve Core KPIs
            core_kpis = info['kpis']['core']
            for k, v in core_kpis.items():
                key = self.READABLE_KPIS[k]
                table.append(["Core", key, f"{f'{v*100:.2f}' if k == 'discomfort' else f'{v:.2f}'}"])
                self.kpis_h[k].append(v)                
                wandb_log.update({f'Core KPIs/{key}': self.log_fn(self.kpis_h[k])})

            # Retrieve Zone KPIs
            zone_kpis = info['kpis']['zone']
            for tz, kpis in zone_kpis.items():
                for k, v in kpis.items():
                    key = self.READABLE_KPIS[k]
                    table.append([tz, key, f"{f'{v*100:.2f}' if k == 'discomfort' else f'{v:.2f}'}"])
                    self.kpis_h[f'{tz}_{k}'].append(v)
                    wandb_log.update({f'Zone KPIs/(Zone: {tz}) {key}': self.log_fn(self.kpis_h[f'{tz}_{k}'])})

            # Log to wandb   
            if self.wandb:         
                wandb.log(data=wandb_log, step=self.ep_count)

            # Log to terminal
            print(
                f"{'#'*70}\nEPISODE {self.ep_count}" +
                f"\n - Reward: {ep_info['r']}"       +
                f"\n - Length: {ep_info['l']}"
            )
            print(tabulate(table, headers=['Level', 'KPI', 'Value'], tablefmt='pretty', colalign=('left', 'left')))

            # Update episode count
            self.ep_count += 1

        # Evaluation
        if self.eval_freq > 0 and self.n_calls % self.eval_freq == 0:
            eval_info = self.eval_env.evaluate(
                policy=self.model, 
                extract_fn=lambda x: x[0], 
                deterministic=True
            )
            reward = eval_info['reward']['sum']
            self.eval_rewards.append(reward)

            # Logging artifacts
            table = []
            hr_kpis = {}

            # Retrieve Core KPIs
            for k, v in eval_info['kpis']['core'].items():
                key = self.READABLE_KPIS[k]
                table.append(["Core", key, f"{f'{v*100:.2f}' if k == 'discomfort' else f'{v:.2f}'}"])           
                hr_kpis.update({f'(Core) {key}': v})

            # Retrieve Zone KPIs
            for tz, kpis in eval_info['kpis']['zone'].items():
                for k, v in kpis.items():
                    key = self.READABLE_KPIS[k]
                    table.append([tz, key, f"{f'{v*100:.2f}' if k == 'discomfort' else f'{v:.2f}'}"])
                    hr_kpis.update({f'(Zone: {tz}) {key}': v})
            
            # Log to wandb
            self.eval_kpis.append(hr_kpis)
            if self.wandb:         
                wandb.log(data={f'Eval/{kpi}': v for kpi, v in hr_kpis.items()}, step=self.ep_count)

            # Log to terminal
            print(f'\nEVALUATION')
            print(tabulate(table, headers=['Level', 'KPI', 'Value'], tablefmt='pretty', colalign=('left', 'left')))

            # Update optuna
            self.eval_idx += 1
            if self.hpo_trial is not None:
                self.hpo_trial.report(reward, self.eval_idx)
                if self.is_pruned:
                    return False

        return True