import wandb
import optuna
from stable_baselines3.common.callbacks import BaseCallback

from tabulate import tabulate
from collections import defaultdict, deque

from livinglab.envs.livinglab_env import LivingLabEnv


class LivingLabCallback(BaseCallback):
    def __init__(
            self,
            window_len: int=100,
            eval_env: LivingLabEnv=None,
            eval_freq: int=0,
            hpo_trial: optuna.Trial=None,
            verbose: int=0,
            wandb: bool=True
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
        }
        assert not (eval_freq > 0 and eval_env is None), "No environment is provided for evaluation."
        assert not (eval_freq == 0 and hpo_trial is not None), "Trying to set an Optuna trial without evaluation."

        # Evaluation info
        self.eval_env = eval_env
        self.eval_freq = eval_freq
        self.hpo_trial = hpo_trial
        self.is_pruned = False
        self.eval_idx = 0

        # Wandb logging
        self.wandb = wandb
        self.log_fn = lambda x: sum(x)/len(x)

        # Episodic info
        self.ep_count = 0
        self.ep_rewards = deque(maxlen=window_len)
        self.ep_lengths = deque(maxlen=window_len)

        # KPIs info
        self.kpis_h = defaultdict(lambda: deque(maxlen=window_len))
        self.last_eval_kpis = {}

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

            # Retrieve KPIs
            kpis = info['kpis']
            for k, v in kpis.items():
                key = self.READABLE_KPIS[k]
                table.append([key, f"{f'{v*100:.2f}' if k == 'discomfort' else v}"])
                self.kpis_h[k].append(v)                
                wandb_log.update({f'KPIs/{key}': self.log_fn(self.kpis_h[k])})

            # Log to wandb   
            if self.wandb:         
                wandb.log(data=wandb_log, step=self.ep_count)

            # Log to terminal
            print(
                f"{'#'*70}\nEPISODE {self.ep_count}" +
                f"\n - Reward: {ep_info['r']}"       +
                f"\n - Length: {ep_info['l']}"
            )
            print(tabulate(table, headers=['KPI', 'Value'], tablefmt='pretty', colalign=('left', 'left')))

            # Update episode count
            self.ep_count += 1

        # Evaluation
        if self.eval_freq > 0 and self.n_calls % self.eval_freq == 0:
            eval_info = self.eval_env.evaluate(policy=self.model)
            reward = eval_info['reward']
            kpis = eval_info['kpis']

            # Logging artifacts
            table = []
            wandb_log = {}

            # Retrieve evaluation KPIs
            for k, v in kpis.items():
                key = self.READABLE_KPIS[k]
                table.append([key, f"{f'{v*100:.2f}' if k == 'discomfort' else v}"])           
                wandb_log.update({f'Eval/{key}': v})
                self.last_eval_kpis.update({f'Final/{key}': v})
            
            # Log to wandb   
            if self.wandb:         
                wandb.log(data=wandb_log, step=self.ep_count)

            # Log to terminal
            print(f'\nEVALUATION')
            print(tabulate(table, headers=['KPI', 'Value'], tablefmt='pretty', colalign=('left', 'left')))

            # Update optuna
            self.eval_idx += 1
            if self.hpo_trial is not None:
                self.hpo_trial.report(reward['sum'], self.eval_idx)
                if self.hpo_trial.should_prune():
                    self.is_pruned = True
                    return False

        return True