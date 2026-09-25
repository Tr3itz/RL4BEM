import wandb
import optuna
import numpy as np
from stable_baselines3.common.monitor import Monitor 
from stable_baselines3.common.callbacks import BaseCallback, EvalCallback
from tabulate import tabulate

from collections import defaultdict, deque
from typing import Dict, Any

from livinglab.envs import LivingLabEnv
from livinglab.utils.wrappers import NormalizedSpaceWrapper


ENTRY_HYPERPARAMS: Dict[str, Any] = {
    'PPO': {
        'learning_rate': 3e-4,
        'n_steps': 2048,
        'batch_size': 64,
        'n_epochs': 40,
        'gamma': 0.99,
        'gae_lambda': 0.95,
        'clip_range': 0.2,
        'ent_coef': 1e-8,
        'vf_coef': 0.001,
        'max_grad_norm': 40.0,
        'target_kl':0.02
    },
    'SAC': {
        'learning_rate': 3e-4,
        'buffer_size': 150000,
        'learning_starts': 11040,
        'batch_size': 256,
        'tau': 0.005,
        'gamma': 0.99,
        'target_entropy_scale': 1,
        'train_freq': 1,
        'gradient_steps': 1,
        'target_update_interval': 1,
    }
}

READABLE_KPIS = {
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
}


class KPICallback(BaseCallback):
    def __init__(self, verbose: int=0, wandb: bool=True, window_len: int=100):
        super().__init__(verbose)

        # Wandb logging
        self.wandb = wandb
        self.log_fn = lambda x: sum(x)/len(x)

        # Episodic info
        self.ep_count = 0
        self.ep_rewards = deque(maxlen=window_len)
        self.ep_lengths = deque(maxlen=window_len)

        # KPIs info
        self.kpis_h = defaultdict(lambda: deque(maxlen=window_len))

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
                key = READABLE_KPIS[k]
                table.append([key, f"{f'{v*100:.2f}' if k == 'discomfort' else v}"])
                self.kpis_h[k].append(v)                
                wandb_log.update({f'KPIs/{key}': self.log_fn(self.kpis_h[k])})

            # Log to wandb   
            if self.wandb:         
                wandb.log(data=wandb_log, step=self.ep_count)

            # Log to terminal
            print(
                f"{'#'*30}\nEPISODE {self.ep_count}" +
                f"\n - Reward: {ep_info['r']}"       +
                f"\n - Length: {ep_info['l']}"
            )
            print(tabulate(table, headers=['KPI', 'Value'], tablefmt='pretty', colalign=('left', 'left')))

            # Update episode count
            self.ep_count += 1

        return True


class OptunaEvalCallback(EvalCallback):
    """
    EvalCallback specialized for Optuna + custom metrics:
      - Reports the evaluation reward to the Optuna trial after every
        evaluation, and stops training early if the trial should be pruned.
      - Collects your custom env metrics during evaluation episodes (via the
        same `_log_success_callback` hook SB3 uses internally to detect
        `info["is_success"]`) and logs them to WandB under `eval_env_metrics/`,
        separate from the training-time `env_metrics/` logged by
        CustomMetricsCallback.
    """

    def __init__(
        self,
        eval_env,
        eval_freq: int,
        n_eval_episodes: int,
        trial: optuna.Trial=None,
        deterministic: bool=True,
        wandb: bool=True,
        verbose: int=0,
    ):
        super().__init__(
            eval_env,
            n_eval_episodes=n_eval_episodes,
            eval_freq=eval_freq,
            deterministic=deterministic,
            verbose=verbose,
        )
        self.trial = trial
        self.wandb = wandb
        self.eval_idx = 0
        self.ep_count = 0
        self.is_pruned = False
        self.last_mean_kpis = {}
        self._eval_kpis_buffers = {key: [] for key in READABLE_KPIS.keys()}

    def _log_success_callback(self, locals_: Dict[str, Any], globals_: Dict[str, Any]) -> None:
        super()._log_success_callback(locals_, globals_)

        info = locals_['info']
        done = locals_['done']

        if done:
            kpis = info['kpis']
            for key, value in kpis.items():
                self._eval_kpis_buffers[key].append(value)

    def _on_step(self) -> bool:
        continue_training = super()._on_step()

        if self.eval_freq > 0 and self.n_calls % self.eval_freq == 0:
            log_dict = {}
            for key, values in self._eval_kpis_buffers.items():
                avg = float(np.mean(values))
                self.last_mean_kpis.update({f'Final/{READABLE_KPIS[key]}': avg})
                log_dict[f'Eval/{READABLE_KPIS[key]}'] = avg
                self._eval_kpis_buffers[key] = []
            
            if self.wandb:
                wandb.log(log_dict, step=self.ep_count)

            self.eval_idx += 1
            if self.trial is not None:
                self.trial.report(self.last_mean_reward, self.eval_idx)
                if self.trial.should_prune():
                    self.is_pruned = True
                    return False

        # Update episode count for logging
        if self.locals['dones'][0]:
            self.ep_count += 1

        return continue_training


def make_env(env_cfgs: Dict[str, Any], update: Dict[str, Any]={}):
    base_env = LivingLabEnv.from_json(config=env_cfgs, update=update)
    env = NormalizedSpaceWrapper(env=base_env)
    return Monitor(env)