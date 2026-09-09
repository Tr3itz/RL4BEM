"""
Hyperparameter search for an SB3 algorithm with Optuna, seeded from entry-point
hyperparameters, with per-trial WandB logging of both SB3 training metrics and
custom metrics measured inside the environment.

Install:
    pip install stable-baselines3 optuna wandb coolname gymnasium

Run:
    python hpo_search.py --n-trials 100 --n-timesteps 200000
"""

import argparse
from typing import Any, Dict

import numpy as np
import optuna
import wandb
import stable_baselines3 as sb3
import warnings; warnings.filterwarnings('ignore')
from collections import defaultdict, deque
from tabulate import tabulate
from optuna.pruners import MedianPruner
from optuna.samplers import TPESampler
from stable_baselines3.common.callbacks import BaseCallback, EvalCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.monitor import Monitor
from wandb.integration.sb3 import WandbCallback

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
    def __init__(self, verbose: int=0, window_len: int=100):
        super().__init__(verbose)

        # Wandb logging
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


class TrialEvalCallback(EvalCallback):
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
        trial: optuna.Trial,
        eval_freq: int,
        n_eval_episodes: int,
        deterministic: bool = True,
        verbose: int = 0,
    ):
        super().__init__(
            eval_env,
            n_eval_episodes=n_eval_episodes,
            eval_freq=eval_freq,
            deterministic=deterministic,
            verbose=verbose,
        )
        self.trial = trial
        self.eval_idx = 0
        self.ep_count = 0
        self.is_pruned = False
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
                log_dict[f'Eval/{key}'] = float(np.mean(values))
                self._eval_kpis_buffers[key] = []
            wandb.log(log_dict, step=self.ep_count)

            self.eval_idx += 1
            self.trial.report(self.last_mean_reward, self.eval_idx)
            if self.trial.should_prune():
                self.is_pruned = True
                return False

        # Update episode count for logging
        if self.locals['dones'][0]:
            self.ep_count += 1

        return continue_training


def make_env(env_cfgs: Dict[str, Any]):
    base_env = LivingLabEnv.from_json(config=env_cfgs)
    env = NormalizedSpaceWrapper(env=base_env)
    return Monitor(env)


def sample_ppo_params(trial: optuna.Trial, env_metadata: Dict[str, Any]) -> Dict[str, Any]:
    return {
        'learning_rate': trial.suggest_float('learning_rate', 1e-5, 1e-3, log=True),
        'n_steps': trial.suggest_categorical('n_steps', [512, 1024, 2048, 4096, 8192]),
        'batch_size': trial.suggest_categorical('batch_size', [32, 64, 128, 256]),
        'n_epochs': trial.suggest_int('n_epochs', 3, 40),
        'gamma': trial.suggest_float('gamma', 0.9, 0.9999, log=True),
        'gae_lambda': trial.suggest_float('gae_lambda', 0.8, 0.999),
        'ent_coef': trial.suggest_float('ent_coef', 1e-8, 0.1, log=True),
        'vf_coef': trial.suggest_float('vf_coef', 1e-4, 1.0, log=True),
        'max_grad_norm': trial.suggest_float('max_grad_norm', 1e-4, 1.0, log=True),
        'clip_range': trial.suggest_float('clip_range', 0.1, 0.5),
        'target_kl': trial.suggest_float('target_kl', 0.01, 0.05, log=True),
    }


def objective(trial: optuna.Trial, args: argparse.Namespace) -> float:
    train_env = make_vec_env(make_env, env_kwargs={'env_cfgs': args.train_config_path}, n_envs=1, seed=args.seed)
    eval_env = make_vec_env(make_env, env_kwargs={'env_cfgs': args.eval_config_path}, n_envs=1, seed=args.seed)
    metadata = train_env.get_attr('env_metadata')[0]
    
    hyperparams = sample_ppo_params(trial, env_metadata=None)

    run_name = f"{args.study_name}-trial{trial.number}"

    run = wandb.init(
        project=args.project,
        entity=args.entity,
        name=run_name,
        group=args.group,
        config={**hyperparams, "trial_number": trial.number},
        reinit=True,
    )

    agent = getattr(sb3, args.algo, None)
    assert agent is not None, f"Invalid algorithm {args.algo}. Must be in {sb3.__all__}."
    model = agent(
        "MlpPolicy",
        train_env,
        seed=args.seed,
        verbose=0,
        **hyperparams,
    )

    n_timesteps = metadata['episode_length']*args.n_train_episodes
    eval_callback = TrialEvalCallback(
        eval_env,
        trial=trial,
        n_eval_episodes=args.n_eval_episodes,
        eval_freq=max(n_timesteps // args.n_evaluations, 1),
        deterministic=True,
        verbose=0,
    )
    wandb_callback = WandbCallback(gradient_save_freq=0, model_save_path=None, verbose=0)
    custom_callback = KPICallback()

    try:
        model.learn(
            total_timesteps=n_timesteps,
            callback=[eval_callback, wandb_callback, custom_callback],
        )
    except (AssertionError, ValueError) as exc:
        wandb.log({"trial_failed": 1})
        run.finish()
        raise optuna.exceptions.TrialPruned(str(exc))
    finally:
        train_env.close()
        eval_env.close()

    mean_reward = eval_callback.best_mean_reward

    if eval_callback.is_pruned:
        run.finish()
        raise optuna.exceptions.TrialPruned()

    wandb.log({"Trials/mean_reward": mean_reward}, step=args.n_train_episodes)
    run.finish()

    return mean_reward


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Hyperparameter search for RL algorithms")

    # LivingLabEnv
    parser.add_argument('--study_name', type=str, nargs='?')
    parser.add_argument('--train_config_path', type=str, default='../config/no_battery/train/heating_15min_step.json', help="Path to JSON configuration file")
    parser.add_argument('--eval_config_path', type=str, default='../config/no_battery/eval/heating_15min_step.json', help="Path to JSON configuration file")

    # RL
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--algo', type=str, default='PPO')
    parser.add_argument('--n_trials', type=int, default=100)
    parser.add_argument('--n_train_episodes', type=int, default=500)
    parser.add_argument('--n_envs', type=int, default=4)
    parser.add_argument('--n_evaluations', type=int, default=5)
    parser.add_argument('--n_eval_episodes', type=int, default=10)
    parser.add_argument('--n_jobs', type=int, default=1)
    parser.add_argument('--storage',type=str, default=None, help="e.g. sqlite:///study.db")

    # Wandb logging
    parser.add_argument('--wandb', action='store_true', help="Wandb logging flag")
    parser.add_argument('--project', type=str, help="Wandb project")
    parser.add_argument('--entity', type=str, help="Wandb entity")
    parser.add_argument('--group', type=str, help="Wandb group")

    return parser.parse_args()


def main():
    args = parse_arguments()

    sampler = TPESampler(seed=args.seed)
    pruner = MedianPruner(n_startup_trials=5, n_warmup_steps=args.n_evaluations // 2)

    study = optuna.create_study(
        study_name=args.study_name,
        storage=args.storage,
        load_if_exists=True,
        direction="maximize",
        sampler=sampler,
        pruner=pruner,
    )

    # Trial 0 always evaluates entry point hyperparameters
    entry_point = ENTRY_HYPERPARAMS.get(args.algo, None)
    if entry_point is not None:
        study.enqueue_trial(entry_point)

    study.optimize(
        lambda trial: objective(trial, args),
        n_trials=args.n_trials,
        n_jobs=args.n_jobs,
    )

    print("\n=== Best trial ===")
    print(f"Value (mean reward): {study.best_trial.value}")
    print("Params:")
    for k, v in study.best_trial.params.items():
        print(f"  {k}: {v}")

    if args.storage:
        study.trials_dataframe().to_csv(f"{args.study_name}_results.csv", index=False)
        print(f"\nFull results saved to {args.study_name}_results.csv")


if __name__ == "__main__":
    main()