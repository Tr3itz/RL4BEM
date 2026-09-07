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
from typing import Any, Tuple, Dict

import json
import numpy as np
import optuna
import wandb
from optuna.pruners import MedianPruner
from optuna.samplers import TPESampler
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, EvalCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.monitor import Monitor
from wandb.integration.sb3 import WandbCallback

from livinglab.envs import LivingLabEnv
from livinglab.utils.wrappers import NormalizedSpaceWrapper
from livinglab.utils.functions import UtilsFunctions, DAYS_PER_MONTH

# --------------------------------------------------------------------------- #
# 1. Config: swap in your own environment, algorithm and entry-point values
# --------------------------------------------------------------------------- #

ALGO = PPO  # swap for SAC / TD3 / DQN / etc.
ENV_ID = "YourCustomEnv-v0"  # must be registered, or replace make_env below

# The values you already know work reasonably well. These are enqueued as
# Optuna's first trial, so the search always evaluates your baseline first.
ENTRY_HYPERPARAMS: Dict[str, Any] = {
    'PPO': {
        "learning_rate": 3e-4,
        "n_steps": 2048,
        "batch_size": 64,
        "n_epochs": 10,
        "gamma": 0.99,
        "gae_lambda": 0.95,
        "ent_coef": 0.0,
        "clip_range": 0.2,
    },
}


class CustomMetricsCallback(BaseCallback):
    """
    Logs custom metrics your environment exposes, alongside SB3's own
    training metrics, to WandB every episode.

    Assumes your env's `step()` returns them in the `info` dict, e.g.:
        info = {"custom/energy_cost": ..., "custom/comfort_violation": ...}
    Adjust `metric_keys` (or the extraction logic) to match your env.
    """

    def __init__(self, metric_keys, verbose: int = 0):
        super().__init__(verbose)
        self.metric_keys = metric_keys
        self._episode_buffers = {k: [] for k in metric_keys}

    def _on_step(self) -> bool:
        infos = self.locals.get("infos", [])
        dones = self.locals.get("dones", [])

        for info, done in zip(infos, dones):
            for key in self.metric_keys:
                if key in info:
                    self._episode_buffers[key].append(info[key])

            if done:
                log_dict = {}
                for key, values in self._episode_buffers.items():
                    if values:
                        log_dict[f"env_metrics/{key}_mean"] = float(np.mean(values))
                        log_dict[f"env_metrics/{key}_last"] = float(values[-1])
                    self._episode_buffers[key] = []
                if log_dict:
                    wandb.log(log_dict, step=self.num_timesteps)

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
        custom_metric_keys,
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
        self.is_pruned = False
        self.custom_metric_keys = custom_metric_keys
        self._eval_metric_buffers = {k: [] for k in custom_metric_keys}

    def _log_success_callback(self, locals_: Dict[str, Any], globals_: Dict[str, Any]) -> None:
        # Keep SB3's own behaviour (tracks info["is_success"] if your env sets it).
        super()._log_success_callback(locals_, globals_)

        info = locals_["info"]
        for key in self.custom_metric_keys:
            if key in info:
                self._eval_metric_buffers[key].append(info[key])

    def _on_step(self) -> bool:
        continue_training = super()._on_step()

        # super()._on_step() only actually runs evaluate_policy() every
        # eval_freq calls - only log/report/prune on those calls.
        if self.eval_freq > 0 and self.n_calls % self.eval_freq == 0:
            log_dict = {}
            for key, values in self._eval_metric_buffers.items():
                if values:
                    log_dict[f"eval_env_metrics/{key}_mean"] = float(np.mean(values))
                self._eval_metric_buffers[key] = []
            if log_dict:
                wandb.log(log_dict, step=self.num_timesteps)

            self.eval_idx += 1
            self.trial.report(self.last_mean_reward, self.eval_idx)
            if self.trial.should_prune():
                self.is_pruned = True
                return False

        return continue_training


def make_env(env_cfgs: Dict[str, Any]):
    base_env = LivingLabEnv.from_json(config=env_cfgs)
    env = NormalizedSpaceWrapper(env=base_env)
    return Monitor(env)


def sample_ppo_params(trial: optuna.Trial) -> Dict[str, Any]:
    return {
        "learning_rate": trial.suggest_float("learning_rate", 1e-5, 1e-3, log=True),
        "n_steps": trial.suggest_categorical("n_steps", [512, 1024, 2048, 4096]),
        "batch_size": trial.suggest_categorical("batch_size", [32, 64, 128, 256]),
        "n_epochs": trial.suggest_int("n_epochs", 3, 20),
        "gamma": trial.suggest_float("gamma", 0.9, 0.9999, log=True),
        "gae_lambda": trial.suggest_float("gae_lambda", 0.8, 0.999),
        "ent_coef": trial.suggest_float("ent_coef", 1e-8, 0.1, log=True),
        "clip_range": trial.suggest_float("clip_range", 0.1, 0.4),
    }


def objective(trial: optuna.Trial, args: argparse.Namespace) -> float:
    hyperparams = sample_ppo_params(trial)

    run_name = f"{ALGO.__name__.lower()}-trial{trial.number}"

    run = wandb.init(
        project=args.project,
        entity=args.entity,
        name=run_name,
        group=ALGO.__name__,
        config={**hyperparams, "trial_number": trial.number},
        sync_tensorboard=True,
        reinit=True,
    )

    train_env = make_vec_env(make_env, env_kwargs={'env_cfgs': args.train_config_path}, n_envs=args.n_envs)
    eval_env = make_vec_env(make_env, env_kwargs={'env_cfgs': args.eval_config_path}, n_envs=1)

    model = ALGO(
        "MlpPolicy",
        train_env,
        tensorboard_log=f"runs/{run.id}",
        verbose=0,
        **hyperparams,
    )

    eval_callback = TrialEvalCallback(
        eval_env,
        trial=trial,
        custom_metric_keys=args.custom_metric_keys,
        n_eval_episodes=args.n_eval_episodes,
        eval_freq=max(args.n_timesteps // args.n_evaluations, 1),
        deterministic=True,
        verbose=0,
    )
    wandb_callback = WandbCallback(gradient_save_freq=0, model_save_path=None, verbose=0)
    custom_callback = CustomMetricsCallback(metric_keys=args.custom_metric_keys)

    try:
        model.learn(
            total_timesteps=args.n_timesteps,
            callback=[eval_callback, wandb_callback, custom_callback],
        )
    except (AssertionError, ValueError) as exc:
        # Some sampled configs are numerically unstable (e.g. bad batch/n_steps
        # combos) - report as a pruned trial instead of crashing the whole study.
        wandb.log({"trial_failed": 1})
        run.finish()
        raise optuna.exceptions.TrialPruned(str(exc))

    mean_reward = eval_callback.best_mean_reward

    train_env.close()
    eval_env.close()

    if eval_callback.is_pruned:
        run.finish()
        raise optuna.exceptions.TrialPruned()

    wandb.log({"final/mean_reward": mean_reward})
    run.finish()

    return mean_reward


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Hyperparameter search for RL algorithms")

    # LivingLabEnv
    parser.add_argument('--study-name', type=str, nargs='?')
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