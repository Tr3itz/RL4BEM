import optuna
import wandb
import pandas as pd
import stable_baselines3 as sb3
import warnings; warnings.filterwarnings('ignore')
from optuna.pruners import MedianPruner
from optuna.samplers import TPESampler
from stable_baselines3.common.env_util import make_vec_env
from wandb.integration.sb3 import WandbCallback

import os, yaml
import argparse
from typing import Any, Dict

import utils


def objective(trial: optuna.Trial, args: argparse.Namespace) -> float:
    train_env = make_vec_env(utils.make_env, env_kwargs={'env_cfgs': args.train_config_path}, n_envs=1, seed=args.seed)
    eval_env = make_vec_env(utils.make_env, env_kwargs={'env_cfgs': args.eval_config_path}, n_envs=1, seed=args.seed)
    metadata = train_env.get_attr('env_metadata')[0]
    
    # Sample hyperparameters for the next trial
    hyperparams = sample_ppo_params(trial)

    # Log run
    run_name = f'{args.study_name}-trial{trial.number}'
    run = wandb.init(
        project=args.project,
        entity=args.entity,
        name=run_name,
        group=args.group,
        config={**hyperparams, 'trial_number': trial.number},
        reinit=True,
    )

    # Init the agent with the sampled hyperparameters
    agent = getattr(sb3, args.algo, None)
    assert agent is not None, f"Invalid algorithm {args.algo}. Must be in {sb3.__all__}."
    model = agent(
        "MlpPolicy",
        train_env,
        seed=args.seed,
        **hyperparams,
    )

    # Add callbacks
    n_timesteps = metadata['episode_length']*args.n_train_episodes
    eval_callback = utils.OptunaEvalCallback(
        eval_env,
        trial=trial,
        n_eval_episodes=args.n_eval_episodes,
        eval_freq=max(n_timesteps // args.n_evaluations, 1),
        deterministic=True,
    )
    wandb_callback = WandbCallback(gradient_save_freq=0, model_save_path=None, verbose=0)
    custom_callback = utils.KPICallback()

    # Start trial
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

    if eval_callback.is_pruned:
        run.finish()
        raise optuna.exceptions.TrialPruned()

    # Log the results if not pruned
    mean_reward = eval_callback.best_mean_reward
    wandb.log({"Trials/mean_reward": mean_reward}, step=args.n_train_episodes)
    run.finish()

    return mean_reward


def sample_ppo_params(trial: optuna.Trial) -> Dict[str, Any]:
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


def save_study(study: optuna.Study, args: argparse.Namespace):
    save_dir = os.path.join(args.save_path, args.algo.lower(), args.study_name)
    os.makedirs(save_dir, exist_ok=True)

    # Save full results  
    study.trials_dataframe().to_csv(os.path.join(save_dir, 'results.csv'), index=False)
    print(f"\nFull results saved to {args.study_name}_results.csv")

    # Extract and save top runs
    if args.top > 0:
        df = pd.read_csv(os.path.join(save_dir, 'results.csv'))

        # Sort by objective and filter top trials
        sorted_df = df.sort_values('value', ascending=False)
        top_df = sorted_df.iloc[:args.top].drop(
            ['number', 'value', 'datetime_start', 'datetime_complete', 'duration', 'system_attrs_fixed_params', 'state'], 
            axis='columns'
        )
        top_df = top_df.rename({k: k.lstrip('params_') for k in list(top_df.columns)}, axis='columns')
        top_trials = [row.to_dict() for _, row in top_df.iterrows()]

        # Save top trials
        params_dir = os.path.join(save_dir, 'params')
        os.makedirs(params_dir, exist_ok=True)
        base_dict = {
            'algo': args.algo,
            'env_cfgs': {
                'train': args.train_config_path,
                'eval': args.eval_config_path,
            }
        }
        for i, params in enumerate(top_trials):
            fname = os.path.join(params_dir, f'{args.algo}_top{i+1}.yaml')
            with open(fname, 'w') as f:
                yaml.dump({**base_dict, 'params': {**params}}, f)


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

    # Results
    parser.add_argument('--top', type=int, default=5, help="Number of top trials to save")
    parser.add_argument('--save_path', type=str, default='../config/algo', help="Path to parameters directory")

    return parser.parse_args()


def main():
    args = parse_arguments()

    # Optuna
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
    entry_point = utils.ENTRY_HYPERPARAMS.get(args.algo, None)
    if entry_point is not None:
        study.enqueue_trial(entry_point)

    # HPO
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

    # Save best trials
    if args.storage:
        save_study(study=study, args=args)


if __name__ == "__main__":
    main()