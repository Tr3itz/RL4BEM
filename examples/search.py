import stable_baselines3 as sb3
import optuna
from stable_baselines3.common.noise import OrnsteinUhlenbeckActionNoise
from optuna.pruners import MedianPruner
from optuna.samplers import TPESampler

import wandb
import numpy as np
import pandas as pd
import os, yaml
import argparse
import warnings; warnings.filterwarnings('ignore')
from typing import Any, Dict

from livinglab.envs import LivingLabEnv
from livinglab.utils.wrappers import NormalizedSpaceWrapper
from livinglab.utils.callbacks import LivingLabSB3Callback


# Starting point of HPO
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
        'buffer_size': 150_000,
        'learning_starts': 11_040,
        'batch_size': 256,
        'tau': 0.005,
        'gamma': 0.99,
        'target_entropy_scale': 1,
        'train_freq': 1,
        'gradient_steps': 1,
        'target_update_interval': 1
    },
    'TD3': {
        'learning_rate': 3e-4,
        'buffer_size': 150_000,
        'batch_size': 256,
        'tau': 0.005,
        'gamma': 0.99,
        'train_freq': 1,
        'gradient_steps': 1,
        'policy_delay': 2,
        'target_policy_noise': 0.2,
        'target_noise_clip': 0.5,
        'action_noise_sigma': 0.1
    }
}


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Hyperparameter search for RL algorithms")

    # LivingLabEnv
    parser.add_argument('--study_name', type=str, nargs='?')
    parser.add_argument('--env_cfgs', type=str, default='../config/envs/livinglab_cnr_padua.json', help="Path to JSON configuration file")

    # RL
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--algo', type=str, default='PPO')
    parser.add_argument('--n_trials', type=int, default=100)
    parser.add_argument('--n_train_episodes', type=int, default=300)
    parser.add_argument('--n_evaluations', type=int, default=5)
    parser.add_argument('--n_jobs', type=int, default=1, help="Number of optimizaiton processes")
    parser.add_argument('--storage',type=str, default=None, help="e.g. sqlite:///study.db")

    # Wandb logging
    parser.add_argument('--wandb', action='store_true', help="Wandb logging flag")
    parser.add_argument('--project', type=str, help="Wandb project")
    parser.add_argument('--entity', type=str, help="Wandb entity")
    parser.add_argument('--group', type=str, help="Wandb group")

    # Results
    parser.add_argument('--top', type=int, default=5, help="Number of top trials to save")
    parser.add_argument('--save_path', type=str, default='../config/algo/search', help="Path to parameters directory")

    return parser.parse_args()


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
            'env_cfgs': args.env_cfgs
        }
        for i, params in enumerate(top_trials):
            fname = os.path.join(params_dir, f'{args.algo}_top{i+1}.yaml')
            with open(fname, 'w') as f:
                yaml.dump({**base_dict, 'params': {**params}}, f)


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


def sample_sac_params(trial: optuna.Trial) -> Dict[str, Any]:

    return {
        'learning_rate': trial.suggest_float('learning_rate', 1e-5, 1e-3, log=True),
        'buffer_size': trial.suggest_categorical('buffer_size', [50_000, 150_000, 300_000, 552_000]),
        'learning_starts': trial.suggest_categorical('learning_starts', [2_750, 5_520, 8_270, 11_040]),
        'batch_size': trial.suggest_categorical('batch_size', [64, 128, 256, 512]),
        'tau': trial.suggest_float('tau', 0.001, 0.02, log=True),
        'gamma': trial.suggest_float('gamma', 0.9, 0.9999, log=True),
        'target_entropy_scale': trial.suggest_float('target_entropy_scale', 0.2, 2.0, log=True),
        'train_freq': trial.suggest_categorical('train_freq', [1, 4]),
        'gradient_steps': trial.suggest_categorical('gradient_steps', [1, 4, -1]),
        'target_update_interval': trial.suggest_categorical('target_update_interval', [1, 2, 4]),
    }


def sample_td3_params(trial: optuna.Trial) -> Dict[str, Any]:
    return {
        'learning_rate': trial.suggest_float('learning_rate', 1e-5, 1e-3, log=True),
        'buffer_size': trial.suggest_categorical('buffer_size', [50_000, 150_000, 300_000, 552_000]),
        'learning_starts': trial.suggest_categorical('learning_starts', [2_750, 5_520, 8_270]),
        'batch_size': trial.suggest_categorical('batch_size', [64, 128, 256, 512]),
        'tau': trial.suggest_float('tau', 0.001, 0.02, log=True),
        'gamma': trial.suggest_float('gamma', 0.9, 0.9999, log=True),
        'train_freq': trial.suggest_categorical('train_freq', [1, 4]),
        'gradient_steps': trial.suggest_categorical('gradient_steps', [1, 4, -1]),
        'policy_delay': trial.suggest_categorical('policy_delay', [1, 2, 4]),
        'target_policy_noise': trial.suggest_float('target_policy_noise', 0.1, 0.4),
        'target_noise_clip': trial.suggest_float('target_noise_clip', 0.3, 0.8),
        'action_noise_sigma': trial.suggest_float('action_noise_sigma', 0.05, 0.5, log=True)
    }


def objective(trial: optuna.Trial, args: argparse.Namespace) -> float:
    # 1. Initialize training and evaluation environment
    train_env = LivingLabEnv.from_json( 
        config=args.env_cfgs,
        update={'seed': args.seed}
    )
    eval_env = LivingLabEnv.from_json( 
        config=args.env_cfgs,
        update={'seed': args.seed}
    )
    
    # 2. Sample hyperparameters for the next trial
    hyperparams = globals()[f'sample_{args.algo.lower()}_params'](trial)
    target_entropy_scale = hyperparams.pop('target_entropy_scale', None)
    if target_entropy_scale is not None:
        hyperparams.update({
            'target_entropy': target_entropy_scale * -train_env.action_space.shape[0]
        })
    action_noise_sigma = hyperparams.pop('action_noise_sigma', None)
    if action_noise_sigma is not None:
        hyperparams.update({
            'action_noise': OrnsteinUhlenbeckActionNoise(
                mean=np.zeros(train_env.action_space.shape[0]),
                sigma=action_noise_sigma*np.ones(train_env.action_space.shape[0]),
            )
        })

    # 3. (Optional) Log run
    if args.wandb:
        run_name = f'{args.study_name}-trial{trial.number}'
        run = wandb.init(
            project=args.project,
            entity=args.entity,
            name=run_name,
            group=args.group,
            config={**hyperparams, 'trial_number': trial.number},
            reinit=True,
        )

    # 4. Init the agent with the sampled hyperparameters
    agent = getattr(sb3, args.algo, None)
    assert agent is not None, f"Invalid algorithm {args.algo}. Must be in {sb3.__all__}."
    model = agent(
        policy='MlpPolicy',
        env=NormalizedSpaceWrapper(train_env),
        seed=args.seed,
        **hyperparams,
    )

    # 5. Add callbacks
    ep_len = train_env.env_metadata.get('eval_split_t', None)
    ep_len = train_env.env_metadata['episode_length'] if ep_len is None else ep_len 
    n_timesteps = ep_len*args.n_train_episodes
    callback = LivingLabSB3Callback(
        eval_env=NormalizedSpaceWrapper(eval_env),
        eval_freq=max(n_timesteps // args.n_evaluations, 1),
        hpo_trial=trial,
        wandb=args.wandb
    )

    # 6. Start trial (catch pruning exceptions)
    try:
        model.learn(
            total_timesteps=n_timesteps,
            callback=[callback],
        )
    except (AssertionError, ValueError) as exc:
        wandb.log({"trial_failed": 1})
        run.finish()
        raise optuna.exceptions.TrialPruned(str(exc))
    finally:
        train_env.close()
        eval_env.close()

    if callback.is_pruned:
        run.finish()
        raise optuna.exceptions.TrialPruned()

    # 7. (Optional) Log the results if not pruned
    eval_reward = callback.best_eval_reward
    if args.wandb:
        wandb.log({"Trials/eval_reward": eval_reward}, step=args.n_train_episodes)
        run.finish()

    return eval_reward


def main():
    args = parse_arguments()

    # Optuna study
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

    # Start the study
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