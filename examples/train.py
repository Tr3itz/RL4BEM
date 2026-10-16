# SB3
import stable_baselines3 as sb3
from stable_baselines3.common.noise import OrnsteinUhlenbeckActionNoise

# Utils
import os
import yaml
import wandb
import argparse
import warnings; warnings.filterwarnings('ignore')
import numpy as np
from datetime import datetime

# LivingLab imports
from livinglab.envs import LivingLabEnv
from livinglab.utils.wrappers import NormalizedSpaceWrapper
from livinglab.utils.callbacks import LivingLabSB3Callback


def parse_arguments():
    parser = argparse.ArgumentParser(description='Example on training an RL agent on LivingLab')

    # Experiment configs
    parser.add_argument('--exp_name', type=str, nargs='?', help="Name of the experiment")
    parser.add_argument('--exp_cfgs_path', type=str, nargs='?', help="Path to the default experiment configurations")

    # LivingLab configs
    parser.add_argument('--env_cfgs', type=str, default='../config/envs/livinglab_rome_mahp.json', help="Path to JSON configuration file of the training environment")

    # RL configs
    parser.add_argument('--algo', type=str, nargs='?', help="RL Algorithm")
    parser.add_argument('--seed', type=int, default=1, help="Experiment seed")
    parser.add_argument('--n_train_episodes', type=int, default=1000, help="Training episodes")
    parser.add_argument('--n_eval_episodes', type=int, default=10, help="Evaluation episodes per evaluation run")
    parser.add_argument('--n_evaluations', type=int, default=5, help="Number of evaluation runs")
    parser.add_argument('--render', action='store_true', help="Render the environment")
    parser.add_argument('--render_ep_freq', type=int, help="Episode render frequency")
    parser.add_argument('--render_step_freq', type=int, help="Step render frequency")

    # Wandb logging
    parser.add_argument('--wandb', action='store_true', help="Wandb logging flag")
    parser.add_argument('--project', type=str, help="Wandb project")
    parser.add_argument('--entity', type=str, help="Wandb entity")
    parser.add_argument('--group', type=str, help="Wandb group")

    return parser.parse_args()


def main(args):
    # 1. Create the experiment dir
    exp_name = args.exp_name if args.exp_name is not None else f"{args.algo}_{datetime.now().strftime('%d-%m-%y_%H:%M:%S')}"
    exp_dir = os.path.join('./models', exp_name, f'seed{args.seed}')
    os.makedirs(exp_dir, exist_ok=True)

    # 2. (Optional) Load experiment configurations
    exp_cfgs = None
    if args.exp_cfgs_path is not None:
        with open(args.exp_cfgs_path, 'r') as f:
            exp_cfgs = yaml.safe_load(f)

    env_cfgs = exp_cfgs['env_cfgs'] if exp_cfgs is not None else None
    env_cfgs = args.env_cfgs if args.env_cfgs is not None else env_cfgs
    assert env_cfgs is not None, f"No environment configuration provided."
    
    # 3. Initialize training and evaluation environment
    train_env = LivingLabEnv.from_json( 
        config=env_cfgs,
        update={'seed': args.seed}
    )
    eval_env = LivingLabEnv.from_json( 
        config=env_cfgs,
        update={'seed': args.seed}
    )
    if args.render:
        eval_env.render_dir = os.path.join(exp_dir, 'render')
        eval_env.render_ep_freq = args.render_ep_freq
        eval_env.render_step_freq = args.render_step_freq


    # 4. (Optional) Initialize wandb run
    if args.wandb:
        run = wandb.init(
            project=args.project,
            entity=args.entity,
            name=f'{exp_name}_{args.seed}',
            group=args.group
        )

    # 5. Initialize SB3 agent
    algo = args.algo if exp_cfgs is None else exp_cfgs['algo']
    model = getattr(sb3, algo, None)
    assert model is not None, f"Unknown algorithm {algo}. Must be one of {sb3.__all__}."
    if exp_cfgs is None:
        agent = model(
            policy='MlpPolicy',
            env=NormalizedSpaceWrapper(train_env),
            seed=args.seed
        )
    else:
        hyperparams = exp_cfgs['params']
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
        agent = model(
            policy='MlpPolicy',
            env=NormalizedSpaceWrapper(train_env),
            seed=args.seed,
            **exp_cfgs['params']
        )


    # 6. Initialize callbacks
    ep_len = train_env.env_metadata.get('eval_split_t', None)
    ep_len = train_env.env_metadata['episode_length'] if ep_len is None else ep_len
    n_timesteps = ep_len*args.n_train_episodes
    callback = LivingLabSB3Callback(
        eval_env=NormalizedSpaceWrapper(eval_env),
        eval_freq=max(n_timesteps // args.n_evaluations, 1),
        wandb=args.wandb
    )

    # 7. Train the agent
    _ = agent.learn(
        total_timesteps=n_timesteps,
        callback=[callback]
    )

    # 8. Save the policy
    agent.save(os.path.join(exp_dir, f'{algo}_seed{args.seed}'))

    # 9. (Optional) Log last eval KPIs anf terminate wandb run
    if args.wandb:
        wandb.log(callback.last_eval_kpis, step=args.n_train_episodes)
        run.finish()


if __name__ == '__main__':
    args = parse_arguments()
    main(args)