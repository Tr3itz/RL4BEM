# SB3
import stable_baselines3 as sb3
from stable_baselines3.common.env_util import make_vec_env

# Utils
import os
import yaml
import wandb
import argparse
import warnings; warnings.filterwarnings('ignore')
from datetime import datetime

# LivingLab imports
import utils


def parse_arguments():
    parser = argparse.ArgumentParser(description='Example on training an RL agent on LivingLab')

    # Experiment configd
    parser.add_argument('--exp_name', type=str, nargs='?', help="Name of the experiment")
    parser.add_argument('--exp_cfgs_path', type=str, nargs='?', help="Path to the default experiment configurations")

    # LivingLab configs
    parser.add_argument('--train_env_cfgs', type=str, default='../config/no_battery/heating_15min_step.json', help="Path to JSON configuration file of the training environment")
    parser.add_argument('--eval_env_cfgs', type=str, default='../config/no_battery/heating_15min_step.json', help="Path to JSON configuration file of the evaluation environment")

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
    
    # 3. Initialize training and evaluation environment
    train_env = make_vec_env(
        utils.make_env, 
        env_kwargs={
            'env_cfgs': args.train_env_cfgs if exp_cfgs is None else exp_cfgs['env_cfgs']['train'],
            'update': {'seed': args.seed}
        },
        seed=args.seed
    )
    eval_env = make_vec_env(
        utils.make_env, 
        env_kwargs={
            'env_cfgs': args.eval_env_cfgs if exp_cfgs is None else exp_cfgs['env_cfgs']['eval'],
            'update': {'seed': args.seed}
        },
        seed=args.seed
    )
    if args.render:
        eval_env.set_attr('render_dir', os.path.join(exp_dir, 'render'))
        eval_env.set_attr('render_ep_freq', args.render_ep_freq)
        eval_env.set_attr('render_step_freq', args.render_step_freq)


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
            env=train_env,
            seed=args.seed
        )
    else:
        agent = model(
            policy='MlpPolicy',
            env=train_env,
            seed=args.seed,
            **exp_cfgs['params']
        )


    # 6. Initialize callbacks
    metadata = train_env.get_attr('env_metadata')[0]
    kpi_callback = utils.KPICallback(wandb=args.wandb)
    eval_callback = utils.OptunaEvalCallback(
        eval_env,
        n_eval_episodes=args.n_eval_episodes,
        eval_freq=max(
            metadata['episode_length']*args.n_train_episodes // args.n_evaluations, 1
        ),
        wandb=args.wandb,
        deterministic=True,
    )

    # 7. Train the agent
    _ = agent.learn(
        total_timesteps=metadata['episode_length']*args.n_train_episodes,
        callback=[kpi_callback, eval_callback]
    )

    # 8. Save the policy
    agent.save(os.path.join(exp_dir, f'{args.algo}_seed{args.seed}'))

    # 9. (Optional) Log last eval KPIs anf terminate wandb run
    if args.wandb:
        wandb.log(eval_callback.last_mean_kpis, step=args.n_train_episodes)
        run.finish()


if __name__ == '__main__':
    args = parse_arguments()
    main(args)