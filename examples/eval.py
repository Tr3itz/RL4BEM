# SB3
import stable_baselines3 as sb3

# Utils
import os
import wandb
import argparse
import warnings; warnings.filterwarnings('ignore')
from tabulate import tabulate

# LivingLab imports
import utils
from livinglab.envs import LivingLabEnv
from livinglab.utils.wrappers import NormalizedSpaceWrapper


def parse_arguments():
    parser = argparse.ArgumentParser(description='Example on training an RL agent on LivingLab')

    # Experiment configs
    parser.add_argument('--model_path', type=str, required=True, help="Path to the default experiment configurations")

    # LivingLab configs
    parser.add_argument('--env_cfgs', type=str, default='../config/eval/with_battery/heating_1hr_step.json', help="Path to JSON configuration file of the evaluation environment")

    # RL configs
    parser.add_argument('--algo', type=str, nargs='?', help="RL Algorithm")
    parser.add_argument('--seed', type=int, default=1, help="Experiment seed")
    parser.add_argument('--render_step_freq', type=int, help="Step render frequency")

    # Wandb logging
    parser.add_argument('--wandb', action='store_true', help="Wandb logging flag")
    parser.add_argument('--project', type=str, help="Wandb project")
    parser.add_argument('--entity', type=str, help="Wandb entity")
    parser.add_argument('--name', type=str, help="Wandb name of run")
    parser.add_argument('--group', type=str, help="Wandb group")

    return parser.parse_args()


def eval(args: argparse.Namespace):
    # 1. Load the trained agent
    model = getattr(sb3, args.algo, None)
    assert model is not None, f"Unknown algorithm {model}. Must be one of {sb3.__all__}."
    assert os.path.exists(args.model_path), f"No agent found @ {args.model_path}."
    agent = model.load(args.model_path)

    # 2. Create the eval environment
    env = NormalizedSpaceWrapper(
        env=LivingLabEnv.from_json(
            config=args.env_cfgs, 
            update={
                'seed': args.seed,
                'render_dir': os.path.join(
                     os.path.split(args.model_path)[0],
                     'render'
                 ),
                 'render_step_freq': args.render_step_freq
            }
        )
    )

    # 3. (Optional) Initialize wandb run
    if args.wandb:
        run = wandb.init(
            project=args.project,
            entity=args.entity,
            name=f'{args.name}_seed{args.seed}',
            group=args.group
        )

    # 4. Loop the environment
    info = env.evaluate(policy=agent)
    reward = info['reward']['sum']
    kpis = info['kpis']

    # 5. Log results on the console
    table = [['Reward', reward]]
    wandb_log = {'Results': reward}
    for k, v in kpis.items():
        key = utils.READABLE_KPIS[k]
        table.append([key, f"{f'{v*100:.2f}' if k == 'discomfort' else v}"])           
        wandb_log.update({f'KPIs/{key}': v})

    # 5. Log to terminal
    print(tabulate(table, headers=['KPI', 'Value'], tablefmt='pretty', colalign=('left', 'left')))

    # 7. (Optional) Log results on wandb
    if args.wandb:
        wandb.log(data=wandb_log, step=0)
        run.finish()

if __name__ == '__main__':
    args = parse_arguments()
    eval(args)