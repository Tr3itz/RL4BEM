# SB3
import stable_baselines3 as sb3

# Utils
import os
import yaml
import wandb
import argparse
import warnings; warnings.filterwarnings('ignore')
from tabulate import tabulate

# LivingLab imports
from livinglab.envs import LivingLabEnv
from livinglab.agents import rbc
from livinglab.utils.wrappers import NormalizedSpaceWrapper

# Human readable KPIs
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
    'air_energy_fraction': 'Air-source Thermal Energy Fraction [%]',
    'water_energy_fraction': 'Ground-source Thermal Energy Fraction [%]'
}


def parse_arguments():
    parser = argparse.ArgumentParser(description='Example on training an RL agent on LivingLab')

    # Experiment configs
    parser.add_argument('--model_path', type=str, nargs='?', help="Path to the default experiment configurations")
    parser.add_argument('--rbc_action_map', type=str, nargs='?', help="Path to the RBC actions")

    # LivingLab configs
    parser.add_argument('--env_cfgs', type=str, default='../config/envs/livinglab_rome_mshp.json', help="Path to JSON configuration file of the evaluation environment")

    # RL configs
    parser.add_argument('--control_type', type=str, default='rl', choices=['rl', 'rbc'], help="Control type")
    parser.add_argument('--algo', type=str, nargs='?', help="RL/RBC Algorithm")
    parser.add_argument('--seed', type=int, default=1, help="Experiment seed")
    parser.add_argument('--render_dir', type=str, nargs='?', help="Render directory")
    parser.add_argument('--render_step_freq', type=int, help="Step render frequency")

    # Wandb logging
    parser.add_argument('--wandb', action='store_true', help="Wandb logging flag")
    parser.add_argument('--project', type=str, help="Wandb project")
    parser.add_argument('--entity', type=str, help="Wandb entity")
    parser.add_argument('--name', type=str, help="Wandb name of run")
    parser.add_argument('--group', type=str, help="Wandb group")

    return parser.parse_args()


def eval(args: argparse.Namespace):
    # 1. Create the eval environment
    env=LivingLabEnv.from_json(
        config=args.env_cfgs, 
        update={
            'seed': args.seed,
            'render_dir': os.path.join(
                os.path.split(args.model_path)[0],
                'render'
            ) if args.render_dir is None else args.render_dir,
            'render_step_freq': args.render_step_freq
        }
    )

    # 2. Load the trained agent
    if args.control_type == 'rl':
        model = getattr(sb3, args.algo, None)
        assert model is not None, f"Unknown algorithm {model}. Must be one of {sb3.__all__}."
        assert os.path.exists(args.model_path), f"No agent found @ {args.model_path}."
        agent = model.load(args.model_path)
    elif args.control_type == 'rbc':
        rbc_type = getattr(rbc, args.algo, None)
        assert rbc_type is not None, f"Unknown rule-based agent {args.algo}."
        assert os.path.exists(args.rbc_action_map), f"No action map found @ {args.rbc_action_map}."
        with open(args.rbc_action_map, 'r') as f:
            fc = yaml.safe_load(f)
            action_map = fc['params']
        agent = rbc_type(env_metadata=env.env_metadata, action_map=action_map)

    # 3. (Optional) Initialize wandb run
    if args.wandb:
        run = wandb.init(
            project=args.project,
            entity=args.entity,
            name=f'{args.name}_seed{args.seed}',
            group=args.group
        )

    # 4. Loop the environment
    if args.control_type == 'rl':
        env = NormalizedSpaceWrapper(env=env)
        info = env.evaluate(policy=agent, extract_fn=lambda x: x[0], deterministic=True)
    else:
        info = env.evaluate(policy=agent, names=True)
    reward = info['reward']['sum']
    kpis = info['kpis']

    # 5. Log results on the console
    table = [['Reward', reward]]
    wandb_log = {'Results': reward}
    for k, v in kpis.items():
        key = READABLE_KPIS[k]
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