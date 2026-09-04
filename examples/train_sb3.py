# SB3
import stable_baselines3 as sb3
from stable_baselines3.common.callbacks import BaseCallback

# Utils
import os, json
import wandb
import argparse
import warnings; warnings.filterwarnings('ignore')
from collections import defaultdict, deque
from tabulate import tabulate
from datetime import datetime

# LivingLab imports
from livinglab.envs import LivingLabEnv
from livinglab.utils.wrappers import NormalizedSpaceWrapper


class KPICallback(BaseCallback):
    def __init__(self, verbose: int=0, wandb: bool=False, window_len: int=100):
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

    def _on_step(self) -> bool:

        info = self.locals['infos'][0]
        if self.locals['dones'][0]:
            # Retrieve episodic info
            ep_info = info['episode']
            self.ep_rewards.append(ep_info['r'])
            self.ep_lengths.append(ep_info['l'])
            if self.wandb:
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
                if self.wandb:
                    wandb_log.update({key: self.log_fn(self.kpis_h[k])})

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


def parse_arguments():
    parser = argparse.ArgumentParser(description='Example on training an RL agent on LivingLab')

    # LivingLab configs
    parser.add_argument('--exp_name', type=str, nargs='?', help="Name of the experiment")
    parser.add_argument('--config_path', type=str, default='../config/no_battery/heating_15min_step.json', help="Path to JSON configuration file")

    # RL configs
    parser.add_argument('--algo', type=str, required=True, help="RL Algorithm")
    parser.add_argument('--seed', type=int, default=1, help="Experiment seed")
    parser.add_argument('--episodes', type=int, default=1000, help="Training episodes")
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
    print(exp_dir)
    os.makedirs(exp_dir, exist_ok=True)
    
    # 2. Initialize and wrap the environment for observation/action normalziation
    env_cfgs = LivingLabEnv.from_json(config=args.config_path, update={'seed': args.seed}, init=False)
    with open(os.path.join(exp_dir, f'env_cfgs.json'), 'w') as f:
        json.dump(env_cfgs, f, indent=4)
    env = LivingLabEnv(**env_cfgs)
    if args.render:
        env.render_dir = os.path.join(exp_dir, 'render')
        env.render_ep_freq = args.render_ep_freq
        env.render_step_freq = args.render_step_freq

    # 3. Initialize the callback and optional wandb run
    callback = KPICallback(wandb=args.wandb)
    if args.wandb:
        run = wandb.init(
            project=args.project,
            entity=args.entity,
            name=f'{exp_name}_{args.seed}',
            group=args.group
        )

    # 4. Initialize SB3 agent
    algo = getattr(sb3, args.algo, None)
    assert algo is not None, f"Unknown algorithm {args.algo}. Must be one of {sb3.__all__}."
    env = NormalizedSpaceWrapper(env)
    if args.algo == 'PPO':
        agent = sb3.PPO(
            policy='MlpPolicy', 
            env=env,
            seed=args.seed,
            n_steps=env.unwrapped.episode_length,
            batch_size=64,
            n_epochs=40,
            gamma=0.99,
            gae_lambda=0.95,
            clip_range=0.2,
            ent_coef=0.0,
            vf_coef=0.001,
            max_grad_norm=40.0,
            target_kl=0.02
        )
    else: 
        agent = algo(
            policy='MlpPolicy', 
            env=env,
            seed=args.seed     
        )

    # 5. Train the agent
    _ = agent.learn(
        total_timesteps=env.unwrapped.episode_length*args.episodes,
        callback=callback
    )

    # 6. Save the policy
    agent.save(os.path.join(exp_dir, f'{args.algo}_seed{args.seed}'))

    # 7. (Optional) Terminate wandb run
    if args.wandb:
        run.finish()


if __name__ == '__main__':
    args = parse_arguments()
    main(args)