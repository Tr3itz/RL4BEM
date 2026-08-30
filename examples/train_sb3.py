# SB3
import stable_baselines3 as sb3
from stable_baselines3.common.callbacks import BaseCallback

# Utils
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
            'net_electricity_consumption': 'Total Electricity Consumption [kWh]'
        }
        self.READABLE_ENV_INFO = {
            'avg_indoor_temperature': 'Average Indoor Dry-bulb Temperature [°C]',
            'avg_energy_from_heat_pump': 'Average MSHP Electrcity Consumption [kWh]',
            'avg_thermal_demand': 'Average Thermal Load [kWh]'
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
                table.append([f'KPIs/{key}', f"{f'{v*100:.2f}' if k == 'discomfort' else v}"])
                self.kpis_h[k].append(v)
                if self.wandb:
                    wandb_log.update({f'KPIs/{key}': self.log_fn(self.kpis_h[k])})

            # Retrieve additional info
            env = info['env']
            for k, v in env.items():
                key = self.READABLE_ENV_INFO[k]
                table.append([f'Env/{key}',  v])

            # Log to wandb
            if self.wandb:
                wandb.log(data=wandb_log, step=self.ep_count)

            # Log to terminal
            print(
                f"{'#'*30}\nEPISODE {self.ep_count}" +
                f"\n - Reward: {ep_info['r']}"       +
                f"\n - Length: {ep_info['l']}"
            )
            print(tabulate(table, headers=['Key', 'Value'], tablefmt='pretty', colalign=('left', 'left')))

            # Update episode count
            self.ep_count += 1

        return True


def parse_arguments():
    parser = argparse.ArgumentParser(description='Example on training an RL agent on LivingLab')

    # LivingLab configs
    parser.add_argument('--config_path', type=str, default='../config/no_battery/default_heating.json', help="Path to JSON configuration file")

    # RL configs
    parser.add_argument('--algo', type=str, required=True, help="RL Algorithm")
    parser.add_argument('--seed', type=int, default=1, help="Experiment seed")
    parser.add_argument('--episodes', type=int, default=1000, help="Training episodes")

    # Wandb logging
    parser.add_argument('--wandb', action='store_true', help="Wandb logging flag")
    parser.add_argument('--project', type=str, help="Wandb project")
    parser.add_argument('--entity', type=str, help="Wandb entity")
    parser.add_argument('--group', type=str, help="Wandb group")

    return parser.parse_args()


def main(args):
    # 1. Initialize and wrap the environment for observation/action normalziation
    env = LivingLabEnv.from_json(config=args.config_path, update={'seed': args.seed})
    env = NormalizedSpaceWrapper(env)

    # 2. Initialize the callback and optional wandb run
    callback = KPICallback(wandb=args.wandb)
    if args.wandb:
        run = wandb.init(
            project=args.project,
            entity=args.entity,
            name=f"{args.algo}_SB3_seed{args.seed}_{datetime.now().strftime('%d-%m-%y_%H:%M:%S')}",
            group=args.group
        )

    # 3. Initialize SB3 agent
    algo = getattr(sb3, args.algo, None)
    assert algo is not None, f"Unknown algorithm {args.algo}. Must be one of {sb3.__all__}."
    if args.algo == 'PPO':
        agent = sb3.PPO(
            policy='MlpPolicy', 
            env=env,
            seed=args.seed,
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

    # 4. Train the agent
    _ = agent.learn(
        total_timesteps=env.unwrapped.episode_length*args.episodes,
        callback=callback
    )

    # 5. (Optional) Terminate wandb run
    if args.wandb:
        run.finish()


if __name__ == '__main__':
    args = parse_arguments()
    main(args)