import optuna
from optuna.samplers import TPESampler

import wandb
import pandas as pd
import os, yaml
import argparse
import warnings; warnings.filterwarnings('ignore')
from tabulate import tabulate
from typing import Any, Dict

from livinglab.envs import LivingLabEnv
from livinglab.agents.rbc import ResponsiveRBC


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


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Hyperparameter search for RL algorithms")

    # LivingLabEnv
    parser.add_argument('--study_name', type=str, nargs='?')
    parser.add_argument('--env_cfgs', type=str, default='../config/envs/livinglab_rome_mshp.json', help="Path to JSON configuration file")

    # RL
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--n_trials', type=int, default=100)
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
    save_dir = os.path.join(args.save_path, 'rbc', args.study_name)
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
            ['number', 'value', 'datetime_start', 'datetime_complete', 'duration', 'state'], 
            axis='columns'
        )
        top_df = top_df.rename({k: k.lstrip('params_') for k in list(top_df.columns)}, axis='columns')
        top_trials = [row.to_dict() for _, row in top_df.iterrows()]

        # Save top trials
        params_dir = os.path.join(save_dir, 'params')
        os.makedirs(params_dir, exist_ok=True)
        base_dict = {
            'algo': 'rbc',
            'env_cfgs': args.env_cfgs
        }
        for i, params in enumerate(top_trials):
            fname = os.path.join(params_dir, f'rbc_top{i+1}.yaml')
            with open(fname, 'w') as f:
                yaml.dump({**base_dict, 'params': {**params}}, f)


def sample_rbc_actions(trial: optuna.Trial) -> Dict[str, Any]:
    return {
        'heat_pump_over_band': trial.suggest_float('heat_pump_over_band', 0.0, 1.0),
        'heat_pump_under_band': trial.suggest_float('heat_pump_under_band', 0.0, 1.0),
        'heat_pump_over_setpoint': trial.suggest_float('heat_pump_over_setpoint', 0.0, 1.0),
        'heat_pump_under_setpoint': trial.suggest_float('heat_pump_under_setpoint', 0.0, 1.0),
        'thermal_battery_charge_rate': trial.suggest_float('thermal_battery_charge_rate', 0.0, 1.0),
        'thermal_battery_discharge_rate': trial.suggest_float('thermal_battery_discharge_rate', 0.0, 1.0)
    }


def objective(trial: optuna.Trial, args: argparse.Namespace) -> float:
    # 1. Initialize training and evaluation environment
    train_env = LivingLabEnv.from_json( 
        config=args.env_cfgs,
        update={'seed': args.seed}
    )
    
    # 2. Sample the action map for the next trial
    action_map = sample_rbc_actions(trial=trial)

    # 3. (Optional) Log run
    if args.wandb:
        run_name = f'{args.study_name}-trial{trial.number}'
        run = wandb.init(
            project=args.project,
            entity=args.entity,
            name=run_name,
            group=args.group,
            config={**action_map, 'trial_number': trial.number},
            reinit=True,
        )

    # 4. Init the agent with the sampled hyperparameters
    agent = ResponsiveRBC(
        env_metadata=train_env.env_metadata,
        action_map=action_map
    )

    # 6. Start trial (catch pruning exceptions)
    info = train_env.evaluate(
        policy=agent,
        names=True
    )

    # 7. Log the results
    eval_reward = info['reward']['sum']
    eval_kpis = info['kpis']

    table = []
    hr_kpis = {}    
    for k, v in eval_kpis.items():
        key = READABLE_KPIS[k]
        table.append([key, f"{f'{v*100:.2f}' if k == 'discomfort' else v}"])           
        hr_kpis.update({key: v})
    
    if args.wandb:
        wandb.log({"Trials/eval_reward": eval_reward}, step=0)
        wandb.log(data={f'Eval/{kpi}': v for kpi, v in hr_kpis.items()}, step=0)
        run.finish()

    print(f'\nEVALUATION')
    print(tabulate(table, headers=['KPI', 'Value'], tablefmt='pretty', colalign=('left', 'left')))

    return eval_reward


def main():
    args = parse_arguments()

    # Optuna study
    sampler = TPESampler(seed=args.seed)
    study = optuna.create_study(
        study_name=args.study_name,
        storage=args.storage,
        load_if_exists=True,
        direction="maximize",
        sampler=sampler
    )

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