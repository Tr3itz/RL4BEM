from livinglab.envs import LivingLabEnv
from livinglab.utils.wrappers import NormalizedSpaceWrapper


def init_env() -> LivingLabEnv:
    return LivingLabEnv.from_json(config='../config/envs/livinglab_cnr_padua.json')


def inpect_env():
    env = init_env()

    print(f'##### LIVINGLAB ENV #####')
    print(f'Episode length: {env.episode_length}\n')
    print(f'Observation names:\n- Active: {env.active_observations}\n- Inactive: {env.inactive_observations}\n')
    print(f'Observation space:\n > low: {env.observation_space.low}\n > high: {env.observation_space.high}\n')
    print(f'Action space:\n{env.action_space}')
    print('##########################')

    _, _ = env.reset()
    obs = env.observations(raw_obs=env.latest_obs, periodic_normalization=False, names=True)
    print(f'\nObservation at time step {env.episode_time_step}:\n{obs}')

    norm_obs = env.observations(raw_obs=env.latest_obs, normalize=True, periodic_normalization=True, names=True)
    print(f'\nNormalized Observation at time step {env.episode_time_step}:\n{norm_obs}')

    env.step(action=[0.5, 0.0, 0.5])

    obs = env.observations(raw_obs=env.latest_obs, periodic_normalization=False, names=True)
    print(f'\nObservation at time step {env.episode_time_step}:\n{obs}')

    norm_obs = env.observations(raw_obs=env.latest_obs, normalize=True, periodic_normalization=True, names=True)
    print(f'\nNormalized Observation at time step {env.episode_time_step}:\n{norm_obs}')

    env.step(action=[0.5, 1.0, 0.0])

    obs = env.observations(raw_obs=env.latest_obs, periodic_normalization=False, names=True)
    print(f'\nObservation at time step {env.episode_time_step}:\n{obs}')
    
    norm_obs = env.observations(raw_obs=env.latest_obs, normalize=True, periodic_normalization=True, names=True)
    print(f'\nNormalized Observation at time step {env.episode_time_step}:\n{norm_obs}')

    try:
        env.close()
    except AssertionError:
        pass


def random_agent():

    env = init_env()
    env = NormalizedSpaceWrapper(env=env)

    env.reset()
    done = False
    while not done:
        action = env.action_space.sample()
        _, _, terminated, truncated, info = env.step(action=action)
        done = terminated or truncated

    print(f'\n=== RANDOM AGENT RESULTS ===')
    print(f"- Reward: {info['reward']['mean']:.3f}")
    print(f"- Discomfort: {info['kpis']['discomfort']:.4f}")
    print(f"- Total electricity consumption: {info['kpis']['tot_electricity_consumption']:.3f}")
    print(f"- Total electricity consumption: {info['kpis']['tot_electricity_consumption_cost']:.3f}")
    print(f"- Average hourly electricity consumption: {info['kpis']['avg_hourly_electricity_consumption']:.3f}")
    print(f"- Average daily electricity consumption: {info['kpis']['avg_daily_electricity_consumption']:.3f}")
    print(f"- Average hourly electricity consumption cost: {info['kpis']['avg_hourly_electricity_consumption_cost']:.3f}")
    print(f"- Average daily electricity consumption cost: {info['kpis']['avg_daily_electricity_consumption_cost']:.3f}")
    print(f"- Total heat pump consumption (thermal load): {info['kpis']['tot_hp_consumption']:.3f} ({info['kpis']['tot_thermal_load']:.3f})")
    print(f"- Average hourly heat pump consumption (thermal load): {info['kpis']['avg_hourly_hp_consumption']:.3f} ({info['kpis']['avg_hourly_thermal_load']:.3f})")
    print(f"- Average daily heat pump consumption (thermal load): {info['kpis']['avg_daily_hp_consumption']:.3f} ({info['kpis']['avg_daily_thermal_load']:.3f})")
    print(f"- Total energy from battery: {info['kpis']['tot_energy_from_battery']:.3f}")
    print(f"- Average hourly energy from battery: {info['kpis']['avg_hourly_energy_from_battery']:.3f}")
    print(f"- Average daily energy from battery: {info['kpis']['avg_daily_energy_from_battery']:.3f}")

    env.close()


if __name__ == "__main__":
    inpect_env()
    random_agent()