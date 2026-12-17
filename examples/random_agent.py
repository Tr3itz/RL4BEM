from rl4bem.envs import LivingLabEnv
from rl4bem.utils.wrappers import NormalizedSpaceWrapper


def init_env() -> LivingLabEnv:
    return LivingLabEnv.from_json(config='../config/envs/livinglab_padua_full_system_heating.json')


def inpect_env():
    env = init_env()

    print(f'##### LIVINGLAB ENV #####')
    print(f'Episode length: {env.episode_length}\n')
    print(f'Thermal Zones (n={len(env.zones)}): {[tz.name for tz in env.zones]}')
    print(f'Observation names:\n- Active: {env.active_observations}\n- Inactive: {env.inactive_observations}\n')
    print(f'Observation space:\n > low: {env.observation_space.low}\n > high: {env.observation_space.high}\n')
    print(f'Action space:\n{env.action_space}')
    print('##########################')

    env.reset()
    obs = env.observations(sync=False, periodic_normalization=False, names=True)
    print(f'\nObservation at time step {env.episode_time_step}:\n{obs}')

    norm_obs = env.observations(sync=False, normalize=True, periodic_normalization=True, names=True)
    print(f'\nNormalized Observation at time step {env.episode_time_step}:\n{norm_obs}')

    env.step(action=[0.0, 0.5, 0.5])

    obs = env.observations(sync=False, periodic_normalization=False, names=True)
    print(f'\nObservation at time step {env.episode_time_step}:\n{obs}')

    norm_obs = env.observations(sync=False, normalize=True, periodic_normalization=True, names=True)
    print(f'\nNormalized Observation at time step {env.episode_time_step}:\n{norm_obs}')

    env.step(action=[1.0, -1.0, 1.0])

    obs = env.observations(sync=False, periodic_normalization=False, names=True)
    print(f'\nObservation at time step {env.episode_time_step}:\n{obs}')
    
    norm_obs = env.observations(sync=False, normalize=True, periodic_normalization=True, names=True)
    print(f'\nNormalized Observation at time step {env.episode_time_step}:\n{norm_obs}')

    try:
        env.close()
    except AssertionError:
        pass


def random_agent():

    env = init_env()
    env.render_dir = f'{env.ep_service.out_dir}/render'
    env.render_step_freq = 24
    env = NormalizedSpaceWrapper(env=env)

    env.reset()
    done = False
    while not done:
        action = env.action_space.sample()
        _, _, terminated, truncated, info = env.step(action=action)
        done = terminated or truncated

    core_kpis = info['kpis']['core']
    zone_kpis = info['kpis']['zone']

    print(f'\n=== RANDOM AGENT RESULTS ===')
    print('CORE KPIs:')
    for kpi, value in core_kpis.items():
        print(f'  - {kpi}: {value:.2f}')
    print('ZONE KPIs:')
    for tz, kpis in zone_kpis.items():
        print(f'  >  {tz}:')
        for kpi, value in kpis.items():
            print(f'    - {kpi}: {value:.2f}')

    env.close()


if __name__ == "__main__":
    inpect_env()
    random_agent()