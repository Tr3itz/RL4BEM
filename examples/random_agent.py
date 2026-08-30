from livinglab.envs import LivingLabEnv
from livinglab.utils.wrappers import NormalizedSpaceWrapper


def init_env() -> LivingLabEnv:
    return LivingLabEnv.from_json(
        config='../config/no_battery/default_cooling.json', 
        update={'run_period': {
            'start': {
                'day': 1,
                'month': 6,
                'year': 2025,
            },
            'end': {
                'day': 30,
                'month': 6,
                'year': 2025,
            }
        }}
    )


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

    env.step(action=[1.0, 0.0])

    obs = env.observations(raw_obs=env.latest_obs, periodic_normalization=False, names=True)
    print(f'\nObservation at time step {env.episode_time_step}:\n{obs}')

    norm_obs = env.observations(raw_obs=env.latest_obs, normalize=True, periodic_normalization=True, names=True)
    print(f'\nNormalized Observation at time step {env.episode_time_step}:\n{norm_obs}')

    env.step(action=[0.5, 0.0])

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
    while not env.terminated:
        action = env.action_space.sample()
        _, _, _, _, info = env.step(action=action)

    print(f'\n=== RANDOM AGENT RESULTS ===')
    print(f"- Average reward: {info['reward']['mean']:.3f}")
    print(f"- Average discomfort: {info['kpis']['discomfort']:.4f}")
    print(f"- Average electricity consumption: {info['kpis']['net_electricity_consumption']:.3f}")

    env.close()


if __name__ == "__main__":
    inpect_env()
    random_agent()