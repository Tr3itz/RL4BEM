from gymnasium.envs.registration import register

register(
    id='LivingLabBenchmark-v0',
    entry_point="livinglab.envs:LivingLabEnv",
)