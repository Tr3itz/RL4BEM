import os
import numpy as np
import matplotlib.pyplot as plt
from typing import List, Mapping

from livinglab.envs import LivingLabEnv


def simulate(action: List[float]):
    env: LivingLabEnv = LivingLabEnv.from_json('../config/default.json')

    temp_h = np.zeros(env.episode_length+1, dtype=np.float32)

    env.reset()
    temp_h[0] = env.latest_obs['indoor_dry_bulb_temperature']
    while not env.terminated:
        env.step(action=action)
        temp_h[env.episode_time_step] = env.latest_obs['indoor_dry_bulb_temperature']

    return temp_h

def plot(res: Mapping[str, np.ndarray]):
    plt.figure(figsize=[10,5])

    for action, temp_h in res.items():
        plt.plot(temp_h, label=f'{action}')

    plt.xlabel('Hours [h]')
    plt.ylabel('Indoor Dry Bulb Temperature [°C]')
    plt.legend(title='MSHP Action', ncols=len(res), bbox_to_anchor=(0.8,1.17), title_fontproperties={'weight': 'bold'})
    plt.grid('on')
    os.makedirs('./misc', exist_ok=True)
    plt.savefig('./misc/thermal_dynamics.png', format='png')


if __name__ == '__main__':
    temp_no_control = simulate(action=[0.0,0.0])
    temp_25hp_control = simulate(action=[0.25,0.0])
    temp_50hp_control = simulate(action=[0.50,0.0])
    temp_75hp_control = simulate(action=[0.75,0.0])
    temp_full_control = simulate(action=[1.0,0.0])

    res = {
        '0.0': temp_no_control,
        '0.25': temp_25hp_control,
        '0.5': temp_50hp_control,
        '0.75': temp_75hp_control,
        '1.0': temp_full_control,
    }

    plot(res)