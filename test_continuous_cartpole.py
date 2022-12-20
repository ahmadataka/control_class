import gym
from continuous_cartpole import ContinuousCartPoleEnv

env = ContinuousCartPoleEnv()
observation = env.reset()

for _ in range(100):
    action = env.action_space.sample()
    observation, _, terminated, _ = env.step(action)
    print(observation)
    print(action)
    env.render()
    ## Test
    if terminated:
        print('done')
        observation = env.reset()
env.close()