import gym
env = gym.make("Pendulum-v1")
observation = env.reset()

for _ in range(100):
    action = env.action_space.sample()
    observation, _, terminated, _ = env.step(action)
    print(observation)
    env.render()
    ## Test
    if terminated:
        print('done')
        observation = env.reset()
env.close()