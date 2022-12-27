import gym
from stable_baselines3 import DDPG
from stable_baselines3.common.noise import NormalActionNoise, OrnsteinUhlenbeckActionNoise
from stable_baselines3 import PPO

from continuous_cartpole import ContinuousCartPoleEnv

env = ContinuousCartPoleEnv()
observation = env.reset()
print(observation)

# Load the trained agent
model = PPO.load("ppo_soft_robot", env=env)
# model = DDPG.load("ddpg_pendulum", env=env)

obs = env.reset()
print(obs)
for i in range(500):
    action, _state = model.predict(obs, deterministic=True)
    print(action)
    obs, reward, done, info = env.step(action)
    print(obs)
    env.render()
    # print(i)
    if done:
      obs = env.reset()