import gym
import numpy as np

from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env

from continuous_cartpole import ContinuousCartPoleEnv

env = ContinuousCartPoleEnv()

model = PPO("MlpPolicy", env, verbose=1)
model.learn(total_timesteps=250000)
model.save("ppo_pendulum")
print("Done")