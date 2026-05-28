from pathlib import Path
import sys

import gym
import numpy as np

from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from continuous_cartpole import ContinuousCartPoleEnv

env = ContinuousCartPoleEnv()

model = PPO("MlpPolicy", env, verbose=1)
model.learn(total_timesteps=250000)
model.save(ROOT / "models" / "ppo_pendulum")
print("Done")
