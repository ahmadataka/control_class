from pathlib import Path
import sys

import numpy as np
import gym
# from stable_baselines3 import DDPG
# from stable_baselines3.common.noise import NormalActionNoise, OrnsteinUhlenbeckActionNoise
from stable_baselines3 import PPO

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENT_DIR = ROOT / "experiment"
MODEL_PATH = ROOT / "models" / "ppo_pendulum"
sys.path.insert(0, str(ROOT))

from continuous_cartpole import ContinuousCartPoleEnv

env = ContinuousCartPoleEnv()
observation = env.reset()
print(observation)

# Load the trained agent
model = PPO.load(MODEL_PATH, env=env)
# model = DDPG.load("ddpg_pendulum", env=env)

obs = env.reset()
print(obs)

t_array = []
theta_array = []
force_array = []
T = 0
reward_total = 0
dt = 0.02

for i in range(200):
    theta = obs[2]
    action, _state = model.predict(obs, deterministic=True)
    print(action)
    obs, reward, done, info = env.step(action)
    print(obs)
    env.render()
    reward_total = reward_total+reward

    t_array.append(T)
    theta_array.append(theta)
    force_array.append(action)
    T = T + dt
    # print(i)
    if done:
      obs = env.reset()

env.close()

## Calculate performance
def perform_calc(y_array,t_array):
  y_max = np.amax(y_array)
  y_min = np.amin(y_array)
  y_ss = np.average(y_array[-101:-1] - y_min)

  # Overshoot (in Percentage)
  OV = ((y_max-y_min)/y_ss - 1)*100
  if (OV < 1e-6) : OV = 0

  # Peak Time
  peak_idx = np.argmax(y_array)
  peak_time = t_array[peak_idx]

  # Settling Time
  TH = 0.02  # 2 % Criterion
  y_set = 0
  n_set = 0
  n_prev = 0
  datapoints = len(t_array)
  for n in range(0,datapoints):
    if (np.abs(y_array[n,:] - y_min - y_ss) <= TH*y_ss) and (n_prev == 0):
      y_set = y_array[n,:]
      n_set = n
      n_prev = 1
    elif (np.abs(y_array[n,:] - y_min - y_ss) > TH*y_ss):
      n_prev = 0
  settling_time = t_array[n_set]

  return OV, peak_time,settling_time, y_min, y_max, y_ss
theta_array = np.array(theta_array).reshape((len(theta_array),1))
t_array = np.array(t_array).reshape((len(t_array),1))
force_array = np.array(force_array).reshape((len(force_array),1))
theta_t_array = np.hstack((theta_array,t_array))
theta_t_array = np.hstack((theta_t_array,force_array))
OV, peak_time, settling_time, y_min, y_max, y_ss= perform_calc(theta_array, np.array(t_array))

score = 0
if reward_total==200:
  score = 70
if OV<=5:
  score = score + 10
elif OV>5 and OV<=10:
  score = score + 5
if peak_time<0.1:
  score = score + 10
elif peak_time>0.1 and peak_time<=0.5:
  score = score + 5

five_degree = 0.0436332*2
if y_ss<0.5*five_degree:
  score = score + 10
elif y_ss>0.5*five_degree and y_ss<=five_degree:
  score = score + 5

score, OV, peak_time, settling_time, y_min, y_max, y_ss

np.savetxt(EXPERIMENT_DIR / 'cartpole_PPO.csv', theta_t_array, delimiter = ",")
performance = np.array([[score], [OV],[peak_time], [settling_time], [y_min], [y_max], [y_ss]])
np.savetxt(EXPERIMENT_DIR / 'cartpole_PPO_performance.csv', performance, delimiter = ",")
