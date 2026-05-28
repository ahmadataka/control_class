from pathlib import Path
import sys

import gym
import numpy as np
import control
import time 

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENT_DIR = ROOT / "experiment"
sys.path.insert(0, str(ROOT))

from continuous_cartpole import ContinuousCartPoleEnv

lp = 0.5
mp = 0.1
mk = 1.0
mt = mp+mk
g = 9.8

# state matrix
a = g/(lp*(4.0/3 - mp/(mp+mk)))
A = np.array([[0, 1, 0, 0],
              [0, 0, -mp*lp/mt*a, 0],
              [0, 0, 0, 1],
              [0, 0, a, 0]])

# input matrix
b = -1/(lp*(4.0/3 - mp/(mp+mk)))
B = np.array([[0], [(1-mp*lp*b/mt)/(mt)], [0], [b/mt]])

# output matrix
C = np.array([[1, 0, 0, 0],
                [0, 0, 1, 0]])

O_mat = np.vstack((C, C@A, C@A@A, C@A@A@A))
print(np.linalg.matrix_rank(O_mat))

K = control.place(A, B, [-1, -2, -3, -4])
K = np.array(K)

L = control.place(np.transpose(A), np.transpose(C), [-10, -20, -30, -40])
L = np.array(L)
L = np.transpose(L)

# get environment
# env = gym.make('CartPole-v0')
env = ContinuousCartPoleEnv()
# env.env.seed(1)     # seed for reproducibility
obs = env.reset()
reward_total = 0

# Initialize x_hat
x_hat = np.array([[0],
                [0],
                [0],
                [0]])
u = np.array([[0]])
delta_t = 0.02

def apply_state_controller(K, x):
    # feedback controller
    u = -np.dot(K, x)   # u = -Kx
    # print(u)
    if u > 0:
        return 1, u     # if force_dem > 0 -> move cart right
    else:
        return 0, u     # if force_dem <= 0 -> move cart left

# Copy this for scoring
t_array = []
theta_array = []
force_array = []
T = 0

for i in range(200):
    env.render()
    
    # get the output only:
    y = np.array([[obs[0]], [obs[2]]])
    
    #observer
    x_hat_dot = A@x_hat + B@u + L@(y-C@x_hat)
    x_hat = x_hat + x_hat_dot*delta_t
    print("x_hat:", x_hat)
    print("obs:", obs)
    # get force direction (action) and force value (force)

    action, force = apply_state_controller(K, x_hat)
    u = np.resize(force, (1,1))
    print("u:", u)

    # absolute value, since 'action' determines the sign, F_min = -10N, F_max = 10N
    # abs_force = abs(float(np.clip(force, -10, 10)))
    force = np.float32(np.clip(force, -10, 10))
    
    # change magnitute of the applied force in CartPole
    # env.env.force_mag = abs_force

    # apply action
    obs, reward, done, _ = env.step(force)

    reward_total = reward_total+reward

    # Copy this for scoring
    t_array.append(T)
    theta_array.append(obs[2])
    force_array.append(force)
    T = T + delta_t
    

    time.sleep(delta_t)
    if done:
        print(f'Terminated after {i+1} iterations.')
        print(reward_total)
        break

env.close()
print(reward_total)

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
  score = score+70
if OV<=30:
  score = score + 10
elif OV>30 and OV<=50:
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

np.savetxt(EXPERIMENT_DIR / 'cartpole_state_compensator.csv', theta_t_array, delimiter = ",")
performance = np.array([[score], [OV],[peak_time], [settling_time], [y_min], [y_max], [y_ss]])
np.savetxt(EXPERIMENT_DIR / 'cartpole_state_compensator_performance.csv', performance, delimiter = ",")
