from pathlib import Path
import sys

import gym
import numpy as np
from control.matlab import *  # MATLAB-like functions
from matplotlib import pyplot as plt 
import math
import time
from control import input_output_response
from control.iosys import LinearIOSystem

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENT_DIR = ROOT / "experiment"
sys.path.insert(0, str(ROOT))

from continuous_cartpole import ContinuousCartPoleEnv

env = ContinuousCartPoleEnv()
# env.env.seed(1)     # seed for reproducibility
obs = env.reset()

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
C = np.array([[1, 0, 0, 0]])
D = np.zeros((1,1))

sys = ss2tf(A, B, C, D)


# Try redefining u
num = (b/(mt))
denum = (-1, 0, +a)
sys = TransferFunction(num, denum)
sys_feedback = feedback(sys)
print(sys)
print(sys_feedback)

rlist, klist = rlocus(sys)
plt.show()


## PID
## Target zeros, complex:
# sigma = math.sqrt(a)
# omega = 1.0
# Kp = 1.0
# T_d = 1.0/(2*sigma)
# T_i = 1.0/(T_d*(sigma**2+omega**2))
# gain_com = TransferFunction((1, 1.0/T_d, 1.0/(T_i*T_d)),(1.0/T_d,0))

## Target zeros, real:
## PD
sigma_1 = 0.0
sigma_2 = math.sqrt(a)
Kp = 1.0
T_d = 1.0/(sigma_1+sigma_2)
gain_com = TransferFunction((1, 1.0/T_d, 0),(1.0/T_d,0))

print(gain_com)
sys_com = series(gain_com, sys)
print(sys_com)

rlist, klist = rlocus(sys_com)
plt.show()

gain = 30
final_sys = feedback(series(gain, sys_com))
print(final_sys)

(p , z ) = pzmap(final_sys)
print(p)
print(z)


Kp = gain
Kd = Kp*T_d
Ki = 0

# Kp = 135
# Kd = 47.5
# Ki = 96.5

error_before = 0
integral_error = 0

theta_t = 0.0
dt = 0.02
x = np.array([[0]])
observation = env.reset()
reward_total = 0

t_array = []
theta_array = []
force_array = []
T = 0

for _ in range(200):
    theta = observation[2]

    # Root Locus Controller
    error_ = theta_t - theta
    integral_error = integral_error + error_*dt
    # delta_error = error_ - error_before
    # delta_u = u_before*3.972*dt+1/gain*delta_error
    # u = u_before+delta_u
    
    y_comp = Kp*error_+Kd*(error_-error_before)+Ki*(integral_error)
    u = y_comp

    # Negative u:
    # if u>0:
    #     action = 0
    # else:
    #     action = 1
    u = (-1)*u
    force = np.resize(u, (1,1))

    # absolute value, since 'action' determines the sign, F_min = -10N, F_max = 10N
    # abs_force = abs(float(np.clip(force, -10, 10)))
    force = np.float32(np.clip(force, -10, 10))
    
    # change magnitute of the applied force in CartPole
    # env.env.force_mag = abs_force

    observation, reward, terminated, _ = env.step(force)
    
    u_before = u
    error_before = error_
    env.render()
    print("error:", error_)
    print("input:", u)
    print("state:", x)
    time.sleep(dt)
    
    reward_total = reward_total+reward

    t_array.append(T)
    theta_array.append(theta)
    force_array.append(force)
    T = T + dt
    ## Test
    if terminated:
        print('done')
        print(reward_total)
        observation = env.reset()
        break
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

np.savetxt(EXPERIMENT_DIR / 'cartpole_PID.csv', theta_t_array, delimiter = ",")
performance = np.array([[score], [OV],[peak_time], [settling_time], [y_min], [y_max], [y_ss]])
np.savetxt(EXPERIMENT_DIR / 'cartpole_PID_performance.csv', performance, delimiter = ",")
