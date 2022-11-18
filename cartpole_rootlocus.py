import gym
import numpy as np
from control.matlab import *  # MATLAB-like functions
from matplotlib import pyplot as plt 
import math
import time

env = gym.make('CartPole-v0')
env.env.seed(1)     # seed for reproducibility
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

gain_com = TransferFunction((1, -math.sqrt(a)),(1,0))
print(gain_com)
sys_com = series(gain_com, sys)
print(sys_com)

rlist, klist = rlocus(sys_com)
plt.show()

error_before = 0
u_before = 0
theta_t = 0.0
dt = 0.05
gain = 0.2
observation = env.reset()
for _ in range(100):
    theta = observation[2]

    # Root Locus Controller
    error_ = theta_t - theta
    delta_error = error_ - error_before
    delta_u = u_before*3.972*dt+1/gain*delta_error
    u = u_before+delta_u
    
    # Negative u:
    if u>0:
        action = 0
    else:
        action = 1
    
    force = np.resize(u, (1,1))

    # absolute value, since 'action' determines the sign, F_min = -10N, F_max = 10N
    abs_force = abs(float(np.clip(force, -10, 10)))
    
    # change magnitute of the applied force in CartPole
    env.env.force_mag = abs_force

    observation, _, terminated, _ = env.step(action)
    
    u_before = u
    error_before = error_
    env.render()
    print(error_)
    print(u)
    time.sleep(dt)
    ## Test
    if terminated:
        print('done')
        observation = env.reset()
env.close()