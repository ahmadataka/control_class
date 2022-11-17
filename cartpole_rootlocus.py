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
sys_feedback = feedback(sys)
print(sys)
print(sys_feedback)

rlist, klist = rlocus(sys)
plt.show()


rlist, klist = rlocus(sys_com)
plt.show()
error_before = 0
u_before = 0
theta_t = math.pi/4
dt = 0.05
gain = 0.2
for _ in range(100):
    print(observation)
    theta = math.atan2(observation[1],observation[0])
    print(theta)

    # Root Locus Controller
    # error_ = theta_t - theta
    # delta_error = error_ - error_before
    # delta_u = gain*(delta_error - math.sqrt(15)*error_*dt)
    # u = u_before+delta_u
    
    # PD Controller
    error_ = theta_t - theta
    delta_error = error_ - error_before
    u = 5*error_+0.1*delta_error

    observation, _, terminated, _ = env.step([u])
    
    u_before = u
    error_before = error_
    env.render()
    print(error_)
    print(u)
    time.sleep(1)
    ## Test
    if terminated:
        print('done')
        observation = env.reset()
env.close()