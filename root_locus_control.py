import gym
from control.matlab import *  # MATLAB-like functions
from matplotlib import pyplot as plt 
import math
import time

env = gym.make("Pendulum-v1")
observation = env.reset()

mass = 1.0
length = 1.0
gravity = 10.0

num = (3/(mass*length))
denum = (1, 0, -((3*gravity)/(2*length)))
sys = TransferFunction(num, denum)
gain_com = TransferFunction((1, -math.sqrt(15)),(1,0))
sys_com = series(gain_com, sys)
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