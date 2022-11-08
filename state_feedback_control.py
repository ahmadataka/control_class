import gym
from control.matlab import *  # MATLAB-like functions
from matplotlib import pyplot as plt 
import math
import time
import numpy as np

env = gym.make("Pendulum-v1")
observation = env.reset()

mass = 1.0
length = 1.0
gravity = 10.0

state = np.zeros((2,1))
gain_feedback = np.array([[3+3*gravity/(2*length)*mass*length**2/3.0, 4*mass*length**2/3]])
error_before = 0
u_before = 0
theta_t = math.pi/6
dt = 0.05
gain = 0.2
for _ in range(1000):
    print(observation)
    theta = math.atan2(observation[1],observation[0])
    print(theta)

    # State Feedback Controller
    state = np.array([[theta],[observation[2]]])
    control_signal = -gain_feedback@state
    u = control_signal[0,0]
    observation, _, terminated, _ = env.step([u])
    
    env.render()
    # print(error_)
    print(u)
    # time.sleep(1)
    ## Test
    if terminated:
        print('done')
        observation = env.reset()
env.close()