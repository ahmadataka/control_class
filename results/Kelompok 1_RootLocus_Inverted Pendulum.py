import gym
import numpy as np
import control
from control.matlab import *  # MATLAB-like functions
from matplotlib import pyplot as plt 
import math
import time


env = gym.make('CartPole-v0')
#env.env.seed(1) 
env.action_space.seed(2)     # seed for reproducibility
obs = env.reset()

lp = 0.5
mp = 0.1
mk = 1.0
mt = mp+mk
g = 9.8


# Implement the transfer function here
num = np.array([1.46])
denum = np.array([1, 0, -15.575])
sys = TransferFunction(num, denum)

# Check Root Locus if needed
rlist, klist = rlocus(sys)
plt.show()

# MAKE COMPENSATOR HERE BASED ON ROOT LOCUS
num1 = np.array([1, 0.4683])
denum1 = np.array([1, 13.345])
gain_com = TransferFunction(num1, denum1)

# Combine the Compensator with the Plant
sys_com = series(gain_com, sys)
print(sys_com)

# Check the Root Locus again
rlist, klist = rlocus(sys_com)
plt.show()

# Find the proper gain
gain = np.array([0.5])

final_sys = feedback(series(gain, sys_com))
rlist, klist = rlocus(final_sys)
plt.show()
print(final_sys)
# Check the closed-loop poles with the gain
(p , z ) = pzmap(final_sys)
print(p)
print(z)


# FROM HERE, DO NOT MODIFY!
import scipy
num, denum = tfdata(series(gain, gain_com))
A_com, B_com, C_com, D_com = scipy.signal.tf2ss(list(num[0][0]), list(denum[0][0]))
#print(A_com)
#print(B_com)

theta_t = 0.0
dt = 0.02
x = np.array([[0]])
reward_total = 0
for _ in range(1000):
    observation = env.reset()
    theta = observation[2]

    # Root Locus Controller
    error_ = theta_t - theta
    error_np = np.array([[error_]])
    
    x_dot = A_com@x+B_com@error_np
    y_comp = C_com@x+D_com@error_np
    x = x + x_dot*dt
    u = y_comp[0,0]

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

    observation, reward, terminated, info = env.step(action)

    u_before = u
    error_before = error_
    env.render()
    print(theta)
    print("error:", error_)
    print("input:", u)
    print("state:", x)
    time.sleep(dt)
    
    reward_total = reward_total+reward

    ## Test
    if terminated:
        print('done')
        print(reward_total)
        observation = env.reset()
        break
env.close()
print(reward_total)