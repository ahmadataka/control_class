import gym
import numpy as np
from control.matlab import *  # MATLAB-like functions
from matplotlib import pyplot as plt 
import math
import time
from control import input_output_response
from control.iosys import LinearIOSystem

env = gym.make('CartPole-v1')
env.env.seed(1)     # seed for reproducibility
obs = env.reset()

lp = 0.5
mp = 0.1
mk = 1.0
mt = mp+mk
g = 9.8

a = g/(lp*(4/3 - mp/(mp+mk)))

b = 1/(lp*(4/3 - mp/(mp+mk)))

c = b/(mp+mk)

#transfer function is c/(s^2 - a)

# Implement the transfer function here
num = (0, 0, c) 
denum = (1, 0, -a)
sys = TransferFunction(num, denum)
print(sys)

# Check Root Locus if needed
plt.figure(1)
rlist, klist = rlocus(sys)
plt.show()

# MAKE COMPENSATOR HERE BASED ON ROOT LOCUS
gain_com = TransferFunction((0, 1, 3.9988), (0, 1, 7.30418))

# Combine the Compensator with the Plant
sys_com = series(gain_com, sys)
print(sys_com)

# Check the Root Locus again
plt.figure(2)
rlist, klist = rlocus(sys_com)
plt.show()

# Find the proper gain
gain = 18
final_sys = feedback(series(gain, sys_com))

# Step input with unity feedback
sys_feedback = feedback(sys)
yout, T = step(sys_feedback)

#plot sistem both
plt.figure(3)
yout_new, T_new = step(sys_com)
plt.plot(T_new.T, yout_new.T, T.T, yout.T)
plt.show()

# Check the closed-loop poles with the gain
(p , z ) = pzmap(final_sys)
print(p)
print(z)


# FROM HERE, DO NOT MODIFY!
import scipy
num, denum = tfdata(series(gain, gain_com))
A_com, B_com, C_com, D_com = scipy.signal.tf2ss(list(num[0][0]), list(denum[0][0]))


theta_t = 0.0
dt = 0.02
x = np.array([[0]])
observation = env.reset()
reward_total = 0
for _ in range(1000):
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

    observation, reward, terminated, _ = env.step(action)
    
    u_before = u
    error_before = error_
    env.render()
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