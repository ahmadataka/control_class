"""
CHALLENGE 1: FULL-STATE COMPENSATOR
GROUP 15
FINAL PROJECT - MODERN CONTROL DESIGN

M. Nurhafiz Sidiq, Naufal Mu'afi, Kevin Christian
Naufal Aditya, Alfareza RAhardian
"""

# import the required modul
import gym
import numpy as np
import pygame
import matplotlib.pyplot as plt
from control.matlab import *


# set up the simulation environment with CartPoleEnv class
env = gym.make("CartPole-v0")

# declare the initial position of the cart pole
obs = np.array(env.reset())
print(f"The Initial Observation of the Environment:\n{obs}\n")

# temporary variable for reward count
reward_total = 0


"""
====================================================================

CONTROL VARIABLE PROPERTY

====================================================================
"""

# System Initialize
lp = 0.5
mp = 0.1
mk = 1.0
mt = mp+mk
g = 9.8


# ===== define the system represrentation matrix =====

# Matrix A
A = np.array([[0, 1, 0, 0],
              [0, 0, ((mp*lp*-1)/(mt)) * (g/(lp*((4/3)-(mp/mt)))), 0],
              [0, 0, 0, 1],
              [0, 0, (g/(lp*((4/3)-(mp/mt)))), 0]])

print(f"Matrix A = {A}\n")

# Matrix B
B = np.array([[0],
              [(1/(mt))+(((mp*lp*-1)/(mt))*(-1 / (mt*(lp*((4/3)-(mp/mt))))))],
              [0],
              [-1/(mt*(lp*((4/3)-(mp/mt))))]])
print(f"Matrix B = {B}\n")

# Matrix C
C = np.array([[1, 0, 0, 0],
              [0, 0, 1, 0]])

# Matrix D
D = np.array([[0],
              [0]])

# State Space Representation
# A = np.array([[0, 1, 0, 0], [0, 0, -0.717, 0], [0, 0, 0, 1], [0, 0, 15.77, 0]])
# B = np.array([[0], [0.9756], [0], [-1.463]])
# C = np.array([[1, 0, 0, 0], [0, 0, 1, 0]])
# D = np.array([[0]])


# Pole placement for K
pk = np.array([[-0.5 + 0.5j], [-0.5 - 0.5j], [-15+5j], [-15-5j]])

# Pole Placement for L
pl = 2*pk 

# Matrix K
K = place(A, B, pk)

# Matrix L
AT = np.transpose(A)
CT = np.transpose(C)

LT = place(AT, CT, pl)
L = np.transpose(LT)


# Initialize the x_hat
x_hat = np.array([[0],
                  [0],
                  [0],
                  [0]])

# Initialize the first dt
dt = 0.0001

x_array = []
i_array = []
x_hat_array = []
u_array = []
q_array = []


"""
====================================================================

START THE ENVIRONMENT

====================================================================
"""

# create a state controller for the action to the environment
def apply_state_controller(K, x):
    # State Feedback
    u = -K@x
        
    if u > 0:
        return 1, u     # if force_dem > 0 -> move cart right
    else:
        return 0, u     # if force_dem <= 0 -> move cart left

# apply a full-state compensator into the plant
def fs_compensator(A, B, C, D, L, x0, x_hat0, u, dt):
    x_hat = x_hat0
    x = np.transpose(np.array([x0]))
    y = C@x + D@u
    x_dot = A@x + B@u    
    x = x + x_dot*dt
    x_hat_dot = A@x_hat + B@u + L@(y-C@x_hat)
    x_hat = x_hat + x_hat_dot*dt    

    return x, x_hat

# start time to count the computation
t = 0
prev_time = pygame.time.get_ticks()


# let's we play! Here we go!
for i in range(1000):
    # start to visualize the environment: Cart Pole
    env.render()
        
    curr_time = pygame.time.get_ticks()
    dt = (curr_time - prev_time)/1000
    prev_time = curr_time
    
    # get force direction (action) and force value (force)
    action, force = apply_state_controller(K, x_hat)

    # apply the full-state compensator
    x, x_hat = fs_compensator(A, B, C, D, L, obs, x_hat, force, dt)      

    # absolute value, since 'action' determines the sign, F_min = -10N, F_max = 10N
    abs_force = abs(float(np.clip(force, -10, 10)))

    # change magnitute of the applied force in CartPole
    env.env.force_mag = abs_force

    # apply action
    obs, reward, done, _ = env.step(action)  
    
    reward_total = reward_total+reward    
    
    # get value of theta
    q = x[2]
    
    x_array.append(x)    
    x_hat_array.append(x_hat)    
    i_array.append(i)     
    u_array.append(abs(abs_force))
    q_array.append(abs(q))

    if done or reward_total == 200:
        print(f'Terminated after {i+1} iterations.')
        print(f"Total Reward = {reward_total}")
        break

# close the environment window to avoid force quit
env.close()

# calculate the average of the force
print(f"Force Average = {sum(u_array)/len(u_array):.5f} Newton")
print(f"Maximum Angle Overshoot = {float(max(q_array)):.5f} Rad")
print(f"Steady State error of theta = {float(sum(q_array))/len(q_array):.5f} Rad")

"""
====================================================================

PLOT THE SIMULATION

====================================================================
"""

x_array = np.array(x_array)
x_hat_array = np.array(x_hat_array)
i_array = np.array(i_array)
sub = ["x", "x dot", "q", "q dot"]

subplots = []
datapoints, state_num, _ = x_array.shape

fig, ax = plt.subplots(state_num, sharex=True)
fig.suptitle("Plot of The System Response respect to Iterations")

for i in range(0, state_num):
      ax[i].plot(i_array[:], x_array[:, i], '-b', lw=1)      
      ax[i].grid()
      ax[i].plot(i_array[:], x_array[:, i], '-b', lw=1)
      ax[i].plot(i_array[:], x_hat_array[:, i], '--r', lw=1)
      ax[i].grid()
fig.tight_layout()


plt.show()