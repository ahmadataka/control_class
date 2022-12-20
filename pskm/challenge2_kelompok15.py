"""
CHALLENGE 2: REDUCED-ORDER COMPENSATOR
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

#print(f"Matrix A = {A}\n")

# Matrix B
B = np.array([[0],
              [(1/(mt))+(((mp*lp*-1)/(mt))*(-1 / (mt*(lp*((4/3)-(mp/mt))))))],
              [0],
              [-1/(mt*(lp*((4/3)-(mp/mt))))]])

#print(f"Matrix B = {B}\n")

# Matrix C
C = np.array([[1, 0, 0, 0],
              [0, 0, 1, 0]])

# Matrix D
D = np.array([[0],
              [0]])

# Pole placement for K
pk = np.array([[-4],
               [-1],
               [-5],
               [-2]])

# Pole placement for L
pl = 1*pk

# Matrix K
K = np.array(place(A, B, pk))

# Matrix L
AT = np.transpose(A)
CT = np.transpose(C)

LT = place(AT, CT, pl)
L = np.transpose(LT)
L = np.array(np.concatenate([L[1],
                             L[3]]))


# ===== REDUCED ORDER PROPERTY =====

# get the value of x
x = np.transpose(np.array([obs]))

# Initialize the initial condition for the system
xb_hat = np.array([[obs[1]],
                   [obs[3]]])

xc = np.array([[0],               
               [0]])

def f_linear(A, B, x, u):
    x_dot = A@x + B@u
    return x_dot

def g_linear(C, D, x, u):
    y = C@x + D@u
    return y


X_array = []
x_array = []
i_array = []
q_array = []
u_array = []
xb_hat_array = []


# ===== REDUCED ORDER PROPERTY =====
def f_xc_dot(A, B, xb_hat, u, L, y):
    
    # Initialize the reduced order matrix    
    
    Aaa = np.array([[A[0][0], A[0][2]], 
                    [A[2][0], A[2][2]]])
    
    Aab = np.array([[A[0][1], A[0][3]],
                    [A[2][1], A[2][3]]])
    
    Aba = np.array([[A[1][0], A[1][2]],
                    [A[3][0], A[3][2]]])
    
    Abb = np.array([[A[1][1], A[1][3]],
                    [A[3][1], A[3][3]]])

    Ba = np.concatenate([[B[0]],
                         [B[2]]])
    Bb = np.concatenate([[B[1]], 
                         [B[3]]])

    xc_dot = (Abb - L@Aab)@xb_hat + (Aba - L@Aaa)@y + (Bb-L@Ba)@u

    return xc_dot


def ro_compensator(A, B, xa, xb_hat, xc, u, dt, L):    
    y = xa

    xc_dot = f_xc_dot(A, B, xb_hat, u, L, y)

    xc = xc + xc_dot*dt
    xb_hat = xc + L@y

    x = np.array([xa[0],
                  xb_hat[0],
                  xa[1],
                  xb_hat[1]])

    return x, xb_hat, xc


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


# start time to count the computation
t = 0
prev_time = pygame.time.get_ticks()

# let's we play! Here we go!
for i in range(1000):
    # start to visualize the environment: Cart Pole
    env.render()
    
    # get force direction (action) and force value (force)
    action, force = apply_state_controller(K, x)    
    
    curr_time = pygame.time.get_ticks()
    dt = (curr_time - prev_time)/1000
    prev_time = curr_time
    
    X = np.array(obs)
    
    xa = np.array([[obs[0]],
                   [obs[2]]])
    
    # apply the reduced-order compensator
    x, xb_hat, xc = ro_compensator(A, B, xa, xb_hat, xc, force, dt, L)

    # absolute value, since 'action' determines the sign, F_min = -10N, F_max = 10N
    abs_force = abs(float(np.clip(force, -10, 10)))

    # change magnitute of the applied force in CartPole
    env.env.force_mag = abs_force

    # apply action
    obs, reward, done, _= env.step(action)        
    
    reward_total = reward_total+reward
    
    q = x[2]
    
    X_array.append(X)
    x_array.append(x)
    xb_hat_array.append(np.array([      [0], 
                                  xb_hat[0], 
                                        [0], 
                                  xb_hat[1]]))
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
print(f"Force Average = {sum(u_array)/len(u_array)}")
print(f"Maximum Angle Overshoot = {float(max(q_array)):.5f} Rad")
print(f"Steady State error of theta = {float(sum(q_array))/len(q_array):.5f} Rad")

"""
====================================================================

PLOT THE SIMULATION

====================================================================
"""

X_array = np.array(X_array)
x_array = np.array(x_array)
xb_hat_array = np.array(xb_hat_array)
i_array = np.array(i_array)
sub = ["x", "x dot", "q", "q dot"]

subplots = []
datapoints, state_num, _ = x_array.shape

fig, ax = plt.subplots(state_num, sharex=True)
fig.suptitle("Plot of The System Response by Iterations")

for i in range(0, state_num):
  ax[i].plot(i_array[:], X_array[:, i], '-b')
  if i % 2 != 0:
      ax[i].plot(i_array[:], xb_hat_array[:, i], '--r')
  ax[i].legend([sub[i], sub[i] + ' hat'])
  ax[i].set_title(sub[i])
  ax[i].grid()
fig.tight_layout()

plt.show()
