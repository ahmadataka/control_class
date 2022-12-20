#!/usr/bin/env python
# coding: utf-8

# In[ ]:


import gym

import numpy as np
import matplotlib.pyplot as plt #####        self.tau = 0.02  # seconds between state updates


# get environment
env = gym.make('CartPole-v0')
env.env.seed(1)     
obs = env.reset()
reward_total = 0

# ADD SOMETHING HERE
#Matrix
A = np.array([[0, 1,0,0],
              [0, 0,-0.7,0],
              [0,0,0,1],
              [0,0,15.8,0]])
B = np.array([[0],
              [0.97],
              [0],
              [-1.466]])
C = np.array([[1, 0,0,0],
              [0,0,1,0]])
D = np.array([[0]])

dt=0.02

Aaa = np.array([[0, 0],
                [0, 0]])

Aab = np.array([[1, 0],
                [0, 1]])

Aba = np.array([[0, -0.7],
                [0, 15.8]])

Abb = np.array([[0, 0],
                [0, 0]])

Ba = np.array([[0],
               [0]])

Bb = np.array([[0.97],
               [-1.466]])


K = np.array([[-200000/23833,-770000/71499,-754790800/17469589, -873943000/52408767]])
L = np.array([[1,0],
              [0,1]])


obs_array = [] #########
x_hat_array = []

# Copy this for scoring
t_array = []
theta_array = []
T = 0
dt = 0.02

#Simulation
def apply_state_controller(x):
    u = -K@x   # u = -Kx
    if u > 0:
        action = 1
    else:
        action = 0 
    return action, u

def reduced_order_estimator(xb_hat, xc, x, u):
    y = C@x
    xc_dot = (Abb - L@Aab)@xb_hat + (Aba - L@Aaa)@y + (Bb - L@Ba)@u
    xc = xc + xc_dot*dt
    xb_hat = xc + L@y
    obs_hat = np.array([x[0], xb_hat[0], x[2], xb_hat[1]])
    return obs_hat, xc

#Initial xb hat
xb_hat = np.array([0, 0])
obs_hat = obs_hat = np.array([obs[0], xb_hat[0], obs[2], xb_hat[1]])
xc = 0

for i in range(400):
    env.render()
    
    # get force direction (action) and force value (force)

    # MODIFY THIS PART
    action, force = apply_state_controller(obs_hat)

    #Limit the force, F_min = -10N, F_max = 10N
    clip_force = np.clip(force, -10, 10)
    
    # absolute value, since 'action' determines the sign
    abs_force = np.abs(float(clip_force)) 
    
    # change magnitute of the applied force in CartPole
    env.env.force_mag = abs_force

    # apply action
    obs, reward, done, _ = env.step(action)

    obs_hat, xc = reduced_order_estimator(xb_hat, xc, obs, clip_force)
    
    obs_array.append(obs) #############
    x_hat_array.append(obs_hat)
    # Copy this for scoring
    t_array.append(T)
    theta_array.append(obs[2])
    T = T + dt
    
    reward_total = reward_total+reward
    if done:
        print(f'Terminated after {i+1} iterations.')
        print(reward_total)
        break

env.close()

# obs_array = np.array(obs_array)
# x_hat_array = np.array(x_hat_array)

# subplots = []
# datapoints, state_num = obs_array.shape

# for i in range(0,state_num):
#     fig, ax = plt.subplots()
#     subplots.append(ax)

# for i in range(0,state_num):
#     subplots[i].plot(np.linspace(0, 200*0.02, num=200),obs_array[:, i], '-b')
#     subplots[i].plot(np.linspace(0, 200*0.02, num=200), x_hat_array[:, i], '--r')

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
OV, peak_time, settling_time, y_min, y_max, y_ss= perform_calc(theta_array, np.array(t_array))

if reward_total==200:
  score = 70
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