# %%
import gym
import numpy as np
import matplotlib.pyplot as plt
import pygame

previous_time = pygame.time.get_ticks()

x_hat = previous_time

def f_linear(A, B, x, u):
  x_dot = A@x + B@u
  return x_dot

def g_linear(C, D, x, u):
  y = C@x + D@u
  return y

def f_hat(A, B, C, x_hat, u, L, y):
  x_hat_dot = A@x_hat + B@u + L@(y-C@x_hat)
  return x_hat_dot

def g_hat(C, D, x_hat, u):
  y_hat = C@x_hat + D@u
  return y_hat
#K dan L Indra
#pk = [-15; -20; -2+i*2; -2-i*2];
#pl = [-20; -20; -2+i*2; -2-i*2];
#K = np.array([[-14.6429, -17.2228, -89.5586, -23.0985]])
#L = np.array([[45.4027, -7.3383],
#              [448.6229, -134.8491],
#              [-6.3295, 39.5973],
#              [-108.4961, 340.7765]])

K = np.array([[-12.5510,  -15.0612,  -81.3307,  -20.9741]])
L = np.array([[44.7533,   -7.2318],
              [435.8783, -131.0008],
              [-6.2374,   39.0260],
              [-105.3741,  331.4590]])

# get environment
env = gym.make('CartPole-v0')
#env.env.seed(1)     # seed for reproducibility
obs = np.array(env.reset()[0])
reward_total = 0

# ADD SOMETHING HERE
A = np.array([[0, 1, 0, 0],
              [0, 0, -0.709, 0],
              [0, 0, 0, 1],
              [0, 0, 15.775, 0]])
B = np.array([[0],
              [0.974],
              [0],
              [-1.463]])
C = np.array([[1, 0, 0, 0],
              [0, 0, 1, 0]])
D = np.array([[0]])

x_hat = np.array([[0],
                [0],
                [0],
                [0]])
x_array = []
y_array = []
t_array = []
x_hat_array = []

def apply_state_controller(K, x):
    # feedback controller
   
    u = -np.dot(K,x)

    # MODIFY THIS PARTS
    if u > 0:
        return 1, u     # if force_dem > 0 -> move cart right
    else:
        return 0, u     # if force_dem <= 0 -> move cart left
for i in range(1000):
    env.render()
    # get force direction (action) and force value (force)
    
    # MODIFY THIS PART
    current_time = pygame.time.get_ticks()
    dt = (current_time - previous_time)/1000
    previous_time = current_time
    # print (dt)


    action, force = apply_state_controller(K, x_hat)
    
    x= np.transpose(np.array([obs]))
    y = g_linear(C, D, x, force)
    x_hat_dot = f_hat(A, B, C, x_hat, force, L, y)
    x_hat = x_hat + x_hat_dot*dt
    
    # absolute value, since 'action' determines the sign, F_min = -10N, F_max = 10N
    abs_force = abs(float(np.clip(force, -10, 10)))
    print("force : ",force)
    print("abs_force : ", abs_force)
    # change magnitute of the applied force in CartPole
    env.env.force_mag = abs_force

    x_array.append(x)
    x_hat_array.append(x_hat)
    t_array.append(i)
      
    # apply action
    obs, reward, done, _, _ = env.step(action)
    reward_total = reward_total+reward
    if done or reward_total == 200:
        print(f'Terminated after {i+1} iterations.')
        print(reward_total)
        break

env.close()

x_array = np.array(x_array)
x_hat_array = np.array(x_hat_array)
t_array = np.array(t_array)

subplots = []
datapoints, state_num, _ = x_array.shape

# 1. plot X
#  
for i in range(0,state_num):
  fig, ax = plt.subplots()
  subplots.append(ax)

for i in range(0,state_num):
  subplots[i].plot(t_array[:], x_array[:, i, 0], '-b')
  subplots[i].plot(t_array[:], x_hat_array[:, i, 0], '--r')
plt.show()

# %%