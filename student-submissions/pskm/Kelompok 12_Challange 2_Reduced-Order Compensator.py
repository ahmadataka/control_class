# #!/usr/bin/env python
# # coding: utf-8

# # In[19]:


# get_ipython().system('pip install gym')
# get_ipython().system('pip install control')


# # In[13]:


import gym
import numpy as np
import matplotlib.pyplot as plt
from pygame import gfxdraw
import control

lp = 0.5
mp = 0.1
mk = 1.0
mt = mp+mk
g = 9.8

# get environment
env = gym.make('CartPole-v0')
obs = env.reset()
obs = np.array([obs[0],obs[2],obs[1],obs[3]])

reward_total = 0

# ADD SOMETHING HERE
def split(array, nrows, ncols):
    """Split a matrix into sub-matrices."""
    r, h = array.shape
    return (array.reshape(h//nrows, nrows, -1, ncols)
                 .swapaxes(1, 2)
                 .reshape(-1, nrows, ncols))

A = np.array([[0,0,1,0],
              [0,0,0,1],
              [0,-0.7167,0,0],
              [0,15.77,0,0]])
B = np.array([[0],[0],[0.98559],[-1.463]])
C = np.array([[1,0,0,0],
              [0,1,0,0]])
D = np.array([[0]])

Aaa, Aab, Aba, Abb = split(A,2,2)

K = control.place(A,B,[-1,-2,-9,-7])
L = control.place(Abb.T,Aab.T,[-20,-30]).T

t = 0
dt = 0.04

def g_linear(C,D,x):
    y = np.dot(C,x)
    return y

def f_hat_reduced(A,B,C,D,x_bhat,u,L,y):
    Ba, Bb = split(B,1,2)
    x_bhat = x_bhat.reshape(2,1)
    y = y.reshape(2,1)
    Ba = Ba.transpose()
    Bb = Bb.transpose()
    x_cdot = np.dot(Abb,x_bhat) + np.dot(Aba,y) + Bb*u - np.dot(L,(np.dot(Aaa,y) + Ba*u + np.dot(Aab,x_bhat)))
    return x_cdot.reshape(1,2)[0]
    
def g_hat(C,D,x_hat):
    y_hat = np.dot(C,x_hat)
    return y_hat   

y = g_linear(C,D,obs)
x_bhat = np.array([0,0])
x_c = x_bhat - np.dot(L,y)
x_hat = np.hstack((y,x_bhat))
    
def apply_state_controller(A, B, C, D, K, L, x, x_c, x_hat, t):
    # MODIFY THIS PARTS
    
    # reduced-order estimator
    u = -np.dot(K,x_hat)
    y = g_linear(C,D,x)
    x_bhat = x_hat[2:4]
    
    x_cdot = f_hat_reduced(A,B,C,D,x_bhat,u,L,y)
    x_c = x_c + x_cdot*dt
    
    x_bhat = x_c + np.dot(L,y)
    x_hat = np.hstack((y,x_bhat))
    y_hat = g_hat(C,D,x_hat)
    
    t = t + dt
    
    if u > 0:
        return 1, u, x, y, x_c, x_hat, y_hat, t     # if force_dem > 0 -> move cart right
    else:
        return 0, u, x, y, x_c, x_hat, y_hat, t     # if force_dem <= 0 -> move cart left

u_array = []
x_array = []
y_array = []
t_array = []
x_hat_array = []
y_hat_array = []    

for i in range(300):
    env.render()
    # get force direction (action) and force value (force)
    # MODIFY THIS PART
    action, force, x, y, x_c, x_hat, y_hat, t = apply_state_controller(A, B, C, D, K, L, obs, x_c, x_hat, t)
    
    u_array.append(force)
    x_array.append(x)
    y_array.append(y)
    x_hat_array.append(x_hat)
    y_hat_array.append(y_hat)
    t_array.append(t)
    
    # absolute value, since 'action' determines the sign, F_min = -10N, F_max = 10N
    abs_force = abs(float(np.clip(force, -10, 10)))
    
    # change magnitute of the applied force in CartPole
    env.env.force_mag = abs_force

    # apply action
    obs, reward, done, info = env.step(action)
    obs = np.array([obs[0],obs[2],obs[1],obs[3]])

    reward_total = reward_total+reward
    if done or reward_total==300:
        print(f'Terminated after {i+1} iterations.')
        print(reward_total)
        break
        
env.close()


# In[14]:


u_array = np.array(u_array)
x_array = np.array(x_array)
y_array = np.array(y_array)
x_hat_array = np.array(x_hat_array)
y_hat_array = np.array(y_hat_array)
t_array = np.array(t_array)

subplots = []

data_u, u_num = u_array.shape
datapoints, state_num = x_array.shape
_, output_num= y_array.shape
plotname = np.array(["u (force)","x (position)","theta (angle)","x_dot (velocity)","theta_dot (angular velocity)","y1 = x","y2 = theta"])

for i in range(0,u_num+state_num+output_num):
    fig, ax = plt.subplots()
    subplots.append(ax)
    ax.set_title("{}".format(plotname[i]))
    
for i in range(0,u_num):
    subplots[i].plot(t_array[:], u_array[:, i], '-b')

for i in range(0,state_num):
    subplots[u_num+i].plot(t_array[:], x_array[:, i], '-b')
    subplots[u_num+i].plot(t_array[:], x_hat_array[:, i], '--r')

for i in range(0,output_num):
    subplots[u_num+state_num+i].plot(t_array[:], y_array[:, i], '-b')
    subplots[u_num+state_num+i].plot(t_array[:], y_hat_array[:, i], '--r')


# In[ ]:




