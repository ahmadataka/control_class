import gym
import time
import numpy as np
import matplotlib
import matplotlib.pyplot as plt

l = 0.5
mp = 0.1
mc = 1.0
g = 9.8

p = l*(4/3 - mp/mc+mp)
J = -(mp+l)*g/(mc+mp)*p
Q = g/p
W = (1/(mc+mp))+(mp+l/((mc+mp)*p))
M = (-1/(mc+mp)*p)


A = np.array([[0, 1, 0, 0],
              [0, 0, J, 0],
              [0, 0, 0, 1],
              [0, 0, Q, 0]])
B = np.array([[0],
              [W],
              [0],
              [M]])
C = np.array([[1, 0, 0, 0],
             [0, 0, 1, 0]])
D = np.array([[0]])

x_0 = np.array([[10],
                [5],
               [7],
               [2]])

x_hat_0 = np.array([[1],
                [-2],
                [3],
                [-4]])
u = np.zeros(A.shape[0])
T = 5
dt = 0.02

#declare the function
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


K = np.array ([[498.5121, 361.4213, 341.1191, 145.4972]])
L = np.array ([[13.2331, 2.4826], 
      [40.0646, 14.3171], 
      [2.4888, 13.7669], 
      [17.9141, 58.6354]])

def compensator(A, B, C, D, x_0, x_hat_0, u, dt, T, K, L):
  x = x_0
  x_hat = x_hat_0
  t = 0

  #while (t<T):

  ## State Feedback
  u = -np.dot(K, x_hat)
  x_dot = f_linear(A, B, x, u)
  y = g_linear(C, D, x, u)
  x = x + x_dot*dt

  ## STate Estimator
  x_hat_dot = f_hat(A, B, C, x_hat, u, L, y)
  y_hat = g_hat(C, D, x_hat, u)
  x_hat = x_hat + x_hat_dot*dt
  t = t + dt
  #u = -np.dot(K, x_hat)
  #print(u)

  if u > 0:
      return (1, u)     # if force_dem > 0 -> move cart right
  else:
      return (0, u)     # if force_dem <= 0 -> move cart left


# get environment
env = gym.make('CartPole-v0')
observation= env.reset()
obs = env.reset()
reward_total = 0

dataforce = []
datastep = []
cartpos = []
cartvelo = []
poleang = []
polevelo = []


for i in range(200):
    env.render()
    obs = env.reset()[0]
    # get force direction (action) and force value (force)

    # MODIFY THIS PART
    action, force = compensator(A, B, C, D, obs, x_hat_0, u, dt, T, K, L)    
    
    dataforce.append(force)
    datastep.append(i)
    cartpos.append(obs[0])
    cartvelo.append(obs[1])
    poleang.append(obs[2])
    polevelo.append(obs[3])
    
    # absolute value, since 'action' determines the sign, F_min = -10N, F_max = 10N
    abs_force = abs(float(np.clip(force, -10, 10)))
    
    # change magnitute of the applied force in CartPole
    env.env.force_mag = abs_force

    # apply action
    obs, reward, done, info = env.step(action)

    reward_total = reward_total+reward
    if done:
        print(f'Terminated after {i+1} iterations.')
        print(reward_total)
        observation = env.reset()
        break

env.close()
print(reward_total)

fig, axs = plt.subplots(5)
fig.suptitle('Plot Grafik Force dan Semua State')
axs[0].plot(datastep, dataforce)
axs[1].plot(datastep, cartpos)
axs[2].plot(datastep, cartvelo)
axs[3].plot(datastep, poleang)
axs[4].plot(datastep, polevelo)
plt.show()