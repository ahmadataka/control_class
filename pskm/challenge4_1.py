# import library 
import gym
import numpy as np
import matplotlib.pyplot as plt

# variable
lp = 0.5
mp = 0.1
mk = 1.0
mt = mp + mk
g = 9.8

# get environment
env = gym.make('CartPole-v0', render_mode = 'human')
# env.env.seed(1)
obs = np.array(env.reset()[0])
print("obs: ", obs)
reward_total = 0

A = np.array([[0, 1, 0, 0],
              [0, 0, -0.709, 0],
              [0, 0, 0, 1],
              [0, 0, 15.775, 0]])

B = np.array([[0],
              [0.974],
              [0],
              [-1.463]])

Q = np.array([[250, 0, 0, 0],
              [0, 150, 0, 0],
              [0, 0, 250, 0],
              [0, 0, 0, 150]])

R = np.array([[0.05]])

x_hat = np.array([[0],
                  [0],
                  [0],
                  [0]])

x_array = []
y_array = []
t_array = []
x_hat_array = []

# get riccati solver
from scipy import linalg

# solve ricatti equation
P = linalg.solve_continuous_are(A, B, Q, R)

# calculate optimal controller gain
K = np.dot(np.linalg.inv(R),
           np.dot(B.T, P))
print("K: ", K)

def apply_state_controller(K, x_hat):
    # feedback controller
    u = -np.dot(K, x_hat)   # u = -Kx
    if u > 0:
        return 1, u     # if force_dem > 0 -> move cart right
    else:
        return 0, u     # if force_dem <= 0 -> move cart left

for i in range(1000):
    env.render()

    # get force direction (action) and force value (force)
    action, force = apply_state_controller(K, obs)
    
    # absolute value, since 'action' determines the sign, F_min = -10N, F_max = 10N
    abs_force = abs(float(np.clip(force, -10, 10)))
    
    # change magnitute of the applied force in CartPole
    env.env.force_mag = abs_force

    x_array.append(obs)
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

# plot
subplots = []
datapoints, state_num = x_array.shape

fig, ax = plt.subplots(state_num, sharex=True)
fig.suptitle("System Response's Plot")

for i in range(0, state_num):
  ax[i].plot(t_array[:], x_array[:, i], '-b', lw = 1)
  ax[i].plot(t_array[:], x_hat_array[:, i], '--r', lw = 1)    
  ax[i].grid()

plt.show()