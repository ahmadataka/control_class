import gym
import numpy as np
from control.matlab import *
import matplotlib.pyplot as plt

lp = 0.5
mp = 0.1
mk = 1.0
mt = mp+mk
g = 9.8

# get environment
env = gym.make('CartPole-v0')
# env.env.seed(1)     # seed for reproducibility
obs = np.array(env.reset())
reward_total = 0

# ADD SOMETHING HERE
# State Space
A = np.array([
    [0, 1, 0, 0],
    [0, 0, ((mp*lp*-1)/(mt)) * (g/(lp*((4/3)-(mp/mt)))), 0],
    [0, 0, 0, 1],
    [0, 0, (g/(lp*((4/3)-(mp/mt)))), 0]
])
print("A", A)
B = np.array([
    [0],
    [(1/(mt))+(((mp*lp*-1)/(mt))*(-1 / (mt*(lp*((4/3)-(mp/mt))))))],
    [0],
    [-1/(mt*(lp*((4/3)-(mp/mt))))]
])
print("B", B)
C = np.array([
    [1, 0, 0, 0],
    [0, 0, 1, 0]
])
print("C", C)
D = np.array([
    [0]
])
print("D", D)

pk = np.array([     # Pole placement for K
    [-7],
    [-6],
    [-5],
    [-8]
])
pl = np.array([     # Pole placement for L
    [-24],
    [-23],
    [-22],
    [-25]
])

# Cari K
K = place(A, B, pk)
print("K", K)

# Cari L
AT = np.transpose(A)
CT = np.transpose(C)

LT = place(AT, CT, pl)
L = np.transpose(LT)
print("L", L)


x = np.transpose(np.array([obs]))
x_hat = x   # assign initial x to initial x_hat


t_array = []
u_array = []
theta_array = []
x_array = []
x_hat_array = []


def apply_state_controller(K, x):
    # feedback controller
    # MODIFY THIS PARTS
    u = -K@x            # u = -Kx
    if u > 0:
        return 1, u     # if force_dem > 0 -> move cart right
    else:
        return 0, u     # if force_dem <= 0 -> move cart left


def f_linear(A, B, x, u):
    x_dot = A@x + B@u
    return x_dot


def g_linear(C, D, x, u):
    y = C@x + D@u
    return y


def f_hat(A, B, C, x_hat, u, L, y):
    x_hat_dot = A@x_hat + B@u + L@(y-C@x_hat)
    return x_hat_dot


def compensator(A, B, C, D, x, x_hat, u, dt, L):
    force = u

    x_dot = f_linear(A=A, B=B, x=x, u=force)
    y = g_linear(C=C, D=D, x=x, u=force)
    x = x + x_dot*dt

    x_hat_dot = f_hat(A=A, B=B, C=C, x_hat=x_hat, u=force, L=L, y=y)
    x_hat = x_hat + x_hat_dot*dt

    return x, x_hat


t = 0
dt = 0.02

# Copy this for scoring
t_array = []
theta_array = []
T = 0
dt = 0.02

for i in range(1000):
    env.render()

    # get force direction (action) and force value (force)

    # MODIFY THIS PART
    action, force = apply_state_controller(K=K, x=x_hat)

    x = np.transpose(np.array([obs]))
    x, x_hat = compensator(A=A, B=B, C=C, D=D, x=x,
                           x_hat=x_hat, u=force, dt=dt, L=L)

    t = t + dt
    t_array.append(t)
    u_array.append(force)
    theta_array.append(obs[2])
    x_array.append(x)
    x_hat_array.append(x_hat)

    # absolute value, since 'action' determines the sign, F_min = -10N, F_max = 10N
    abs_force = abs(float(np.clip(force, -10, 10)))

    print("force", force)
    print("abs_force", abs_force)

    # change magnitute of the applied force in CartPole
    env.env.force_mag = abs_force

    # apply action
    obs, reward, done, _ = env.step(action)

    reward_total = reward_total+reward
    # Copy this for scoring
    t_array.append(T)
    theta_array.append(obs[2])
    T = T + dt
    
    if done or i+1 == 200:
        print(f'Terminated after {i+1} iterations.')
        print(reward_total)
        break

env.close()

# t_array = np.array(t_array)
# x_array = np.array(x_array)
# x_hat_array = np.array(x_hat_array)

# _, state_num, _ = x_array.shape

# fig, axes = plt.subplots(state_num, sharex=True)
# fig.suptitle("Plot")

# for i in range(0, state_num):
#     axes[i].plot(t_array[:], x_array[:, i], '-b')
#     axes[i].plot(t_array[:], x_hat_array[:, i], '--r')
#     axes[i].grid()
# t_array = np.array(t_array)
# x_array = np.array(x_array)
# x_hat_array = np.array(x_hat_array)

# _, state_num, _ = x_array.shape

# fig, axes = plt.subplots(state_num, sharex=True)
# fig.suptitle("Plot")

# for i in range(0, state_num):
#     axes[i].plot(t_array[:], x_array[:, i], '-b')
#     axes[i].plot(t_array[:], x_hat_array[:, i], '--r')
#     axes[i].grid()

# plt.show()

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