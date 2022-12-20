import gym
import time
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import control

# get environment
env = gym.make('CartPole-v1', render_mode = 'human')
obs, info = env.reset(seed=1)
obs = env.reset()
reward_total = 0
obs = env.reset()[0]

l = 0.5
mp = 0.1
mc = 1.0
g = 9.8

p = l*(4/3 - mp/mc+mp)
J = -(mp+l)*g/(mc+mp)*p
Q = g/p
W = (1/(mc+mp))+(mp+l/((mc+mp)*p))
M = (-1/(mc+mp)*p)


A = np.array([[0, 0, 1, 0],
              [0, 0, 0, 1],
              [0, J, 0, 0],
              [0, Q, 0, 0]])
B = np.array([[0],
              [0],
              [W],
              [M]])
C = np.array([[1, 0, 0, 0],
             [0, 1, 0, 0]])

D = np.array([[0]])

#u = np.zeros(A.shape[0])
u = np.empty(0)
t = 0
T = 5
dt = 0.01

Aaa = np.array([[0, 0],
               [0, 0]])
Aab = np.array([[1, 0],
               [0, 1]])
Aba = np.array([[0, J],
               [0, Q]])
Abb = np.array([[0, 0],
               [0, 0]])

Ba = np.array([[0],
            [0]])
Bb = np.array([[W],
            [M]])

xb_hat = np.array([[1],
                   [2]])


K = np.array([[498.5121, 361.4213, 341.1191, 145.4972]])

L = np.array([[10, 0],
              [0, 18]])

xc = np.array([[0], [0]])

x_1 = obs[0]
x_2 = obs[1]
x_3 = obs[2]
x_4 = obs[3]
x_hat = np.array([[x_1],
                [x_2],
                [x_1],
                [x_3]])

def compensator(Aaa, Aab, Aba, Abb, Ba, Bb, C, x, xb_hat, x_hat, dt, K, L, t, u):

    ## State Feedback
    u = -K@x_hat
    y = C@x

    # State Estimator
    xc = xb_hat - L@y

    #xc_dot = Abb@xb_hat + Aba@y + Bb@u - L@(Aaa@y + Ba@u + Aab@xb_hat)
    xc_dot = (Abb-L@Aab)@xb_hat + (Aba-L@Aaa)@y + (Bb-L@Ba)@u

    xc = xc + xc_dot*dt

    xb_hat = xc + L@y
    
    x_hat_dot = np.array([[y[0]],
                    [xb_hat[0]],
                    [y[1]],
                    [xb_hat[1]]])
    t = t*dt
    x = x_hat_dot
    #print(y)


    if u > 0:
      return (1, u, x_hat, xb_hat, t)     # if force_dem > 0 -> move cart right
    else:
      return (0, u, x_hat, xb_hat, t)     # if force_dem <= 0 -> move cart left


for i in range(200):
    env.render()
 
    # get force direction (action) and force value (force)

    # MODIFY THIS PART
    action, force, x_hat, xb_hat, t = compensator(Aaa, Aab, Aba, Abb, Ba, Bb, C, obs, xb_hat, x_hat, dt, K, L, t, u)
    
    # absolute value, since 'action' determines the sign, F_min = -10N, F_max = 10N
    abs_force = abs(float(np.clip(force, -10, 10)))
    
    # change magnitute of the applied force in CartPole
    env.env.force_mag = abs_force

    # apply action
    obs = np.array([[obs[0]],
                [obs[2]],
                [obs[1]],
                [obs[3]]])
    obs, reward, done, info, _ = env.step(action)

    
    reward_total = reward_total+reward
    if done:
        print(f'Terminated after {i+1} iterations.')
        print(reward_total)
        observation = env.reset()
        break

env.close()
print(reward_total)