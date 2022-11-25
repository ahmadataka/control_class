import gym
import numpy as np
import control
import time 

lp = 0.5
mp = 0.1
mk = 1.0
mt = mp+mk
g = 9.8

# state matrix
a = g/(lp*(4.0/3 - mp/(mp+mk)))
A = np.array([[0, 1, 0, 0],
              [0, 0, -mp*lp/mt*a, 0],
              [0, 0, 0, 1],
              [0, 0, a, 0]])

# input matrix
b = -1/(lp*(4.0/3 - mp/(mp+mk)))
B = np.array([[0], [(1-mp*lp*b/mt)/(mt)], [0], [b/mt]])

# output matrix
C = np.array([[1, 0, 0, 0],
                [0, 0, 1, 0]])

O_mat = np.vstack((C, C@A, C@A@A, C@A@A@A))
print(np.linalg.matrix_rank(O_mat))

K = control.place(A, B, [-1, -2, -3, -4])
K = np.array(K)

L = control.place(np.transpose(A), np.transpose(C), [-10, -20, -30, -40])
L = np.array(L)
L = np.transpose(L)

# get environment
env = gym.make('CartPole-v0')
env.env.seed(1)     # seed for reproducibility
obs = env.reset()
reward_total = 0

# Initialize x_hat
x_hat = np.array([[0],
                [0],
                [0],
                [0]])
u = np.array([[0]])
delta_t = 0.01

def apply_state_controller(K, x):
    # feedback controller
    u = -np.dot(K, x)   # u = -Kx
    # print(u)
    if u > 0:
        return 1, u     # if force_dem > 0 -> move cart right
    else:
        return 0, u     # if force_dem <= 0 -> move cart left

for i in range(1000):
    env.render()
    
    # get the output only:
    y = np.array([[obs[0]], [obs[2]]])
    
    #observer
    x_hat_dot = A@x_hat + B@u + L@(y-C@x_hat)
    x_hat = x_hat + x_hat_dot*delta_t
    print("x_hat:", x_hat)
    print("obs:", obs)
    # get force direction (action) and force value (force)

    action, force = apply_state_controller(K, x_hat)
    u = np.resize(force, (1,1))
    print("u:", u)

    # absolute value, since 'action' determines the sign, F_min = -10N, F_max = 10N
    abs_force = abs(float(np.clip(force, -10, 10)))
    
    # change magnitute of the applied force in CartPole
    env.env.force_mag = abs_force

    # apply action
    obs, reward, done, _ = env.step(action)

    reward_total = reward_total+reward

    time.sleep(delta_t)
    if done:
        print(f'Terminated after {i+1} iterations.')
        print(reward_total)
        break

env.close()