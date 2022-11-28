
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


# Swap the states. All the known states should be put in the first rows.
A[:, [2, 1]] = A[:, [1, 2]]
A[[2, 1], :] = A[[1, 2], :]
B[[2, 1], :] = B[[1, 2], :]
C[:, [2, 1]] = C[:, [1, 2]]

# Calculate reduced-order state equation
n_known_states = C.shape[0]
n_unknown_states = A.shape[0]-n_known_states
size_A = A.shape[0]
A_aa = (A[0:n_known_states,0:n_known_states]).reshape((n_known_states,n_known_states))
A_ab = (A[0:n_known_states,n_known_states:size_A]).reshape((n_known_states,n_unknown_states))
A_ba = A[n_known_states:size_A,0:n_known_states].reshape((n_unknown_states,n_known_states))
A_bb = A[n_known_states:size_A,n_known_states:size_A].reshape((n_unknown_states,n_unknown_states))
B_a = (B[0:n_known_states,0]).reshape((n_known_states,1))
B_b = (B[n_known_states:size_A,0]).reshape((n_unknown_states,1))

K = control.place(A, B, [-1, -2, -3, -4])
K = np.array(K)

L = control.place(np.transpose(A_bb), np.transpose(A_ab), [-10, -20])
L = np.array(L)
L = np.transpose(L)

# get environment
env = gym.make('CartPole-v0')
env.env.seed(1)     # seed for reproducibility
obs = env.reset()
reward_total = 0

# Initialize x_hat
x_b_hat = np.array([[0],
                [0]])
y = np.array([[0],
                [0]])
x_c_hat = x_b_hat - L@y
u = np.array([[0]])
delta_t = 0.02

def apply_state_controller(K, x):
    # feedback controller
    u = -np.dot(K, x)   # u = -Kx
    # print(u)
    if u > 0:
        return 1, u     # if force_dem > 0 -> move cart right
    else:
        return 0, u     # if force_dem <= 0 -> move cart left

# Copy this for scoring
t_array = []
theta_array = []
T = 0

for i in range(1000):
    env.render()
    
    # get the output only:
    y = np.array([[obs[0]], [obs[2]]])
    
    ## Update the state equation matrix for reduced order observer
    A_red = A_bb - L@A_ab
    Bu_red = (A_ba - L@A_aa)@y + (B_b - L@B_a)@u
    
    ## Reduced Order Estimator
    x_c_hat_dot = A_red@x_b_hat + Bu_red
    x_c_hat = x_c_hat + x_c_hat_dot*delta_t
    x_b_hat = x_c_hat + L@y

    # Combine the states
    x_combined = np.vstack((y,x_b_hat))

    # get force direction (action) and force value (force)
    
    action, force = apply_state_controller(K, x_combined)
    u = np.resize(force, (1,1))
    print("u:", u)

    # absolute value, since 'action' determines the sign, F_min = -10N, F_max = 10N
    abs_force = abs(float(np.clip(force, -10, 10)))
    
    # change magnitute of the applied force in CartPole
    env.env.force_mag = abs_force

    # apply action
    obs, reward, done, _ = env.step(action)

    reward_total = reward_total+reward
    
    # Copy this for scoring
    t_array.append(T)
    theta_array.append(obs[2])
    T = T + delta_t

    time.sleep(delta_t)
    if done:
        print(f'Terminated after {i+1} iterations.')
        print(reward_total)
        break

env.close()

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