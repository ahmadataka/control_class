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

# Add new integral state
size_A = A.shape[0]
size_error = C.shape[0]
A_modif = np.zeros((size_error,size_error))
A_modif = np.hstack((A_modif, C))
A_modif_2 = np.zeros((size_A,size_error))
A_modif_2 = np.hstack((A_modif_2, A))
A_modif = np.vstack((A_modif, A_modif_2))
B_modif = np.zeros((size_error,1))
B_modif = np.vstack((B_modif, B))
B_control = B_modif
B_modif = np.hstack((B_modif, B_modif))
R_matrix = -1*np.eye(size_error)
R_matrix = np.vstack((R_matrix, np.zeros((size_A, size_error))))
B_modif = np.hstack((B_modif, R_matrix))

# w disturbance
w = np.array([[0.5]])
# reference r
r = np.zeros((size_error,1))

# K = control.place(A_modif, B_control, [-2.5, -1.5, -1, -2, -3, -4])
# K = np.array(K)
K = np.array([[ -5.0, -5.0, -1.67346939,  -3.48639456, -35.81231293,  -9.15759637]])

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
x_int = np.zeros((size_error,1))
x_combined = np.vstack((x_int,x_hat))
delta_t = 0.02

def apply_state_controller(K, x):
    # feedback controller
    u = -np.dot(K, x) + w  # u = -Kx+disturbance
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
    
    # calculate x_int
    x_int_dot = y-r
    x_int = x_int + x_int_dot*delta_t
    print("x_int:", x_int)
    obs_modified = obs.reshape(len(obs),1)
    x_combined = np.vstack((x_int,obs_modified))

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