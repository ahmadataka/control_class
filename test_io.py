import gym
import time
import numpy as np
import matplotlib.pyplot as plt
import control
from control import input_output_response
from control.iosys import LinearIOSystem
from control.matlab import *  # MATLAB-like functions
import math

env = gym.make('CartPole-v0')
env.env.seed(1)     # seed for reproducibility
obs = env.reset()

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
C = np.array([[1, 0, 0, 0]])
D = np.zeros((1,1))

sys = ss2tf(A, B, C, D)


# Try redefining u
num = (b/(mt))
denum = (-1, 0, +a)
sys = TransferFunction(num, denum)
sys_feedback = feedback(sys)
print(sys)
print(sys_feedback)

rlist, klist = rlocus(sys)
plt.show()

gain_com = TransferFunction((1, -math.sqrt(a)),(1,0))
print(gain_com)
sys_com = series(gain_com, sys)
print(sys_com)

rlist, klist = rlocus(sys_com)
plt.show()

gain = 10
final_sys = feedback(series(gain, sys_com))
print(final_sys)

Gss = ss(final_sys)

# Construct IO system
sys = LinearIOSystem(Gss, inputs='u', outputs='y')

# Simulate system in response to irregular inputs
t0 = time.time()
t = 0
y0 = 0
u = 0
x = np.zeros(sys.nstates)
np.random.seed(1)
sim_results = [[0, u, y0]]
print(sim_results[-1])
while t < 10:
    u_new, t_new  = 0, time.time() - t0
    # Simulation of system up to current time
    T_sim = [t, t_new]
    T_sim, Y_sim, X_sim = input_output_response(sys, T_sim, u, X0=x,
                                                return_x=True)
    sim_results.append([T_sim[-1], u_new, Y_sim[-1]])
    print(sim_results[-1])
    # Set current state and outputs to end of simulation period
    x = X_sim[0, -1]
    u = u_new
    t = t_new

sim_results = np.array(sim_results)
t = sim_results[:, 0]
u = sim_results[:, 1]
y = sim_results[:, 2]

# Plot inputs and outputs
plt.subplot(2, 1, 1)
plt.plot(t, y, 'o-')
plt.xlabel('t')
plt.ylabel('y(t)')
plt.grid()
plt.subplot(2, 1, 2)
plt.step(t, u, where='post')
plt.xlabel('t')
plt.ylabel('u(t)')
plt.grid()
plt.show()