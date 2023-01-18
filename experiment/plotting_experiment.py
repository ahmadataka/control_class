import numpy as np
import matplotlib.pyplot as plt

ackermann = np.loadtxt("cartpole_state_compensator.csv",
                 delimiter=",")
pid = np.loadtxt("cartpole_PID.csv",
                 delimiter=",")
ppo = np.loadtxt("cartpole_PPO.csv",
                 delimiter=",")
rootlocus = np.loadtxt("cartpole_rootlocus.csv",
                 delimiter=",")

theta_ack = ackermann[:,0]
t_ack = ackermann[:,1]
force_ack = ackermann[:,2]

theta_pid = pid[:,0]
t_pid = pid[:,1]
force_pid = pid[:,2]

theta_ppo = ppo[:,0]
t_ppo = ppo[:,1]
force_ppo = ppo[:,2]

theta_root = rootlocus[:,0]
t_root = rootlocus[:,1]
force_root = rootlocus[:,2]

fig, ax = plt.subplots()
ax.plot(t_ack, theta_ack, '-b', label='State Compensator')
ax.plot(t_pid, theta_pid, '-r', label='PD')
ax.plot(t_root, theta_root, '-g', label='Root-Locus-Based Compensator')
ax.plot(t_ppo, theta_ppo, '-k', label='RL-PPO')
plt.xlabel('Time (s)',fontsize=16)
plt.ylabel('Angle (rad)',fontsize=16)
plt.xticks(np.arange(0, 4, step=0.5), fontsize=12)
plt.yticks(np.arange(-0.1, 0.1, step=0.02), fontsize=12)
ax.set_xlim([0,4])
ax.set_ylim([-0.1,0.1])
plt.legend(loc='upper right', fontsize=8)
plt.show()
fig.savefig('Theta.pdf', bbox_inches='tight')  

fig2, ax2 = plt.subplots()
ax2.plot(t_ack, force_ack, '-b', label='State Compensator')
ax2.plot(t_pid, force_pid, '-r', label='PD')
ax2.plot(t_root, force_root, '-g', label='Root-Locus-Based Compensator')
ax2.plot(t_ppo, force_ppo, '-k', label='RL-PPO')
plt.xlabel('Time (s)',fontsize=16)
plt.ylabel('Force (Newton)',fontsize=16)
plt.xticks(np.arange(0, 4, step=0.5), fontsize=12)
plt.yticks(np.arange(-3, 11, step=2), fontsize=12)
ax2.set_xlim([0,4])
ax2.set_ylim([-3,11])

plt.legend(loc='upper right', fontsize=8)

plt.show()
fig2.savefig('Force.pdf', bbox_inches='tight')  

# ax.plot(t_ack, force_ack, '-k', label='Force')

## Calculate performance
## When initial condition is positive and target is zero
def perform_calc(y_array,t_array):
  y_max = np.amax(y_array)
  y_min = np.amin(y_array)
  y_ss = np.average(y_array[-101:-1])

  # Peak Time 
  peak_idx = np.argmin(y_array)
  peak_time = t_array[peak_idx]

  # Move to zero
  y_array_zero = y_array - y_max
  # Mirror
  y_array_zero = (-1)*y_array_zero
  y_ss_zero = np.average(y_array_zero[-101:-1])
  # Percent OV
  OV = ((np.amax(y_array_zero)-y_ss_zero)/y_ss_zero)*100
  
  # Settling Time
  TH = 0.02  # 2 % Criterion
  y_set = 0
  n_set = 0
  n_prev = 0
  datapoints = len(t_array)
  for n in range(0,datapoints):
    if (np.abs(y_array_zero[n] - y_ss_zero) <= TH*y_ss_zero) and (n_prev == 0):
      y_set = y_array_zero[n]
      n_set = n
      n_prev = 1
    elif (np.abs(y_array_zero[n] - y_ss_zero) > TH*y_ss_zero):
      n_prev = 0
      n_set = 0
  settling_time = t_array[n_set]

  return OV, peak_time,settling_time, n_set, y_min, y_max, y_ss
#   return OV, peak_time,y_min, y_max, y_ss

OV, peak_time, settling_time, n_set, y_min, y_max, y_ss= perform_calc(theta_ack, t_ack)
energy = (np.square(force_ack)).sum(0)
performance = np.array([[OV],[peak_time], [settling_time], [y_min], [y_max], [y_ss], [energy]])
np.savetxt('./cartpole_state_compensator_performance.csv', performance, delimiter = ",")

OV, peak_time, settling_time, n_set, y_min, y_max, y_ss= perform_calc(theta_pid, t_pid)
energy = (np.square(force_pid)).sum(0)
performance = np.array([[OV],[peak_time], [settling_time], [y_min], [y_max], [y_ss], [energy]])
np.savetxt('./cartpole_PID_performance.csv', performance, delimiter = ",")

OV, peak_time, settling_time, n_set, y_min, y_max, y_ss= perform_calc(theta_ppo, t_ppo)
energy = (np.square(force_ppo)).sum(0)
performance = np.array([[OV],[peak_time], [settling_time], [y_min], [y_max], [y_ss], [energy]])
np.savetxt('./cartpole_PPO_performance.csv', performance, delimiter = ",")

OV, peak_time, settling_time, n_set, y_min, y_max, y_ss= perform_calc(theta_root, t_root)
energy = (np.square(force_root)).sum(0)
performance = np.array([[OV],[peak_time], [settling_time], [y_min], [y_max], [y_ss], [energy]])
np.savetxt('./cartpole_rootlocus_performance.csv', performance, delimiter = ",")