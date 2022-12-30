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
ax.plot(t_pid, theta_pid, '-r', label='PID')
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
ax2.plot(t_pid, force_pid, '-r', label='PID')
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