import numpy as np
import matplotlib.pyplot as plt

ackermann = np.loadtxt("cartpole_ackermann.csv",
                 delimiter=",")
print(ackermann)