################################################
# Quantum Differential Privacy GLOBAL Parameters
################################################
"""
1. Privacy budget: lower values mean more privacy, but also more noise (worse accuracy). 
A typical value ranges from 0.01 to 10 depending on sensitivity and acceptable privacy loss.
2. Failure probability: the probability that privacy guarantees don't hold. Usually set very small.
3. Sensitivity: This defines the maximum change a single input can have on the function's output. 
It's critical in calibrating how much noise to add for privacy.
"""
EPSILON = 1.0  # Privacy budget (smaller = more private)
DELTA = 1e-5   # Failure probability 
SENSITIVITY = 1.0  # Global sensitivity of the function


################################################
# User Input
################################################
MAX_QUBITS = 35  # Maximum qubits supported by SV1

################################################
# Simulation Parameters
################################################
MONTHS = 12  # Simulation duration in months
DIFFUSION_COEFFICIENT = 0.08 # Diffusion coefficient for PDE solver
R = 0.15 
K = 0.8