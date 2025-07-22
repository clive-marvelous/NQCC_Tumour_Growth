# -*- coding: utf-8 -*-
"""
Quantum Fourier Neural Operator (QFNO) for 1D Tumor Growth Learning - 8 Fourier Layers
"""

import numpy as np
import pennylane as qml
import matplotlib.pyplot as plt
import math

# Parameters
LAYERS = 2

# User configuration - Choose number of qubits
print("\n🎛️ Quantum FNO Configuration:")
print("   - 3 qubits: 8 points")
print("   - 4 qubits: 16 points")
print("   - 5 qubits: 32 points")
print("   - 6 qubits: 64 points")
print("   - 7 qubits: 128 points")
print("   - 8 qubits: 256 points")

while True:
    try:
        n_qubits = int(input("\n   Enter number of qubits (3-8): "))
        if 3 <= n_qubits <= 8:
            break
        else:
            print("   Please enter a number between 3 and 8.")
    except ValueError:
        print("   Please enter a valid integer.")

N = 2 ** n_qubits

# 1D spatial domain
x_min, x_max = -1.0, 1.0
x = np.linspace(x_min, x_max, N)

# Initial and target tumor density using 1D Gaussian
amp = 0.3 / math.sqrt(N / 16)
width = 0.2
center = 0.0

def gaussian_1d(x, center, width, amp):
    return amp * np.exp(-((x - center) ** 2) / (2 * width ** 2))

init_dens = gaussian_1d(x, center, width, amp)
targ_dens = gaussian_1d(x, center, width * 1.2, amp * 1.4)

init_norm = init_dens / np.linalg.norm(init_dens)
targ_norm = targ_dens / np.linalg.norm(targ_dens)

# Device
dev = qml.device('default.qubit', wires=n_qubits)

# QFT/iQFT
def qft(wires):
    for k in range(len(wires)):
        for j in range(k):
            qml.ctrl(qml.RZ, control=wires[j])(np.pi / 2**(k-j), wires[k])
        qml.Hadamard(wires[k])

def iqft(wires):
    for k in reversed(range(len(wires))):
        qml.Hadamard(wires[k])
        for j in reversed(range(k)):
            qml.ctrl(qml.RZ, control=wires[j])(-np.pi / 2**(k-j), wires[k])

# Fourier layer
def fourier_layer(R, W):
    qft(range(n_qubits))
    for i in range(n_qubits):
        qml.RY(R[2*i], wires=i)
        qml.RZ(R[2*i+1], wires=i)
    for i in range(n_qubits-1):
        qml.CNOT(wires=[i, i+1])
    iqft(range(n_qubits))
    for i in range(n_qubits):
        qml.RY(W[i], wires=i)
    for i in range(n_qubits-1):
        qml.CZ(wires=[i, i+1])

# Model
@qml.qnode(dev)
def quantum_fno(input_state, fno_params):
    qml.AmplitudeEmbedding(input_state, wires=range(n_qubits), normalize=True)
    for l in range(n_fourier_layers):
        s = l * params_per_layer
        R = fno_params[s : s + R_params_per_layer]
        W = fno_params[s + R_params_per_layer : s + params_per_layer]
        fourier_layer(R, W)
    return qml.state()

# Architecture parameters
n_fourier_layers = LAYERS
R_params_per_layer = 2 * n_qubits
W_params_per_layer = n_qubits
params_per_layer = R_params_per_layer + W_params_per_layer
total_params = n_fourier_layers * params_per_layer

print(f"\n🏗️ Architecture: {n_fourier_layers} Fourier layers")

# Initialise
np.random.seed(42)
fno_params = np.random.uniform(0, 2*np.pi, size=total_params)
fno_params = qml.numpy.array(fno_params, requires_grad=True)

# Cost
def cost(params):
    pred_state = quantum_fno(init_norm, params)
    pred_real = qml.math.real(pred_state[:N])
    return qml.math.mean((pred_real - targ_norm)**2)

# Training
base_epochs = 100
n_epochs = max(base_epochs, int(base_epochs * math.sqrt(n_qubits/4)))
stepsize = max(0.01, 0.05 / math.sqrt(3 * n_qubits * (n_qubits - 1)/20))
report_intv = max(10, n_epochs // 8)

print(f"Training: {n_epochs} epochs, step size = {stepsize:.4f}\n")

opt = qml.AdamOptimizer(stepsize=stepsize)
costs = []
for epoch in range(n_epochs):
    fno_params, c = opt.step_and_cost(cost, fno_params)
    costs.append(c)
    if epoch % report_intv == 0:
        print(f"Epoch {epoch:3d}: Cost = {c:.6f}")

# Results
final_pred = qml.math.real(quantum_fno(init_norm, fno_params)[:N])

fig, axs = plt.subplots(2, 1, figsize=(10, 8))
axs[0].plot(x, init_dens, label="Initial", linestyle='--')
axs[0].plot(x, targ_dens, label="Target", linestyle=':')
axs[0].plot(x, final_pred, label="Predicted")
axs[0].set_title("Tumor Density Profiles")
axs[0].legend()
axs[0].grid(True)

axs[1].plot(costs, label="MSE Loss")
axs[1].set_title("Training Loss")
axs[1].set_xlabel("Epoch")
axs[1].set_ylabel("Loss")
axs[1].set_yscale("log")
axs[1].grid(True)

plt.tight_layout()

plt.savefig(f"Figure:_{LAYERS}_Layers_8_Qubits.png", dpi=300)
# plt.close()

plt.show()
