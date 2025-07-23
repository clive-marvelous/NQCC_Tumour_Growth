import pennylane as qml
import numpy as np

# Quantum Fourier Transform
def qft(wires):
    n = len(wires)
    for k in range(n):
        for j in range(k):
            angle = np.pi / 2 ** (k - j)
            qml.ctrl(qml.RZ, control=wires[j])(angle, wires[k])
        qml.Hadamard(wires[k])

# Inverse Quantum Fourier Transform
def iqft(wires):
    n = len(wires)
    for k in reversed(range(n)):
        qml.Hadamard(wires[k])
        for j in reversed(range(k)):
            angle = -np.pi / 2 ** (k - j)
            qml.ctrl(qml.RZ, control=wires[j])(angle, wires[k])

# Fourier layer: QFT → R → W → σ → iQFT
def fourier_layer(R_params, W_params, n_qubits, layer_id):
    """
    Implements one Fourier layer: v → QFT → R → + W → σ → iQFT
    R_params: spectral convolution parameters (operates in Fourier domain)
    W_params: skip connection parameters (operates in physical domain)
    """
    # Apply QFT to enter Fourier domain
    qft(range(n_qubits))
    
    # R: Spectral convolution in QFT Fourier domain 
    for i in range(n_qubits):
        qml.RY(R_params[2*i], wires=i)      # Real spectral component
        qml.RZ(R_params[2*i+1], wires=i)   # Imaginary spectral component
    
    # Spectral entanglement for Fourier mode mixing
    for i in range(n_qubits-1):
        qml.CNOT(wires=[i, i+1])
    
    # Apply inverse QFT to return to physical domain
    iqft(range(n_qubits))
    
    # W: Skip connection in physical domain
    for i in range(n_qubits):
        qml.RY(W_params[i], wires=i)
    
    # σ: Nonlinear activation
    for i in range(n_qubits-1):
        qml.CZ(wires=[i, i+1])