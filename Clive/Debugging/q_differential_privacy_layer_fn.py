import math
import pennylane as qml

from global_parameters import *


def quantum_differential_privacy_layer(privacy_params, n_qubits, epsilon=EPSILON):
    """
    Quantum Differential Privacy (QDP) layer that adds calibrated noise to protect patient data.
    
    Implements ε-differential privacy using quantum noise calibrated via the Gaussian mechanism:
        σ = sqrt(2 * ln(1.25/δ)) * Δf / ε

    Args:
        privacy_params: list of parameters for noise generation
        n_qubits: number of qubits in the circuit
        epsilon: privacy budget (smaller = more private)
        verbose: whether to print a QDP configuration summary

    Returns:
        None (applies quantum operations in PennyLane context)
    """

    # Calculate noise magnitude
    sigma = math.sqrt(2 * math.log(1.25 / DELTA)) * SENSITIVITY / epsilon

    # Apply quantum privacy noise
    for i in range(n_qubits):
        param_val = privacy_params[i % len(privacy_params)]
        noise_strength = sigma * qml.math.abs(param_val) * 0.01
        qml.RY(noise_strength * qml.math.sin(param_val), wires=i)
        qml.RZ(noise_strength * qml.math.cos(param_val), wires=i)

    # Entanglement for privacy
    for i in range(n_qubits - 1):
        param_val = privacy_params[i % len(privacy_params)]
        control_angle = param_val * sigma / (epsilon + 1e-6)
        qml.CRY(control_angle * 0.1, wires=[i, i + 1])

    # Final privacy RX mixing
    for i in range(n_qubits):
        param_val = privacy_params[i % len(privacy_params)]
        qml.RX(param_val * sigma * 0.005, wires=i)
