"""
Quantum Fourier Neural Operator (QFNO) for 2D Tumor Growth Learning

This script implements a true Quantum FNO with the architecture:
c(x,y) → P → [QFT→R₁→iQFT→W₁→σ] → [QFT→R₂→iQFT→W₂→σ] → [QFT→R₃→iQFT→W₃→σ] → Q → c'(x,y)

Where each Fourier layer performs:
- QFT: Quantum Fourier Transform (enters spectral domain)
- R: Spectral convolution (learnable mixing of Fourier modes)
- iQFT: Inverse Quantum Fourier Transform (returns to physical domain)
- W: Skip connection (learnable transformation in physical domain)
- σ: Nonlinear activation function

Key features:
- Uses true Quantum Fourier Transforms (not classical FT)
- Each layer alternates between spectral and physical domains
- R operators learn spectral convolutions in QFT domain
- W operators provide skip connections in physical domain
- 2D tumor cell density modeling c(x,y)
- Adaptive qubit configuration for 2D spatial resolution

The goal is to learn the transformation from initial 2D tumor density to evolved density.
"""

import numpy as np
import pennylane as qml
import matplotlib.pyplot as plt
import math

# User configuration - Choose number of qubits
print("🎛️  2D Quantum FNO Configuration:")
print("   Available options:")
print("   - 3 qubits: 2×4 grid (8 points)")
print("   - 4 qubits: 4×4 grid (16 points)")
print("   - 5 qubits: 4×8 grid (32 points)")
print("   - 6 qubits: 8×8 grid (64 points)")
print("   - 7 qubits: 8×16 grid (128 points)")
print("   - 8 qubits: 16×16 grid (256 points)")

# Get user input for number of qubits
while True:
    try:
        n_qubits = int(input("\n   Enter number of qubits (3-8): "))
        if 3 <= n_qubits <= 8:
            break
        else:
            print("   Please enter a number between 3 and 8.")
    except ValueError:
        print("   Please enter a valid integer.")

# Configuration based on user choice
N = 2 ** n_qubits  # Quantum dimensions

# Automatically determine optimal 2D grid dimensions
def get_optimal_grid(n_points):
    """Find optimal 2D grid dimensions for given number of points"""
    sqrt_n = int(math.sqrt(n_points))
    
    # Find factors close to square
    for i in range(sqrt_n, 0, -1):
        if n_points % i == 0:
            nx, ny = i, n_points // i
            if nx <= ny:  # Prefer nx <= ny
                return nx, ny
    
    # Fallback (should not happen for powers of 2)
    return 1, n_points

nx, ny = get_optimal_grid(N)

# Set 2D domain based on grid size  
domain_size = max(2, min(4, N/16))  # Scale domain with grid size
domain_x = (-domain_size, domain_size)
domain_y = (-domain_size, domain_size)

x_grid = np.linspace(domain_x[0], domain_x[1], nx)
y_grid = np.linspace(domain_y[0], domain_y[1], ny)
X, Y = np.meshgrid(x_grid, y_grid, indexing='ij')

print(f"\n🔬 2D Quantum FNO Setup:")
print(f"   Qubits: {n_qubits}")
print(f"   Quantum dimensions: {N} (2^{n_qubits})")
print(f"   2D Grid: {nx}×{ny} = {nx*ny} points")
print(f"   Domain: x ∈ {domain_x}, y ∈ {domain_y}")
print(f"   Perfect fit: {nx*ny == N}")
print(f"   Architecture: 3 Fourier layers with R and W operators")

# Generate 2D training data: initial and target tumor cell density states
center_x, center_y = 0.0, 0.0

# Scale tumor width based on domain size and grid resolution
base_width = domain_size * 0.4  # 40% of domain
width_x, width_y = base_width, base_width

# Scale amplitude based on grid size (more points = lower amplitude for normalization)
amplitude = 0.3 / math.sqrt(N/16)  # Adaptive amplitude for 2D

def gaussian_2d_tumor(x, y, center_x, center_y, width_x, width_y, amp):
    """2D Gaussian tumor cell density distribution"""
    return amp * np.exp(-((x - center_x) ** 2) / (2 * width_x ** 2) - 
                        ((y - center_y) ** 2) / (2 * width_y ** 2))

# Initial 2D tumor cell density (t=0)
initial_density = gaussian_2d_tumor(X, Y, center_x, center_y, 
                                   width_x, width_y, amplitude)

# Target 2D tumor cell density (t=6 months): growth + spreading
growth_factor = 1.4  # 40% amplitude increase
spread_factor = 1.2  # 20% spatial expansion
target_width_x = width_x * spread_factor
target_width_y = width_y * spread_factor
target_amplitude = amplitude * growth_factor

target_density = gaussian_2d_tumor(X, Y, center_x, center_y, 
                                  target_width_x, target_width_y, target_amplitude)

# Flatten and normalize for quantum encoding
initial_flat = initial_density.flatten()  # Shape: (N,)
target_flat = target_density.flatten()    # Shape: (N,)

# Normalize to unit vectors for amplitude encoding
initial_norm = initial_flat / np.linalg.norm(initial_flat)
target_norm = target_flat / np.linalg.norm(target_flat)

print(f"📊 2D Training Data:")
print(f"   Initial tumor mass: {np.sum(initial_density):.4f}")
print(f"   Target tumor mass:  {np.sum(target_density):.4f}")
print(f"   Mass growth ratio:   {np.sum(target_density)/np.sum(initial_density):.2f}x")
print(f"   Quantum state norms: {np.linalg.norm(initial_norm):.4f}, {np.linalg.norm(target_norm):.4f}")
print(f"   2D Grid shape: {initial_density.shape}")
print(f"   Total points: {initial_density.size}")

# Quantum device
dev = qml.device('default.qubit', wires=n_qubits)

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
def fourier_layer(R_params, W_params, layer_id):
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

# Main Quantum FNO architecture with proper QFT usage
@qml.qnode(dev)
def quantum_fno(input_state, fno_params):
    """
    Quantum FNO: v → P → [QFT→R₁→iQFT→W₁→σ] → [QFT→R₂→iQFT→W₂→σ] → [QFT→R₃→iQFT→W₃→σ] → Q → u
    
    Each Fourier layer performs:
    1. QFT: Transform to Fourier domain
    2. R: Spectral convolution (learnable mixing of Fourier modes)
    3. iQFT: Transform back to physical domain  
    4. W: Skip connection in physical domain
    5. σ: Nonlinear activation
    """
    # P: Projection - Amplitude encoding to quantum state
    qml.AmplitudeEmbedding(input_state, wires=range(n_qubits), normalize=True)
    
    # Three Fourier Layers (each with QFT → R → iQFT → W → σ)
    n_fourier_layers = 3
    R_params_per_layer = 2 * n_qubits  # 2 params per qubit (RY, RZ) for spectral convolution
    W_params_per_layer = n_qubits      # 1 param per qubit (RY) for skip connection
    params_per_layer = R_params_per_layer + W_params_per_layer
    
    for layer in range(n_fourier_layers):
        start_idx = layer * params_per_layer
        R_params = fno_params[start_idx:start_idx + R_params_per_layer]
        W_params = fno_params[start_idx + R_params_per_layer:start_idx + params_per_layer]
        fourier_layer(R_params, W_params, layer)
    
    # Q: Projection back to physical space (measurement)
    return qml.state()

# Calculate total parameters needed for 6-qubit system
n_fourier_layers = 3
R_params_per_layer = 2 * n_qubits  # 12 params per layer (6 qubits × 2)
W_params_per_layer = n_qubits      # 6 params per layer
params_per_layer = R_params_per_layer + W_params_per_layer  # 18 per layer
total_params = n_fourier_layers * params_per_layer  # 54 total

print(f"🏗️  Quantum FNO Architecture:")
print(f"   Fourier layers: {n_fourier_layers}")
print(f"   Each layer: QFT → R (spectral convolution) → iQFT → W (skip) → σ (activation)")
print(f"   R parameters per layer: {R_params_per_layer} (spectral domain)")
print(f"   W parameters per layer: {W_params_per_layer} (physical domain)")
print(f"   Parameters per layer: {params_per_layer}")
print(f"   Total parameters: {total_params}")
print(f"   True QFT operations: {n_fourier_layers * 2} (forward + inverse per layer)")

# Initialize FNO parameters with requires_grad=True
np.random.seed(42)
fno_params = np.random.uniform(0, 2*np.pi, size=total_params)
fno_params = qml.numpy.array(fno_params, requires_grad=True)  # Make trainable

# Cost function for FNO training
def cost_function(params):
    """Train FNO to learn initial → target transformation"""
    predicted_state = quantum_fno(initial_norm, params)
    predicted_physical = predicted_state[:N]  # Get all 16 components (complex)
    
    # Take real part and compute L2 loss using PennyLane operations
    predicted_real = qml.math.real(predicted_physical)
    target_tensor = qml.math.array(target_norm)
    
    # L2 loss between predicted and target (using PennyLane math)
    diff = predicted_real - target_tensor
    mse_loss = qml.math.mean(diff**2)
    return mse_loss

# Training the FNO
print(f"\n🚀 Training Quantum FNO...")

# Adaptive training parameters based on system size
base_epochs = 100
n_epochs = max(base_epochs, int(base_epochs * math.sqrt(n_qubits/4)))  # More epochs for larger systems

# Scale learning rate with parameter count
param_count = 3 * n_qubits * (n_qubits - 1)  # Estimated parameter count
base_stepsize = 0.05
stepsize = max(0.01, base_stepsize / math.sqrt(param_count/20))  # Adaptive learning rate

# Report interval based on epochs
report_interval = max(10, n_epochs // 8)  # Report 8 times during training

print(f"Training configuration:")
print(f"  - Epochs: {n_epochs}")
print(f"  - Step size: {stepsize:.4f}")
print(f"  - Estimated parameters: {param_count}")
print(f"  - Report interval: {report_interval}")
print()

optimizer = qml.AdamOptimizer(stepsize=stepsize)
costs = []

# Run initial prediction
initial_prediction = quantum_fno(initial_norm, fno_params)
initial_predicted_physical = qml.math.real(initial_prediction[:N])

for epoch in range(n_epochs):
    fno_params, cost = optimizer.step_and_cost(cost_function, fno_params)
    costs.append(cost)
    
    if epoch % report_interval == 0:
        print(f"   Epoch {epoch:3d}: Cost = {cost:.6f}")

print(f"   Final cost: {costs[-1]:.6f}")

# Generate final prediction
final_prediction = quantum_fno(initial_norm, fno_params)
learned_physical = qml.math.real(final_prediction[:N])

# Reshape for 2D visualization
def reshape_to_2d(state_1d):
    return state_1d.reshape((nx, ny))

initial_2d_viz = reshape_to_2d(initial_norm)
target_2d_viz = reshape_to_2d(target_norm)
initial_pred_2d = reshape_to_2d(initial_predicted_physical)
learned_2d_viz = reshape_to_2d(learned_physical)

# Comprehensive 2D visualization
fig, axs = plt.subplots(2, 3, figsize=(18, 12))
extent = [domain_y[0], domain_y[1], domain_x[0], domain_x[1]]

# Top row: Training data and learning progress
im1 = axs[0, 0].imshow(initial_density, extent=extent, aspect='auto', cmap='viridis', origin='lower')
axs[0, 0].set_title('Initial Tumor Density (Input)')
axs[0, 0].set_xlabel('y Position')
axs[0, 0].set_ylabel('x Position')
plt.colorbar(im1, ax=axs[0, 0])

im2 = axs[0, 1].imshow(target_density, extent=extent, aspect='auto', cmap='viridis', origin='lower')
axs[0, 1].set_title('Target Tumor Density (Ground Truth)')
axs[0, 1].set_xlabel('y Position')
axs[0, 1].set_ylabel('x Position')
plt.colorbar(im2, ax=axs[0, 1])

# Training progress
axs[0, 2].plot(costs, 'b-', linewidth=2)
axs[0, 2].set_title('2D FNO Training Progress')
axs[0, 2].set_xlabel('Epoch')
axs[0, 2].set_ylabel('MSE Loss')
axs[0, 2].grid(True, alpha=0.3)
axs[0, 2].set_yscale('log')

# Bottom row: FNO predictions
im3 = axs[1, 0].imshow(initial_pred_2d, extent=extent, aspect='auto', cmap='plasma', origin='lower')
axs[1, 0].set_title('FNO Initial Prediction (Untrained)')
axs[1, 0].set_xlabel('y Position')
axs[1, 0].set_ylabel('x Position')
plt.colorbar(im3, ax=axs[1, 0])

im4 = axs[1, 1].imshow(learned_2d_viz, extent=extent, aspect='auto', cmap='plasma', origin='lower')
axs[1, 1].set_title('FNO Learned Prediction (Trained)')
axs[1, 1].set_xlabel('y Position')
axs[1, 1].set_ylabel('x Position')
plt.colorbar(im4, ax=axs[1, 1])

# Error analysis
error_2d = learned_2d_viz - target_2d_viz
im5 = axs[1, 2].imshow(error_2d, extent=extent, aspect='auto', cmap='RdBu', origin='lower')
axs[1, 2].set_title('Prediction Error\n(Learned - Target)')
axs[1, 2].set_xlabel('y Position')
axs[1, 2].set_ylabel('x Position')
plt.colorbar(im5, ax=axs[1, 2])

plt.tight_layout()

# Print results
print(f"\n📊 2D FNO Learning Results:")
initial_mse = np.mean((np.array(initial_predicted_physical) - target_norm)**2)
final_mse = np.mean((np.array(learned_physical) - target_norm)**2)
print(f"   Initial MSE: {initial_mse:.6f}")
print(f"   Final MSE:   {final_mse:.6f}")
print(f"   Improvement: {initial_mse/final_mse:.2f}x")
print(f"\n🏗️  2D Quantum System Capabilities:")
print(f"   Spatial resolution: {nx}×{ny} = {nx*ny} tumor points")
print(f"   Quantum dimensions: {N} (2^{n_qubits})")
print(f"   Perfect fit ratio: {nx*ny}/{N} = {(nx*ny)/N:.2f}")
print(f"   Architecture: c(x,y) → P → [QFT→R₁→iQFT→W₁→σ] → [QFT→R₂→iQFT→W₂→σ] → [QFT→R₃→iQFT→W₃→σ] → Q → c'(x,y)")
print(f"   QFT operations per layer: 2 (forward + inverse)")
print(f"   Total QFT operations: {n_fourier_layers * 2}")
print(f"   Parameters learned: {total_params}")
print(f"   Training epochs: {len(costs)}")
print(f"   Final training accuracy: {100*(1-final_mse):.2f}%")
print(f"   2D Cell density modeling: Initial area = {np.sum(initial_density):.3f}, Final area = {np.sum(target_density):.3f}")

plt.show()
