import numpy as np
import pennylane as qml
import matplotlib.pyplot as plt
import math
import sys
import os
import json
from datetime import datetime

# AWS Braket imports 
import boto3
from braket.aws import AwsDevice
from braket.devices import LocalSimulator
AWS_BRAKET_AVAILABLE = True
print(" AWS Braket SDK available - Quantum hardware access enabled")

# Import parameters and functions
from global_parameters import *
from q_differential_privacy_layer_fn import quantum_differential_privacy_layer
from user_input_fns import *
from optimal_grid_fn import get_optimal_grid
from quantum_circuit_fns import *

# Import PDE solver
sys.path.append(os.path.dirname(__file__))
from tumour_growth_solver_class import TumorGrowthPDESolver






################################################
# Map to backend quantum devices
DEVICE_CONFIG = {
    'sv1': 'arn:aws:braket:::device/quantum-simulator/amazon/sv1'
}

def choose_quantum_platform():
    print("Using PennyLane Local Simulator (default.qubit)...")
    return 'local', 'Local Simulator', 'FREE'

def setup_quantum_device(device_key, n_qubits):
    """Set up quantum device (local for training)."""
    if device_key == 'local':
        device = qml.device("default.qubit", wires=n_qubits)
        print(f"Local PennyLane simulator ready with {n_qubits} qubits")
        return device, 'default'
    else:
        raise NotImplementedError("Only local training supported in this mode.")



"""def choose_quantum_platform():
    print(" Using AWS SV1 Simulator (eu-west-2)...")
    return 'sv1', 'AWS SV1 Simulator', '~$0.075/min'"""

"""def setup_quantum_device(device_key, n_qubits):
    print(f"\nSetting up quantum device: {device_key}")
    
    try:
        # Check credentials (already configured in PowerShell via aws configure)
        session = boto3.Session(region_name='eu-west-2')
        credentials = session.get_credentials()
        if credentials is None or not credentials.access_key:
            raise RuntimeError("AWS credentials not found")

        print("AWS credentials detected")
        
        device_arn = DEVICE_CONFIG[device_key]
        device = qml.device(
            'braket.aws.qubit',
            device_arn=device_arn,
            wires=n_qubits,
            s3_destination_folder=('your-s3-bucket-name', 'braket-output')  # ✅ Replace this
        )
        print(f"AWS Braket SV1 device ready: {device_arn}")
        return device, 'braket'
    
    except Exception as e:
        raise RuntimeError(f"Failed to configure AWS Braket device: {e}")"""



# Choose quantum platform first
device_key, device_name, device_cost = choose_quantum_platform()

#########################################################
# User Input Configuration
n_qubits = configure_qubit_count(device_key)
tumor_type = choose_tumor_type()
EPSILON, USE_PRIVACY = configure_privacy()
n_fourier_layers = choose_fourier_layers()

# Set up quantum device based on user selection
dev, device_backend = setup_quantum_device(device_key, n_qubits)

#########################################################

# Quantum Dimensions
N = 2 ** n_qubits 

# Get optimal grid dimensions based on total dimensions
nx, ny = get_optimal_grid(N)

# Set 2D domain based on grid size (matching PDE solver domain)
domain_size = max(4, min(8, N/8))  # Scale domain with grid size
"""
grid resolution (i.e. number of points: nx × ny) determines how finely you sample space, 
the domain size defines how large the physical region is (e.g., in mm or cm)
"""
domain_x = (-domain_size, domain_size)
domain_y = (-domain_size, domain_size)

# Initialize PDE solver to generate realistic tumor data
pde_solver = TumorGrowthPDESolver(
    domain=(domain_x, domain_y),
    nx=nx,
    ny=ny,
    diffusion_coeff=DIFFUSION_COEFFICIENT,
    growth_type='logistic',
    dimension=2
)

# Set growth parameters for realistic evolution
pde_solver.set_growth_parameters(r=R, K=K)

# Generate initial realistic tumor condition
def initial_realistic_tumor(X, Y):
    return pde_solver.create_2d_realistic_tumor_shape(X, Y, tumor_type)

# Solve PDE to get realistic initial and final states
t_pde, solution_pde = pde_solver.solve_tumor_growth(
    initial_realistic_tumor,
    t_span=(0, MONTHS),  
    nt=50
)

# Extract initial and final states from PDE solution
initial_density = solution_pde[0]    # t=0 (realistic initial shape)
final_density = solution_pde[-1]     # t=12 months (evolved shape)

# Use PDE solver grid for VISUALISATION
x_grid = pde_solver.x
y_grid = pde_solver.y
X, Y = pde_solver.X, pde_solver.Y



############################################################
# Prepare initial and target states for quantum encoding
############################################################

# Use the realistic PDE-generated states
initial_density_qfno = initial_density  # From PDE t=0
target_density_qfno = final_density     # From PDE t=T months

# Flatten and normalize for quantum encoding
initial_flat = initial_density_qfno.flatten()  # Shape: (N,)
target_flat = target_density_qfno.flatten()    # Shape: (N,)

# Normalize to unit vectors for amplitude encoding
initial_norm = initial_flat / np.linalg.norm(initial_flat)
target_norm = target_flat / np.linalg.norm(target_flat)

# Calculate total parameters needed based on user-selected layers and qubits
"""
R_params_per_layer = 2 * n_qubits	Each qubit gets 2 spectral weights: one for qml.RY and one for qml.RZ 
                    (Fourier layer's frequency-domain convolution)
W_params_per_layer = n_qubits	Each qubit gets 1 weight for qml.RY in the skip connection (physical domain)
params_per_layer	Total params per Fourier layer: spectral (R) + skip (W)
privacy_params_count	Number of qubits used as privacy parameters if privacy is enabled; otherwise zero
total_params	Total trainable parameters = all Fourier layers + optional QDP layer
"""
R_params_per_layer = 2 * n_qubits  # 2 params per qubit (RY, RZ) for spectral convolution
W_params_per_layer = n_qubits      # 1 param per qubit (RY) for skip connection  
params_per_layer = R_params_per_layer + W_params_per_layer
privacy_params_count = n_qubits if USE_PRIVACY else 0  # Privacy parameters for QDP layer (0 if no privacy)
total_params = n_fourier_layers * params_per_layer + privacy_params_count

# Initialize FNO parameters with requires_grad=True
np.random.seed(42)
fno_params = np.random.uniform(0, 2*np.pi, size=total_params)
fno_params = qml.numpy.array(fno_params, requires_grad=True)  # Make trainable


############################################################
# Quantum Neural Operator (QNO) Architecture
############################################################

# Main Quantum FNO architecture with Quantum Differential Privacy
@qml.qnode(dev)
def quantum_fno(input_state, fno_params):
    """
    Privacy-Preserving or Standard Quantum FNO: 
    v → P → [QDP] → [QFT→R₁→iQFT→W₁→σ] → [QFT→R₂→iQFT→W₂→σ] → [QFT→R₃→iQFT→W₃→σ] → Q → u
    
    Steps:
    1. P: Amplitude encoding of tumor data
    2. QDP: Quantum Differential Privacy layer (optional - protects sensitive medical data)
    3. Each Fourier layer performs:
       - QFT: Transform to Fourier domain
       - R: Spectral convolution (learnable mixing of Fourier modes)
       - iQFT: Transform back to physical domain  
       - W: Skip connection in physical domain
       - σ: Nonlinear activation
    4. Q: Final measurement
    """
    # P: Projection - Amplitude encoding to quantum state
    qml.AmplitudeEmbedding(input_state, wires=range(n_qubits), normalize=True)
    
    # QDP: Quantum Differential Privacy layer (OPTIONAL - only if USE_PRIVACY is True)
    if USE_PRIVACY:
        privacy_params = fno_params[:privacy_params_count]
        quantum_differential_privacy_layer(privacy_params, epsilon=EPSILON)
    
    # User-defined number of Fourier Layers (each with QFT → R → iQFT → W → σ)
    R_params_per_layer = 2 * n_qubits  # 2 params per qubit (RY, RZ) for spectral convolution
    W_params_per_layer = n_qubits      # 1 param per qubit (RY) for skip connection
    params_per_layer = R_params_per_layer + W_params_per_layer
    
    for layer in range(n_fourier_layers):
        # Start after privacy parameters (if any)
        start_idx = privacy_params_count + layer * params_per_layer
        R_params = fno_params[start_idx:start_idx + R_params_per_layer]
        W_params = fno_params[start_idx + R_params_per_layer:start_idx + params_per_layer]
        fourier_layer(R_params, W_params, n_qubits, layer)
    
    # Q: Projection back to physical space (measurement)
    return qml.state()
    #return qml.probs(wires=range(n_qubits))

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

"""# Cost function for SV1
def cost_function(params):
    predicted_probs = quantum_fno(initial_norm, params)  # shape: (2^n,)

    # Your target vector must also be in probability space:
    # Normalize and square the amplitudes of the target state
    target_amplitudes = target_norm
    target_probs = qml.math.abs(target_amplitudes) ** 2  # Ensure real, normalized probs

    # Compute L2 loss between probability distributions
    diff = predicted_probs - target_probs
    mse_loss = qml.math.mean(diff**2)

    return mse_loss"""


#############################################################
# Training Configuration and Execution
##############################################################

# Training the FNO
print(f"\n Training Quantum FNO...")

# Adaptive training parameters based on system size and architecture depth
base_epochs = 100
# Scale epochs with both qubits and layers (deeper networks need more training)
n_epochs = max(base_epochs, int(base_epochs * math.sqrt(n_qubits/4) * math.sqrt(n_fourier_layers/3)))

# Scale learning rate with parameter count (more parameters need smaller learning rate)
param_count = total_params  # Use actual parameter count
base_stepsize = 0.05
stepsize = max(0.01, base_stepsize / math.sqrt(param_count/20))  # Adaptive learning rate

# Report interval based on epochs
report_interval = max(10, n_epochs // 8)  # Report 8 times during training


optimizer = qml.AdamOptimizer(stepsize=stepsize)
costs = []

#############################################################
# Training loop
#############################################################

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

##########################################################
# Save parameters
###########################################################
# Freeze parameters (disable gradient tracking)
frozen_params = qml.numpy.array(fno_params, requires_grad=False)
np.save("frozen_qfno_params.npy", frozen_params)



#########################################################
# 2D VISUALISATION
##########################################################
initial_2d_viz = reshape_to_2d(initial_norm)
target_2d_viz = reshape_to_2d(target_norm)
initial_pred_2d = reshape_to_2d(initial_predicted_physical)
learned_2d_viz = reshape_to_2d(learned_physical)


# Comprehensive 2D visualization with realistic tumor data
fig, axs = plt.subplots(2, 3, figsize=(18, 12))
privacy_status = f"Privacy: ε = {EPSILON}" if USE_PRIVACY else "No Privacy"
fig.suptitle(f'Quantum FNO for {tumor_type.title()} Tumor Growth ({privacy_status})', fontsize=16, fontweight='bold')
extent = [domain_y[0], domain_y[1], domain_x[0], domain_x[1]]

# Top row: Training data and learning progress
im1 = axs[0, 0].imshow(initial_density_qfno, extent=extent, aspect='auto', cmap='viridis', origin='lower')
data_protection_label = "[Data Protected]" if USE_PRIVACY else "[Standard Learning]"
axs[0, 0].set_title(f'Initial {tumor_type.title()} Tumor (PDE)\n{data_protection_label}')
axs[0, 0].set_xlabel('y Position')
axs[0, 0].set_ylabel('x Position')
plt.colorbar(im1, ax=axs[0, 0])

im2 = axs[0, 1].imshow(target_density_qfno, extent=extent, aspect='auto', cmap='viridis', origin='lower')
axs[0, 1].set_title(f'Target {tumor_type.title()} Tumor (PDE t=12mo)\n{data_protection_label}')
axs[0, 1].set_xlabel('y Position')
axs[0, 1].set_ylabel('x Position')
plt.colorbar(im2, ax=axs[0, 1])

# Training progress
axs[0, 2].plot(costs, 'b-', linewidth=2, label='Training Loss')
training_title = f'Quantum FNO Training\n({n_fourier_layers} layers, {privacy_status})'
axs[0, 2].set_title(training_title)
axs[0, 2].set_xlabel('Epoch')
axs[0, 2].set_ylabel('MSE Loss')
axs[0, 2].grid(True, alpha=0.3)
axs[0, 2].set_yscale('log')
axs[0, 2].legend()

# Add privacy/no-privacy indicator
if USE_PRIVACY:
    privacy_color = 'green' if EPSILON <= 1.0 else 'orange' if EPSILON <= 2.0 else 'red'
    indicator_text = f'Privacy: ε={EPSILON}'
else:
    privacy_color = 'blue'
    indicator_text = 'No Privacy'
    
axs[0, 2].text(0.02, 0.98, indicator_text, transform=axs[0, 2].transAxes, 
               verticalalignment='top', bbox=dict(boxstyle='round', facecolor=privacy_color, alpha=0.3))

# Bottom row: FNO predictions
im3 = axs[1, 0].imshow(initial_pred_2d, extent=extent, aspect='auto', cmap='plasma', origin='lower')
prediction_type = "with Privacy" if USE_PRIVACY else "Standard"
axs[1, 0].set_title(f'Quantum FNO Initial Prediction\n(Untrained, {prediction_type})')
axs[1, 0].set_xlabel('y Position')
axs[1, 0].set_ylabel('x Position')
plt.colorbar(im3, ax=axs[1, 0])

im4 = axs[1, 1].imshow(learned_2d_viz, extent=extent, aspect='auto', cmap='plasma', origin='lower')
axs[1, 1].set_title(f'Quantum FNO Learned Prediction\n(Trained, {prediction_type})')
axs[1, 1].set_xlabel('y Position')
axs[1, 1].set_ylabel('x Position')
plt.colorbar(im4, ax=axs[1, 1])

# Error analysis
error_2d = learned_2d_viz - target_2d_viz
im5 = axs[1, 2].imshow(error_2d, extent=extent, aspect='auto', cmap='RdBu', origin='lower')
axs[1, 2].set_title(f'Prediction Error\n(Learned - Target, {prediction_type})')
axs[1, 2].set_xlabel('y Position')
axs[1, 2].set_ylabel('x Position')
plt.colorbar(im5, ax=axs[1, 2])

plt.tight_layout()
#plt.savefig('figure_1.png', dpi=300)
plt.show()



# Additional visualization: Compare PDE solution evolution with QFNO prediction
fig, axs = plt.subplots(2, 4, figsize=(20, 10))

# Show PDE evolution at different time points
time_points = [0, len(t_pde)//3, 2*len(t_pde)//3, len(t_pde)-1]
time_labels = ['t=0mo', 't=4mo', 't=8mo', 't=12mo']

for i, (t_idx, label) in enumerate(zip(time_points, time_labels)):
    im = axs[0, i].imshow(solution_pde[t_idx], extent=extent, aspect='auto', cmap='plasma', origin='lower')
    axs[0, i].set_title(f'PDE Solution {label}')
    axs[0, i].set_xlabel('y Position')
    axs[0, i].set_ylabel('x Position')
    plt.colorbar(im, ax=axs[0, i])

# Show QFNO learning progression
axs[1, 0].imshow(initial_density_qfno, extent=extent, aspect='auto', cmap='viridis', origin='lower')
axs[1, 0].set_title('QFNO Input (t=0)')
axs[1, 0].set_xlabel('y Position')
axs[1, 0].set_ylabel('x Position')

axs[1, 1].imshow(target_density_qfno, extent=extent, aspect='auto', cmap='viridis', origin='lower')
axs[1, 1].set_title('QFNO Target (t=12mo)')
axs[1, 1].set_xlabel('y Position')
axs[1, 1].set_ylabel('x Position')

axs[1, 2].imshow(learned_2d_viz, extent=extent, aspect='auto', cmap='plasma', origin='lower')
axs[1, 2].set_title('QFNO Prediction')
axs[1, 2].set_xlabel('y Position')
axs[1, 2].set_ylabel('x Position')

# Error analysis
error_2d = learned_2d_viz - target_2d_viz
axs[1, 3].imshow(error_2d, extent=extent, aspect='auto', cmap='RdBu', origin='lower')
axs[1, 3].set_title('Prediction Error')
axs[1, 3].set_xlabel('y Position')
axs[1, 3].set_ylabel('x Position')

plt.tight_layout()
#plt.savefig('figure_2.png', dpi=300)
plt.show()
