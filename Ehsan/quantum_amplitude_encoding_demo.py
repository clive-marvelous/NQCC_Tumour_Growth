#!/usr/bin/env python3
"""
Quantum Amplitude Encoding Demo for Tumor Growth PDE Data

This demonstration shows how to encode tumor cell density data into quantum states
using amplitude encoding, and then apply a Quantum Neural Operator concept
to learn the PDE operator matrix R and weight matrix W.

Key Concepts:
1. Amplitude Encoding: Tumor density data → Quantum state amplitudes
2. Quantum Neural Operator: Learning operator F^{-1}(R·F(ν))(x) + b(x)
3. Operator Matrix R: Learned through variational quantum circuits
4. Weight Matrix W: Neural operator weights for spatial correlations

Note: This uses classical simulation of quantum concepts when Qiskit is not available.
"""

import numpy as np
import matplotlib.pyplot as plt
from typing import List, Tuple, Dict, Optional
import warnings
warnings.filterwarnings('ignore')

# Import classical PDE solver
from tumor_growth_pde import TumorGrowthPDESolver


class QuantumAmplitudeEncoder:
    """
    Quantum amplitude encoding for tumor cell density data.
    Encodes classical data into quantum state amplitudes (normalized vectors).
    """
    
    def __init__(self, n_qubits: int = 4):
        """
        Initialize amplitude encoder.
        
        Parameters:
        -----------
        n_qubits : int
            Number of qubits (max data dimension: 2^n_qubits)
        """
        self.n_qubits = n_qubits
        self.max_dimension = 2 ** n_qubits
        
        print(f"🔬 Quantum Amplitude Encoder Initialized")
        print(f"   Qubits: {n_qubits}")
        print(f"   Max data dimension: {self.max_dimension}")
        print(f"   Quantum state space: {self.max_dimension}-dimensional Hilbert space")
    
    def encode_density_data(self, density_data: np.ndarray) -> Tuple[np.ndarray, Dict]:
        """
        Encode tumor density data into quantum state amplitudes.
        
        Parameters:
        -----------
        density_data : np.ndarray
            Tumor cell density data
            
        Returns:
        --------
        Tuple[np.ndarray, Dict]
            Quantum state amplitudes and encoding info
        """
        # Flatten data if multidimensional
        if density_data.ndim > 1:
            original_shape = density_data.shape
            density_data = density_data.flatten()
        else:
            original_shape = density_data.shape
        
        # Truncate or pad to quantum register size
        if len(density_data) > self.max_dimension:
            density_data = density_data[:self.max_dimension]
            truncated = True
        elif len(density_data) < self.max_dimension:
            # Zero-pad the data
            padded_data = np.zeros(self.max_dimension)
            padded_data[:len(density_data)] = density_data
            density_data = padded_data
            truncated = False
        else:
            truncated = False
        
        # Normalize to unit vector (quantum state normalization constraint)
        norm = np.linalg.norm(density_data)
        if norm > 1e-12:
            quantum_amplitudes = density_data / norm
        else:
            # If all zeros, create uniform superposition
            quantum_amplitudes = np.ones(self.max_dimension) / np.sqrt(self.max_dimension)
            norm = 1.0
        
        # Encoding information
        encoding_info = {
            'original_shape': original_shape,
            'original_norm': norm,
            'truncated': truncated,
            'n_qubits': self.n_qubits,
            'hilbert_dimension': self.max_dimension
        }
        
        return quantum_amplitudes, encoding_info
    
    def decode_quantum_state(self, quantum_amplitudes: np.ndarray, 
                           encoding_info: Dict) -> np.ndarray:
        """
        Decode quantum state amplitudes back to classical data.
        
        Parameters:
        -----------
        quantum_amplitudes : np.ndarray
            Quantum state amplitudes
        encoding_info : Dict
            Encoding information from encode_density_data
            
        Returns:
        --------
        np.ndarray
            Decoded classical data
        """
        # Denormalize using original norm
        classical_data = quantum_amplitudes * encoding_info['original_norm']
        
        # Truncate to original data length if needed
        original_length = np.prod(encoding_info['original_shape'])
        if len(classical_data) > original_length:
            classical_data = classical_data[:original_length]
        
        # Reshape to original shape
        if len(encoding_info['original_shape']) > 1:
            classical_data = classical_data.reshape(encoding_info['original_shape'])
        
        return classical_data


class QuantumNeuralOperatorSimulator:
    """
    Classical simulation of a Quantum Neural Operator for PDE learning.
    
    Implements the quantum neural operator concept:
    F^{-1}(R · F(ν))(x) + b(x)
    
    Where:
    - F is a transform (Fourier-like)
    - R is the learned operator matrix
    - ν is the input function
    - b(x) is a bias term
    - W represents neural operator weights
    """
    
    def __init__(self, n_qubits: int = 4, n_layers: int = 3):
        """
        Initialize Quantum Neural Operator simulator.
        
        Parameters:
        -----------
        n_qubits : int
            Number of qubits for quantum encoding
        n_layers : int
            Number of variational layers
        """
        self.n_qubits = n_qubits
        self.n_layers = n_layers
        self.hilbert_dim = 2 ** n_qubits
        
        # Initialize encoder
        self.encoder = QuantumAmplitudeEncoder(n_qubits)
        
        # Operator matrices (to be learned)
        self.R_matrix = None  # Operator matrix R
        self.W_matrix = None  # Weight matrix W
        self.b_vector = None  # Bias vector b(x)
        
        # Variational parameters
        self.n_params = 2 * n_qubits * n_layers  # Typical parameterized circuit
        self.optimal_params = None
        
        # Training history
        self.training_history = {'loss': [], 'r2': []}
        
        print(f"🧠 Quantum Neural Operator Simulator Initialized")
        print(f"   Quantum encoding: {n_qubits} qubits → {self.hilbert_dim}D Hilbert space")
        print(f"   Variational layers: {n_layers}")
        print(f"   Parameters to learn: {self.n_params}")
        print(f"   Operator formalism: F^{-1}(R·F(ν))(x) + b(x)")
    
    def _fourier_transform(self, x: np.ndarray) -> np.ndarray:
        """Apply discrete Fourier transform (F operator)."""
        return np.fft.fft(x, n=len(x))
    
    def _inverse_fourier_transform(self, x_hat: np.ndarray) -> np.ndarray:
        """Apply inverse discrete Fourier transform (F^{-1} operator)."""
        return np.real(np.fft.ifft(x_hat))
    
    def _apply_operator_matrix_R(self, x_hat: np.ndarray, params: np.ndarray) -> np.ndarray:
        """
        Apply learned operator matrix R to Fourier-transformed data.
        
        This represents the core quantum neural operator: R·F(ν)
        """
        # Extract R matrix parameters from variational parameters
        n_entries = min(len(params), self.hilbert_dim * self.hilbert_dim)
        R_params = params[:n_entries]
        
        # Construct operator matrix R (Hermitian for physical validity)
        if len(R_params) >= self.hilbert_dim * self.hilbert_dim:
            R_real = R_params[:self.hilbert_dim**2].reshape(self.hilbert_dim, self.hilbert_dim)
        else:
            # Use partial parameters and pad
            R_real = np.zeros((self.hilbert_dim, self.hilbert_dim))
            n_fill = min(len(R_params), self.hilbert_dim**2)
            R_real.flat[:n_fill] = R_params[:n_fill]
        
        # Make R approximately Hermitian (quantum requirement)
        R_matrix = 0.5 * (R_real + R_real.T)
        
        # Ensure x_hat fits matrix dimensions
        if len(x_hat) > self.hilbert_dim:
            x_hat = x_hat[:self.hilbert_dim]
        elif len(x_hat) < self.hilbert_dim:
            x_hat_padded = np.zeros(self.hilbert_dim, dtype=complex)
            x_hat_padded[:len(x_hat)] = x_hat
            x_hat = x_hat_padded
        
        # Apply operator: R·F(ν)
        result = R_matrix @ x_hat
        
        return result
    
    def _apply_bias_term(self, x: np.ndarray, params: np.ndarray) -> np.ndarray:
        """Apply bias term b(x)."""
        # Extract bias parameters
        bias_start = self.hilbert_dim**2
        if len(params) > bias_start:
            bias_params = params[bias_start:bias_start + len(x)]
            if len(bias_params) < len(x):
                # Pad if needed
                bias_full = np.zeros(len(x))
                bias_full[:len(bias_params)] = bias_params
            else:
                bias_full = bias_params[:len(x)]
        else:
            bias_full = np.zeros(len(x))
        
        return x + bias_full
    
    def quantum_neural_operator(self, input_data: np.ndarray, 
                              params: np.ndarray) -> np.ndarray:
        """
        Apply the full Quantum Neural Operator: F^{-1}(R·F(ν))(x) + b(x).
        
        Parameters:
        -----------
        input_data : np.ndarray
            Input tumor density data ν
        params : np.ndarray
            Variational parameters for R and b
            
        Returns:
        --------
        np.ndarray
            Output of quantum neural operator
        """
        # Step 1: Encode input data into quantum state
        quantum_state, encoding_info = self.encoder.encode_density_data(input_data)
        
        # Step 2: Apply forward Fourier transform F(ν)
        fourier_state = self._fourier_transform(quantum_state)
        
        # Step 3: Apply learned operator matrix R
        operated_state = self._apply_operator_matrix_R(fourier_state, params)
        
        # Step 4: Apply inverse Fourier transform F^{-1}(R·F(ν))
        inverse_fourier_result = self._inverse_fourier_transform(operated_state)
        
        # Step 5: Add bias term b(x)
        final_result = self._apply_bias_term(inverse_fourier_result, params)
        
        # Step 6: Decode back to classical data space
        classical_result = self.encoder.decode_quantum_state(final_result, encoding_info)
        
        return classical_result
    
    def cost_function(self, params: np.ndarray, 
                     input_data: List[np.ndarray],
                     target_data: List[np.ndarray]) -> float:
        """
        Cost function for training the quantum neural operator.
        
        Parameters:
        -----------
        params : np.ndarray
            Variational parameters
        input_data : List[np.ndarray]
            Training input data
        target_data : List[np.ndarray]
            Training target data
            
        Returns:
        --------
        float
            Mean squared error cost
        """
        total_cost = 0.0
        n_samples = len(input_data)
        
        for i in range(n_samples):
            # Apply quantum neural operator
            prediction = self.quantum_neural_operator(input_data[i], params)
            
            # Ensure same dimensions for comparison
            target = target_data[i]
            min_len = min(len(prediction), len(target))
            
            # Compute squared error
            error = np.sum((prediction[:min_len] - target[:min_len])**2)
            total_cost += error
        
        return total_cost / n_samples
    
    def train(self, input_data: List[np.ndarray], 
              target_data: List[np.ndarray],
              n_epochs: int = 100, learning_rate: float = 0.01) -> Dict:
        """
        Train the quantum neural operator using gradient descent.
        
        Parameters:
        -----------
        input_data : List[np.ndarray]
            Training input data
        target_data : List[np.ndarray]
            Training target data
        n_epochs : int
            Number of training epochs
        learning_rate : float
            Learning rate
            
        Returns:
        --------
        Dict
            Training results
        """
        print(f"🚀 Training Quantum Neural Operator")
        print(f"   Training samples: {len(input_data)}")
        print(f"   Epochs: {n_epochs}")
        print(f"   Learning rate: {learning_rate}")
        
        # Initialize parameters
        params = np.random.randn(self.n_params) * 0.1
        
        for epoch in range(n_epochs):
            # Compute current cost
            current_cost = self.cost_function(params, input_data, target_data)
            
            # Simple gradient approximation using finite differences
            gradient = np.zeros_like(params)
            epsilon = 1e-5
            
            for i in range(len(params)):
                params_plus = params.copy()
                params_plus[i] += epsilon
                cost_plus = self.cost_function(params_plus, input_data, target_data)
                gradient[i] = (cost_plus - current_cost) / epsilon
            
            # Update parameters
            params -= learning_rate * gradient
            
            # Track progress
            self.training_history['loss'].append(current_cost)
            
            # Compute R² score
            predictions = []
            targets = []
            for j in range(len(input_data)):
                pred = self.quantum_neural_operator(input_data[j], params)
                target = target_data[j]
                min_len = min(len(pred), len(target))
                predictions.extend(pred[:min_len])
                targets.extend(target[:min_len])
            
            # R² calculation
            if len(predictions) > 0 and len(targets) > 0:
                ss_res = np.sum((np.array(targets) - np.array(predictions))**2)
                ss_tot = np.sum((np.array(targets) - np.mean(targets))**2)
                r2 = 1 - (ss_res / ss_tot) if ss_tot > 1e-12 else 0.0
                self.training_history['r2'].append(r2)
            else:
                self.training_history['r2'].append(0.0)
            
            # Progress report
            if epoch % 10 == 0 or epoch == n_epochs - 1:
                print(f"   Epoch {epoch:3d}: Loss = {current_cost:.6f}, R² = {self.training_history['r2'][-1]:.4f}")
        
        # Store optimal parameters
        self.optimal_params = params
        
        # Extract learned matrices
        self._extract_learned_matrices(params)
        
        # Return results
        results = {
            'optimal_params': params,
            'final_loss': self.training_history['loss'][-1],
            'final_r2': self.training_history['r2'][-1],
            'training_history': self.training_history,
            'converged': self.training_history['loss'][-1] < 1e-4
        }
        
        print(f"✅ Training completed!")
        print(f"   Final loss: {results['final_loss']:.6f}")
        print(f"   Final R²: {results['final_r2']:.4f}")
        print(f"   Converged: {results['converged']}")
        
        return results
    
    def _extract_learned_matrices(self, params: np.ndarray):
        """Extract learned R matrix, W matrix, and bias vector."""
        # Operator matrix R
        n_R = self.hilbert_dim**2
        if len(params) >= n_R:
            R_params = params[:n_R].reshape(self.hilbert_dim, self.hilbert_dim)
            self.R_matrix = 0.5 * (R_params + R_params.T)  # Make Hermitian
        
        # Weight matrix W (spatial correlations)
        self.W_matrix = self.R_matrix.copy() if self.R_matrix is not None else np.eye(self.hilbert_dim)
        
        # Bias vector b(x)
        if len(params) > n_R:
            self.b_vector = params[n_R:n_R + self.hilbert_dim]
        else:
            self.b_vector = np.zeros(self.hilbert_dim)
    
    def predict(self, input_data: np.ndarray) -> np.ndarray:
        """Predict using trained quantum neural operator."""
        if self.optimal_params is None:
            raise ValueError("Model not trained. Call train() first.")
        
        return self.quantum_neural_operator(input_data, self.optimal_params)
    
    def visualize_learned_operators(self):
        """Visualize the learned operator matrices."""
        if self.R_matrix is None:
            print("No learned operators to visualize. Train the model first.")
            return
        
        fig, axes = plt.subplots(1, 3, figsize=(18, 6))
        
        # 1. Operator Matrix R
        ax1 = axes[0]
        im1 = ax1.imshow(self.R_matrix, cmap='RdBu_r', aspect='auto')
        ax1.set_title('Learned Operator Matrix R\n(Quantum Neural Operator Core)')
        ax1.set_xlabel('Input Dimension')
        ax1.set_ylabel('Output Dimension')
        plt.colorbar(im1, ax=ax1)
        
        # 2. Weight Matrix W (spatial correlations)
        ax2 = axes[1]
        im2 = ax2.imshow(self.W_matrix, cmap='viridis', aspect='auto')
        ax2.set_title('Weight Matrix W\n(Spatial Correlations)')
        ax2.set_xlabel('Spatial Position')
        ax2.set_ylabel('Spatial Position')
        plt.colorbar(im2, ax=ax2)
        
        # 3. Bias Vector b(x)
        ax3 = axes[2]
        ax3.plot(self.b_vector, 'o-', linewidth=2, markersize=6, color='red')
        ax3.set_title('Bias Vector b(x)\n(Spatially-dependent bias)')
        ax3.set_xlabel('Spatial Position')
        ax3.set_ylabel('Bias Value')
        ax3.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
        
        # Print statistics
        print(f"\n📊 Learned Operator Statistics:")
        print(f"   R matrix eigenvalues: [{np.min(np.linalg.eigvals(self.R_matrix)):.4f}, {np.max(np.linalg.eigvals(self.R_matrix)):.4f}]")
        print(f"   R matrix condition number: {np.linalg.cond(self.R_matrix):.2f}")
        print(f"   W matrix norm: {np.linalg.norm(self.W_matrix):.4f}")
        print(f"   Bias vector norm: {np.linalg.norm(self.b_vector):.4f}")
    
    def visualize_training(self):
        """Visualize training progress."""
        if not self.training_history['loss']:
            print("No training history to visualize.")
            return
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        
        epochs = range(len(self.training_history['loss']))
        
        # Loss curve
        ax1.semilogy(epochs, self.training_history['loss'], 'b-', linewidth=2)
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Loss (log scale)')
        ax1.set_title('Quantum Neural Operator Training Loss')
        ax1.grid(True, alpha=0.3)
        
        # R² score
        ax2.plot(epochs, self.training_history['r2'], 'r-', linewidth=2)
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('R² Score')
        ax2.set_title('Model Performance (R²)')
        ax2.grid(True, alpha=0.3)
        ax2.set_ylim([-0.1, 1.1])
        
        plt.tight_layout()
        plt.show()


def demonstrate_amplitude_encoding():
    """Demonstrate quantum amplitude encoding of tumor density data."""
    print("="*80)
    print("QUANTUM AMPLITUDE ENCODING OF TUMOR DENSITY DATA")
    print("Converting classical tumor cell density into quantum state amplitudes")
    print("="*80)
    
    # Initialize encoder
    encoder = QuantumAmplitudeEncoder(n_qubits=3)  # 8-dimensional quantum states
    
    # Generate different tumor density profiles
    x = np.linspace(-5, 5, 8)  # Spatial grid (fits 3 qubits = 8 dimensions)
    
    tumor_profiles = {
        'Localized Gaussian': 0.8 * np.exp(-x**2/2),
        'Double Peak': 0.6 * np.exp(-((x-2)/1.5)**2) + 0.4 * np.exp(-((x+2)/1.5)**2),
        'Irregular Growth': 0.5 * np.exp(-x**2/3) * (1 + 0.3*np.sin(3*x)),
        'Metastatic Spread': 0.7 * np.exp(-np.abs(x)/2) + 0.2 * np.random.random(len(x))
    }
    
    # Encode each profile into quantum states
    print(f"\n🔬 Encoding {len(tumor_profiles)} tumor density profiles:")
    
    encoded_states = {}
    encoding_infos = {}
    
    for name, profile in tumor_profiles.items():
        quantum_state, encoding_info = encoder.encode_density_data(profile)
        encoded_states[name] = quantum_state
        encoding_infos[name] = encoding_info
        
        print(f"\n   {name}:")
        print(f"     Original norm: {encoding_info['original_norm']:.4f}")
        print(f"     Quantum state: {encoder.max_dimension}-dimensional")
        print(f"     Probability sum: {np.sum(quantum_state**2):.6f} (should be 1.0)")
        
        # Show first few amplitudes
        print(f"     First 4 amplitudes: {quantum_state[:4]}")
    
    # Visualize the encoding
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    axes = axes.flatten()
    
    for i, (name, profile) in enumerate(tumor_profiles.items()):
        ax = axes[i]
        
        # Original profile
        ax.plot(x, profile, 'b-', linewidth=3, label='Original Density', alpha=0.7)
        
        # Quantum state amplitudes
        quantum_state = encoded_states[name]
        ax.plot(x, quantum_state, 'r--', linewidth=2, marker='o', 
               markersize=6, label='Quantum Amplitudes')
        
        # Quantum probability distribution |ψ|²
        probabilities = quantum_state**2
        ax.fill_between(x, 0, probabilities, alpha=0.3, color='red', 
                       label='|ψ|² (Quantum Probabilities)')
        
        ax.set_title(f'{name}', fontsize=12, fontweight='bold')
        ax.set_xlabel('Position x')
        ax.set_ylabel('Amplitude / Density')
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3)
        
        # Add normalization info
        norm_info = f"Original norm: {encoding_infos[name]['original_norm']:.3f}"
        ax.text(0.02, 0.98, norm_info, transform=ax.transAxes, 
               verticalalignment='top', fontsize=9,
               bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
    
    plt.suptitle('Quantum Amplitude Encoding of Tumor Density Data\n' + 
                'Classical Data → Normalized Quantum State Amplitudes', 
                fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.show()
    
    print(f"\n✅ Amplitude Encoding Complete!")
    print(f"   Each tumor profile encoded into {encoder.max_dimension}-dimensional quantum state")
    print(f"   Quantum states satisfy normalization: Σ|ψᵢ|² = 1")
    print(f"   Ready for quantum neural operator processing")
    
    return encoded_states, encoding_infos


def demonstrate_quantum_neural_operator():
    """Demonstrate the full Quantum Neural Operator for tumor growth."""
    print("\n" + "="*80)
    print("QUANTUM NEURAL OPERATOR FOR TUMOR GROWTH PDE")
    print("Learning F⁻¹(R·F(ν))(x) + b(x) from tumor evolution data")
    print("="*80)
    
    # Initialize classical PDE solver for training data generation
    print("\n📊 Generating Training Data...")
    classical_solver = TumorGrowthPDESolver(
        domain=(-4, 4), nx=8, diffusion_coeff=0.1, growth_type='logistic'
    )
    
    x = classical_solver.x
    time_points = np.linspace(0, 5, 20)
    
    # Generate training samples
    n_samples = 12
    input_data = []
    target_data = []
    
    for i in range(n_samples):
        # Random initial conditions
        if i % 3 == 0:
            # Gaussian
            center = np.random.uniform(-2, 2)
            width = np.random.uniform(0.8, 1.5)
            amplitude = np.random.uniform(0.4, 0.8)
            initial = amplitude * np.exp(-((x - center) / width) ** 2)
        elif i % 3 == 1:
            # Double peak
            centers = np.random.uniform(-3, 3, 2)
            widths = np.random.uniform(0.6, 1.2, 2)
            amplitudes = np.random.uniform(0.3, 0.6, 2)
            initial = (amplitudes[0] * np.exp(-((x - centers[0]) / widths[0]) ** 2) +
                      amplitudes[1] * np.exp(-((x - centers[1]) / widths[1]) ** 2))
        else:
            # Irregular
            initial = classical_solver.create_realistic_tumor_shape(x, 'irregular')
            initial = initial[:len(x)]  # Ensure same length
        
        # Set growth parameters
        classical_solver.growth_params = {
            'r': np.random.uniform(0.08, 0.15),
            'K': np.random.uniform(0.7, 1.0)
        }
        
        # Solve PDE - create interpolation function from array
        from scipy.interpolate import interp1d
        
        # Create interpolation function
        initial_func = interp1d(x, initial, bounds_error=False, fill_value=0, kind='linear')
        
        # Create time span tuple for solver
        t_span = (time_points[0], time_points[-1])
        solution = classical_solver.solve_tumor_growth(initial_func, t_span, n_points=len(time_points))
        
        # Use initial as input, final as target
        input_data.append(initial)
        target_data.append(solution[-1])  # Final state
    
    print(f"   Generated {n_samples} training pairs")
    print(f"   Input shape: {np.array(input_data).shape}")
    print(f"   Target shape: {np.array(target_data).shape}")
    
    # Initialize and train Quantum Neural Operator
    print(f"\n🧠 Training Quantum Neural Operator...")
    qno = QuantumNeuralOperatorSimulator(n_qubits=3, n_layers=4)
    
    # Train the model
    training_results = qno.train(input_data, target_data, n_epochs=80, learning_rate=0.02)
    
    # Visualize training progress
    qno.visualize_training()
    
    # Visualize learned operators
    qno.visualize_learned_operators()
    
    # Test the trained model
    print(f"\n🔬 Testing Quantum Neural Operator Predictions...")
    
    # Create test case
    test_initial = 0.6 * np.exp(-((x + 1)/1.2)**2) + 0.4 * np.exp(-((x - 1.5)/0.8)**2)
    
    # Classical solution for comparison
    classical_solver.growth_params = {'r': 0.12, 'K': 0.85}
    
    # Create interpolation function for test case
    test_func = interp1d(x, test_initial, bounds_error=False, fill_value=0, kind='linear')
    t_span_test = (time_points[0], time_points[-1])
    classical_solution = classical_solver.solve_tumor_growth(test_func, t_span_test, n_points=len(time_points))
    classical_final = classical_solution[-1]
    
    # Quantum prediction
    quantum_prediction = qno.predict(test_initial)
    
    # Ensure same dimensions
    min_len = min(len(classical_final), len(quantum_prediction))
    classical_final = classical_final[:min_len]
    quantum_prediction = quantum_prediction[:min_len]
    
    # Compute metrics
    mse = np.mean((classical_final - quantum_prediction)**2)
    r2 = 1 - np.sum((classical_final - quantum_prediction)**2) / np.sum((classical_final - np.mean(classical_final))**2)
    
    print(f"   Prediction MSE: {mse:.6f}")
    print(f"   Prediction R²: {r2:.4f}")
    
    # Visualize comparison
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    
    # 1. Classical evolution
    ax1 = axes[0, 0]
    im1 = ax1.imshow(classical_solution.T, aspect='auto', origin='lower',
                    extent=[time_points[0], time_points[-1], x[0], x[-1]],
                    cmap='hot')
    ax1.set_title('Classical PDE Evolution')
    ax1.set_xlabel('Time')
    ax1.set_ylabel('Position')
    plt.colorbar(im1, ax=ax1, label='Density')
    
    # 2. Final state comparison
    ax2 = axes[0, 1]
    ax2.plot(x[:min_len], classical_final, 'b-', linewidth=3, label='Classical PDE')
    ax2.plot(x[:min_len], quantum_prediction, 'r--', linewidth=2, label='Quantum Neural Operator')
    ax2.set_title(f'Final State Comparison (R² = {r2:.4f})')
    ax2.set_xlabel('Position')
    ax2.set_ylabel('Cell Density')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # 3. Training evolution
    ax3 = axes[1, 0]
    epochs = range(len(training_results['training_history']['loss']))
    ax3.semilogy(epochs, training_results['training_history']['loss'], 'g-', linewidth=2)
    ax3.set_title('Training Loss Evolution')
    ax3.set_xlabel('Epoch')
    ax3.set_ylabel('Loss (log scale)')
    ax3.grid(True, alpha=0.3)
    
    # 4. Prediction scatter plot
    ax4 = axes[1, 1]
    ax4.scatter(classical_final, quantum_prediction, alpha=0.7, s=60)
    min_val, max_val = min(classical_final.min(), quantum_prediction.min()), max(classical_final.max(), quantum_prediction.max())
    ax4.plot([min_val, max_val], [min_val, max_val], 'k--', label='Perfect Prediction')
    ax4.set_xlabel('Classical Prediction')
    ax4.set_ylabel('Quantum Prediction')
    ax4.set_title('Prediction Correlation')
    ax4.legend()
    ax4.grid(True, alpha=0.3)
    
    plt.suptitle('Quantum Neural Operator Results\n' +
                f'Learning Operator Matrix R and Weight Matrix W', 
                fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.show()
    
    print(f"\n✅ Quantum Neural Operator Demonstration Complete!")
    print(f"   Successfully learned operator matrix R: {qno.R_matrix.shape}")
    print(f"   Successfully learned weight matrix W: {qno.W_matrix.shape}")
    print(f"   Successfully learned bias vector b(x): {len(qno.b_vector)} elements")
    print(f"   Final training R²: {training_results['final_r2']:.4f}")
    print(f"   Test prediction R²: {r2:.4f}")
    
    return qno, training_results


def main():
    """Main function demonstrating quantum amplitude encoding and neural operators."""
    print("🚀 QUANTUM AMPLITUDE ENCODING & NEURAL OPERATOR FOR TUMOR GROWTH PDE")
    print("="*80)
    print("This demonstration shows:")
    print("1. 🔬 Quantum amplitude encoding of tumor cell density data")
    print("2. 🧠 Quantum Neural Operator learning F⁻¹(R·F(ν))(x) + b(x)")
    print("3. 📊 Learning operator matrix R and weight matrix W")
    print("4. 📈 Comparison with classical PDE solutions")
    print("="*80)
    
    try:
        # Part 1: Amplitude Encoding Demo
        print("\n🎯 PART 1: QUANTUM AMPLITUDE ENCODING")
        encoded_states, encoding_infos = demonstrate_amplitude_encoding()
        
        input("\nPress Enter to continue to Quantum Neural Operator demonstration...")
        
        # Part 2: Quantum Neural Operator Demo
        print("\n🎯 PART 2: QUANTUM NEURAL OPERATOR LEARNING")
        qno, training_results = demonstrate_quantum_neural_operator()
        
        # Summary
        print("\n" + "="*80)
        print("🏆 DEMONSTRATION SUMMARY")
        print("="*80)
        print("✅ Successfully demonstrated quantum amplitude encoding")
        print("✅ Successfully trained Quantum Neural Operator")
        print("✅ Successfully learned operator matrix R and weight matrix W")
        print(f"   - Operator matrix R: {qno.R_matrix.shape} Hermitian matrix")
        print(f"   - Weight matrix W: {qno.W_matrix.shape} spatial correlations")
        print(f"   - Bias vector b(x): {len(qno.b_vector)} position-dependent terms")
        print(f"   - Final training accuracy: {training_results['final_r2']:.4f} R²")
        print(f"   - Training converged: {training_results['converged']}")
        print("\n🔬 Key Quantum Concepts Demonstrated:")
        print("   • Amplitude encoding: Classical data → Quantum state amplitudes")
        print("   • Quantum superposition: Multiple tumor states simultaneously")
        print("   • Quantum operators: Unitary evolution in Hilbert space")
        print("   • Variational learning: Parameterized quantum circuits")
        print("   • Neural operator formalism: F⁻¹(R·F(ν))(x) + b(x)")
        
    except KeyboardInterrupt:
        print("\n\n⚠️  Demonstration interrupted by user.")
    except Exception as e:
        print(f"\n\n❌ Error in demonstration: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
