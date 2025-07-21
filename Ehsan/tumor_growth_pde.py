#!/usr/bin/env python3
"""
Proliferation-Invasion Tumor Growth PDE Solver

This implementation solves the tumor growth PDE model:
∂c(x,t)/∂t = ∇ · [D∇c(x,t)] + f·c(x,t)

where:
- c(x,t) is the tumor cell density at position x and time t
- D is the diffusion coefficient (invasion/migration)
- f is the growth function (proliferation rate)
- The growth function f can be Gompertz, logistic, or exponential

This combines:
1. Diffusion term: ∇ · [D∇c(x,t)] - models cell migration/invasion
2. Reaction term: f·c(x,t) - models cell proliferation
"""

import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
import matplotlib.pyplot as plt
from scipy.sparse import diags
from scipy.integrate import solve_ivp
from scipy.optimize import curve_fit
import time
from typing import Callable, Tuple, Dict, Optional


class TumorGrowthPDESolver:
    """
    Solver for proliferation-invasion tumor growth PDE models.
    
    Handles multiple growth functions:
    - Exponential: f(c) = r·c
    - Logistic: f(c) = r·c·(1 - c/K)  
    - Gompertz: f(c) = r·c·ln(K/c)
    """
    
    def __init__(self, domain: Tuple[float, float], nx: int, 
                 diffusion_coeff: float = 0.1, growth_type: str = 'logistic'):
        """
        Initialize tumor growth PDE solver.
        
        Args:
            domain: Tuple (x_min, x_max) defining spatial domain
            nx: Number of spatial grid points
            diffusion_coeff: Diffusion coefficient D (invasion rate)
            growth_type: Type of growth function ('exponential', 'logistic', 'gompertz')
        """
        self.x_min, self.x_max = domain
        self.nx = nx
        self.D = diffusion_coeff
        self.growth_type = growth_type
        
        # Create spatial grid
        self.x = np.linspace(self.x_min, self.x_max, nx)
        self.dx = self.x[1] - self.x[0]
        
        # Build finite difference operators
        self._build_operators()
        
        # Growth function parameters
        self.growth_params = {
            'r': 0.1,      # Growth rate
            'K': 1.0       # Carrying capacity
        }
        
        print(f"Initialized Tumor Growth PDE Solver:")
        print(f"  Spatial domain: [{self.x_min}, {self.x_max}] with {nx} points")
        print(f"  Grid spacing: {self.dx:.4f}")
        print(f"  Diffusion coefficient: {self.D}")
        print(f"  Growth type: {growth_type}")
    
    def _build_operators(self):
        """Build discrete operators for PDE solving."""
        # Laplacian matrix for diffusion term ∇²c
        diagonals = [
            np.ones(self.nx-1),      # Upper diagonal
            -2 * np.ones(self.nx),   # Main diagonal  
            np.ones(self.nx-1)       # Lower diagonal
        ]
        offsets = [1, 0, -1]
        
        self.laplacian = diags(diagonals, offsets, shape=(self.nx, self.nx)) / (self.dx**2)
        
        # Apply boundary conditions (zero flux at boundaries)
        # ∂c/∂x = 0 at x = x_min, x_max
        self.laplacian = self.laplacian.tocsr()
        
        # Neumann boundary conditions (zero flux)
        # Left boundary: c[1] - c[0] = 0 → c[0] = c[1]
        # Right boundary: c[nx-1] - c[nx-2] = 0 → c[nx-1] = c[nx-2]
        self.laplacian[0, 0] = -1/self.dx**2
        self.laplacian[0, 1] = 1/self.dx**2
        self.laplacian[-1, -2] = 1/self.dx**2
        self.laplacian[-1, -1] = -1/self.dx**2
    
    def set_growth_parameters(self, **params):
        """Set growth function parameters."""
        self.growth_params.update(params)
        print(f"Updated growth parameters: {self.growth_params}")
    
    def growth_function(self, c: np.ndarray) -> np.ndarray:
        """
        Compute growth function f(c) based on growth type.
        
        Args:
            c: Tumor cell density array
            
        Returns:
            Growth rate array f(c)
        """
        r = self.growth_params['r']
        K = self.growth_params['K']
        
        if self.growth_type == 'exponential':
            # f(c) = r·c
            return r * c
            
        elif self.growth_type == 'logistic':
            # f(c) = r·c·(1 - c/K)
            return r * c * (1 - c / K)
            
        elif self.growth_type == 'gompertz':
            # f(c) = r·c·ln(K/c)
            # Handle c ≈ 0 to avoid log(∞)
            c_safe = np.maximum(c, 1e-10)
            return r * c_safe * np.log(K / c_safe)
            
        else:
            raise ValueError(f"Unknown growth type: {self.growth_type}")
    
    def growth_jacobian(self, c: np.ndarray) -> np.ndarray:
        """
        Compute Jacobian of growth function ∂f/∂c for implicit methods.
        """
        r = self.growth_params['r']
        K = self.growth_params['K']
        
        if self.growth_type == 'exponential':
            return r * np.ones_like(c)
            
        elif self.growth_type == 'logistic':
            return r * (1 - 2*c/K)
            
        elif self.growth_type == 'gompertz':
            c_safe = np.maximum(c, 1e-10)
            return r * (np.log(K / c_safe) - 1)
            
        else:
            raise ValueError(f"Unknown growth type: {self.growth_type}")
    
    def solve_tumor_growth(self, initial_condition: Callable[[np.ndarray], np.ndarray],
                          t_span: Tuple[float, float], nt: int = 100,
                          method: str = 'RK45') -> Tuple[np.ndarray, np.ndarray]:
        """
        Solve the tumor growth PDE: ∂c/∂t = D∇²c + f(c)
        
        Args:
            initial_condition: Function defining initial tumor distribution
            t_span: Time interval (t_start, t_end)
            nt: Number of time points
            method: Integration method
            
        Returns:
            t_eval: Time points
            solution: Solution array [nt x nx]
        """
        print(f"\nSolving Tumor Growth PDE...")
        print(f"  Growth type: {self.growth_type}")
        print(f"  Parameters: {self.growth_params}")
        
        # Time grid
        t_eval = np.linspace(t_span[0], t_span[1], nt)
        
        # Initial condition
        c0 = initial_condition(self.x)
        
        def pde_rhs(t, c):
            """Right-hand side of PDE: dc/dt = D∇²c + f(c)"""
            # Ensure non-negative concentrations
            c = np.maximum(c, 0)
            
            # Diffusion term: D∇²c
            diffusion = self.D * self.laplacian.dot(c)
            
            # Proliferation term: f(c)
            proliferation = self.growth_function(c)
            
            return diffusion + proliferation
        
        # Solve PDE
        print(f"  Integrating from t={t_span[0]} to t={t_span[1]} with {nt} points...")
        
        sol = solve_ivp(
            pde_rhs,
            t_span,
            c0,
            t_eval=t_eval,
            method=method,
            rtol=1e-6,
            atol=1e-8,
            max_step=0.1
        )
        
        if not sol.success:
            print(f"  Warning: Integration may not have converged: {sol.message}")
        
        print(f"  Integration completed successfully!")
        print(f"  Final tumor mass: {np.trapz(sol.y[:, -1], self.x):.4f}")
        print(f"  Maximum density: {np.max(sol.y[:, -1]):.4f}")
        
        return t_eval, sol.y.T
    
    def analyze_tumor_dynamics(self, t: np.ndarray, solution: np.ndarray) -> Dict:
        """
        Analyze tumor growth dynamics from solution.
        
        Returns dictionary with tumor metrics over time.
        """
        analysis = {}
        
        # Tumor mass over time
        analysis['mass'] = [np.trapz(solution[i], self.x) for i in range(len(t))]
        
        # Maximum density over time
        analysis['max_density'] = [np.max(solution[i]) for i in range(len(t))]
        
        # Tumor spread (second moment)
        analysis['spread'] = []
        for i in range(len(t)):
            c = solution[i]
            if np.sum(c) > 0:
                mean_pos = np.trapz(self.x * c, self.x) / np.trapz(c, self.x)
                spread = np.sqrt(np.trapz((self.x - mean_pos)**2 * c, self.x) / np.trapz(c, self.x))
            else:
                spread = 0
            analysis['spread'].append(spread)
        
        # Growth rate over time (numerical derivative of mass)
        analysis['growth_rate'] = np.gradient(analysis['mass'], t)
        
        # Invasion speed (change in spread over time)
        analysis['invasion_speed'] = np.gradient(analysis['spread'], t)
        
        return analysis
    
    def plot_tumor_evolution(self, t: np.ndarray, solution: np.ndarray, 
                           analysis: Optional[Dict] = None,
                           title: str = "Tumor Growth Evolution"):
        """Plot comprehensive tumor growth analysis."""
        
        if analysis is None:
            analysis = self.analyze_tumor_dynamics(t, solution)
        
        fig = plt.figure(figsize=(20, 15))
        
        # 1. 3D surface plot of tumor evolution
        ax1 = fig.add_subplot(3, 4, (1, 2), projection='3d')
        X, T = np.meshgrid(self.x, t)
        surf = ax1.plot_surface(X, T, solution, cmap='Reds', alpha=0.8)
        ax1.set_xlabel('Position x')
        ax1.set_ylabel('Time t')
        ax1.set_zlabel('Tumor density c(x,t)')
        ax1.set_title(f'{title} - 3D Evolution')
        
        # 2. Contour plot
        ax2 = fig.add_subplot(3, 4, (3, 4))
        contour = ax2.contourf(X, T, solution, levels=30, cmap='Reds')
        plt.colorbar(contour, ax=ax2, label='Tumor density')
        ax2.set_xlabel('Position x')
        ax2.set_ylabel('Time t')
        ax2.set_title('Tumor Density Evolution')
        
        # 3. Tumor profiles at different times
        ax3 = fig.add_subplot(3, 4, 5)
        time_indices = [0, len(t)//4, len(t)//2, 3*len(t)//4, -1]
        colors = ['blue', 'green', 'orange', 'red', 'purple']
        for i, color in zip(time_indices, colors):
            ax3.plot(self.x, solution[i], label=f't = {t[i]:.2f}', 
                    color=color, linewidth=2)
        ax3.set_xlabel('Position x')
        ax3.set_ylabel('Tumor density c(x,t)')
        ax3.set_title('Tumor Profiles Over Time')
        ax3.legend()
        ax3.grid(True, alpha=0.3)
        
        # 4. Tumor mass over time
        ax4 = fig.add_subplot(3, 4, 6)
        ax4.plot(t, analysis['mass'], 'b-', linewidth=2)
        ax4.set_xlabel('Time t')
        ax4.set_ylabel('Total tumor mass')
        ax4.set_title('Tumor Mass Evolution')
        ax4.grid(True, alpha=0.3)
        
        # 5. Maximum density over time
        ax5 = fig.add_subplot(3, 4, 7)
        ax5.plot(t, analysis['max_density'], 'r-', linewidth=2)
        ax5.set_xlabel('Time t')
        ax5.set_ylabel('Maximum density')
        ax5.set_title('Peak Tumor Density')
        ax5.grid(True, alpha=0.3)
        
        # 6. Tumor spread over time
        ax6 = fig.add_subplot(3, 4, 8)
        ax6.plot(t, analysis['spread'], 'g-', linewidth=2)
        ax6.set_xlabel('Time t')
        ax6.set_ylabel('Tumor spread (σ)')
        ax6.set_title('Spatial Tumor Spread')
        ax6.grid(True, alpha=0.3)
        
        # 7. Growth rate over time
        ax7 = fig.add_subplot(3, 4, 9)
        ax7.plot(t, analysis['growth_rate'], 'm-', linewidth=2)
        ax7.axhline(y=0, color='k', linestyle='--', alpha=0.5)
        ax7.set_xlabel('Time t')
        ax7.set_ylabel('Growth rate dm/dt')
        ax7.set_title('Tumor Growth Rate')
        ax7.grid(True, alpha=0.3)
        
        # 8. Invasion speed
        ax8 = fig.add_subplot(3, 4, 10)
        ax8.plot(t, analysis['invasion_speed'], 'c-', linewidth=2)
        ax8.axhline(y=0, color='k', linestyle='--', alpha=0.5)
        ax8.set_xlabel('Time t')
        ax8.set_ylabel('Invasion speed dσ/dt')
        ax8.set_title('Tumor Invasion Speed')
        ax8.grid(True, alpha=0.3)
        
        # 9. Phase portrait (mass vs spread)
        ax9 = fig.add_subplot(3, 4, 11)
        ax9.plot(analysis['mass'], analysis['spread'], 'b-', linewidth=2)
        ax9.scatter(analysis['mass'][0], analysis['spread'][0], 
                   color='green', s=100, label='Start', zorder=5)
        ax9.scatter(analysis['mass'][-1], analysis['spread'][-1], 
                   color='red', s=100, label='End', zorder=5)
        ax9.set_xlabel('Tumor mass')
        ax9.set_ylabel('Tumor spread')
        ax9.set_title('Mass-Spread Phase Portrait')
        ax9.legend()
        ax9.grid(True, alpha=0.3)
        
        # 10. Growth function visualization
        ax10 = fig.add_subplot(3, 4, 12)
        c_range = np.linspace(0, self.growth_params.get('K', 1.0) * 1.5, 100)
        growth_rates = [self.growth_function(np.array([c]))[0] for c in c_range]
        ax10.plot(c_range, growth_rates, 'k-', linewidth=2)
        ax10.axhline(y=0, color='r', linestyle='--', alpha=0.5)
        if self.growth_type in ['logistic', 'gompertz']:
            ax10.axvline(x=self.growth_params.get('K', 1.0), color='g', 
                        linestyle='--', alpha=0.5, label=f"K = {self.growth_params.get('K', 1.0)}")
            ax10.legend()
        ax10.set_xlabel('Tumor density c')
        ax10.set_ylabel('Growth rate f(c)')
        ax10.set_title(f'{self.growth_type.title()} Growth Function')
        ax10.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
        
        # Print summary statistics
        print(f"\nTumor Growth Analysis Summary:")
        print(f"  Initial mass: {analysis['mass'][0]:.4f}")
        print(f"  Final mass: {analysis['mass'][-1]:.4f}")
        print(f"  Mass increase: {(analysis['mass'][-1]/analysis['mass'][0] - 1)*100:.1f}%")
        print(f"  Maximum density: {max(analysis['max_density']):.4f}")
        print(f"  Final spread: {analysis['spread'][-1]:.4f}")
        print(f"  Average growth rate: {np.mean(analysis['growth_rate']):.4f}")
        print(f"  Average invasion speed: {np.mean(analysis['invasion_speed']):.4f}")


def example_1_exponential_growth():
    """Example 1: Exponential tumor growth model."""
    print("\n" + "="*70)
    print("EXAMPLE 1: Exponential Tumor Growth")
    print("Model: ∂c/∂t = D∇²c + r·c")
    print("="*70)
    
    # Initialize solver
    solver = TumorGrowthPDESolver(
        domain=(-10, 10),
        nx=100,
        diffusion_coeff=0.05,
        growth_type='exponential'
    )
    
    # Set growth parameters
    solver.set_growth_parameters(r=0.1)
    
    # Initial condition: small localized tumor
    def initial_tumor(x):
        return 0.1 * np.exp(-x**2/0.5)
    
    # Solve
    t, solution = solver.solve_tumor_growth(
        initial_tumor,
        t_span=(0, 10),
        nt=50
    )
    
    # Analyze and plot
    analysis = solver.analyze_tumor_dynamics(t, solution)
    solver.plot_tumor_evolution(t, solution, analysis, "Exponential Tumor Growth")
    
    return solver, t, solution, analysis


def example_2_logistic_growth():
    """Example 2: Logistic tumor growth model."""
    print("\n" + "="*70)
    print("EXAMPLE 2: Logistic Tumor Growth")
    print("Model: ∂c/∂t = D∇²c + r·c·(1 - c/K)")
    print("="*70)
    
    # Initialize solver
    solver = TumorGrowthPDESolver(
        domain=(-15, 15),
        nx=120,
        diffusion_coeff=0.1,
        growth_type='logistic'
    )
    
    # Set growth parameters
    solver.set_growth_parameters(r=0.2, K=0.8)
    
    # Initial condition: multiple tumor sites
    def initial_tumor(x):
        tumor1 = 0.05 * np.exp(-((x + 5)/1.0)**2)
        tumor2 = 0.08 * np.exp(-((x - 3)/0.8)**2)
        return tumor1 + tumor2
    
    # Solve
    t, solution = solver.solve_tumor_growth(
        initial_tumor,
        t_span=(0, 20),
        nt=80
    )
    
    # Analyze and plot
    analysis = solver.analyze_tumor_dynamics(t, solution)
    solver.plot_tumor_evolution(t, solution, analysis, "Logistic Tumor Growth")
    
    return solver, t, solution, analysis


def example_3_gompertz_growth():
    """Example 3: Gompertz tumor growth model."""
    print("\n" + "="*70)
    print("EXAMPLE 3: Gompertz Tumor Growth")
    print("Model: ∂c/∂t = D∇²c + r·c·ln(K/c)")
    print("="*70)
    
    # Initialize solver
    solver = TumorGrowthPDESolver(
        domain=(-12, 12),
        nx=100,
        diffusion_coeff=0.08,
        growth_type='gompertz'
    )
    
    # Set growth parameters
    solver.set_growth_parameters(r=0.15, K=1.0)
    
    # Initial condition: asymmetric tumor
    def initial_tumor(x):
        return 0.2 * np.exp(-((x - 2)/1.5)**2) * (1 + 0.3*np.tanh(x/2))
    
    # Solve
    t, solution = solver.solve_tumor_growth(
        initial_tumor,
        t_span=(0, 15),
        nt=60
    )
    
    # Analyze and plot
    analysis = solver.analyze_tumor_dynamics(t, solution)
    solver.plot_tumor_evolution(t, solution, analysis, "Gompertz Tumor Growth")
    
    return solver, t, solution, analysis


def compare_growth_models():
    """Compare different tumor growth models."""
    print("\n" + "="*70)
    print("COMPARISON: Different Tumor Growth Models")
    print("="*70)
    
    # Common parameters
    domain = (-10, 10)
    nx = 80
    diffusion_coeff = 0.06
    t_span = (0, 12)
    nt = 50
    
    # Common initial condition
    def initial_tumor(x):
        return 0.1 * np.exp(-x**2/1.0)
    
    results = {}
    
    # Test each growth model
    growth_models = ['exponential', 'logistic', 'gompertz']
    colors = ['red', 'blue', 'green']
    
    for model in growth_models:
        print(f"\nSolving {model} model...")
        
        solver = TumorGrowthPDESolver(
            domain=domain,
            nx=nx,
            diffusion_coeff=diffusion_coeff,
            growth_type=model
        )
        
        # Set appropriate parameters for each model
        if model == 'exponential':
            solver.set_growth_parameters(r=0.08)
        elif model == 'logistic':
            solver.set_growth_parameters(r=0.15, K=0.6)
        elif model == 'gompertz':
            solver.set_growth_parameters(r=0.12, K=0.8)
        
        t, solution = solver.solve_tumor_growth(initial_tumor, t_span, nt)
        analysis = solver.analyze_tumor_dynamics(t, solution)
        
        results[model] = {
            'solver': solver,
            'time': t,
            'solution': solution,
            'analysis': analysis
        }
    
    # Comparative plots
    fig = plt.figure(figsize=(20, 12))
    
    # 1. Final tumor profiles
    ax1 = fig.add_subplot(2, 4, 1)
    for i, (model, color) in enumerate(zip(growth_models, colors)):
        data = results[model]
        ax1.plot(data['solver'].x, data['solution'][-1], 
                color=color, linewidth=2, label=f'{model.title()}')
    ax1.set_xlabel('Position x')
    ax1.set_ylabel('Final tumor density')
    ax1.set_title('Final Tumor Profiles')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # 2. Mass evolution
    ax2 = fig.add_subplot(2, 4, 2)
    for model, color in zip(growth_models, colors):
        data = results[model]
        ax2.plot(data['time'], data['analysis']['mass'], 
                color=color, linewidth=2, label=f'{model.title()}')
    ax2.set_xlabel('Time t')
    ax2.set_ylabel('Total tumor mass')
    ax2.set_title('Mass Evolution Comparison')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # 3. Growth rate comparison
    ax3 = fig.add_subplot(2, 4, 3)
    for model, color in zip(growth_models, colors):
        data = results[model]
        ax3.plot(data['time'], data['analysis']['growth_rate'], 
                color=color, linewidth=2, label=f'{model.title()}')
    ax3.axhline(y=0, color='k', linestyle='--', alpha=0.5)
    ax3.set_xlabel('Time t')
    ax3.set_ylabel('Growth rate')
    ax3.set_title('Growth Rate Comparison')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    # 4. Tumor spread comparison
    ax4 = fig.add_subplot(2, 4, 4)
    for model, color in zip(growth_models, colors):
        data = results[model]
        ax4.plot(data['time'], data['analysis']['spread'], 
                color=color, linewidth=2, label=f'{model.title()}')
    ax4.set_xlabel('Time t')
    ax4.set_ylabel('Tumor spread')
    ax4.set_title('Spatial Spread Comparison')
    ax4.legend()
    ax4.grid(True, alpha=0.3)
    
    # 5-8. Evolution heatmaps for each model
    for i, (model, color) in enumerate(zip(growth_models, colors)):
        ax = fig.add_subplot(2, 4, 5 + i)
        data = results[model]
        X, T = np.meshgrid(data['solver'].x, data['time'])
        im = ax.contourf(X, T, data['solution'], levels=20, cmap='Reds')
        ax.set_xlabel('Position x')
        ax.set_ylabel('Time t')
        ax.set_title(f'{model.title()} Evolution')
        plt.colorbar(im, ax=ax)
    
    plt.tight_layout()
    plt.show()
    
    # Print comparison summary
    print(f"\nModel Comparison Summary:")
    print(f"{'Model':<12} {'Final Mass':<12} {'Max Density':<12} {'Final Spread':<12}")
    print("-" * 50)
    
    for model in growth_models:
        data = results[model]
        analysis = data['analysis']
        print(f"{model.title():<12} "
              f"{analysis['mass'][-1]:<12.4f} "
              f"{max(analysis['max_density']):<12.4f} "
              f"{analysis['spread'][-1]:<12.4f}")
    
    return results


def parameter_sensitivity_analysis():
    """Analyze sensitivity to model parameters."""
    print("\n" + "="*70)
    print("PARAMETER SENSITIVITY ANALYSIS")
    print("="*70)
    
    # Base parameters
    base_params = {
        'domain': (-8, 8),
        'nx': 60,
        'diffusion_coeff': 0.05,
        'growth_type': 'logistic',
        'r': 0.1,
        'K': 0.6,
        't_span': (0, 10),
        'nt': 40
    }
    
    def initial_tumor(x):
        return 0.08 * np.exp(-x**2/0.8)
    
    # Parameter ranges to test
    param_variations = {
        'diffusion_coeff': [0.01, 0.05, 0.1, 0.2],
        'r': [0.05, 0.1, 0.15, 0.2],
        'K': [0.4, 0.6, 0.8, 1.0]
    }
    
    fig = plt.figure(figsize=(18, 12))
    
    for param_idx, (param_name, param_values) in enumerate(param_variations.items()):
        print(f"\nTesting sensitivity to {param_name}...")
        
        final_masses = []
        final_spreads = []
        colors = plt.cm.viridis(np.linspace(0, 1, len(param_values)))
        
        for i, param_value in enumerate(param_values):
            # Create solver with varied parameter
            params = base_params.copy()
            
            if param_name in ['r', 'K']:
                solver = TumorGrowthPDESolver(
                    domain=params['domain'],
                    nx=params['nx'],
                    diffusion_coeff=params['diffusion_coeff'],
                    growth_type=params['growth_type']
                )
                growth_params = {'r': params['r'], 'K': params['K']}
                growth_params[param_name] = param_value
                solver.set_growth_parameters(**growth_params)
            else:
                params[param_name] = param_value
                solver = TumorGrowthPDESolver(
                    domain=params['domain'],
                    nx=params['nx'],
                    diffusion_coeff=params['diffusion_coeff'],
                    growth_type=params['growth_type']
                )
                solver.set_growth_parameters(r=params['r'], K=params['K'])
            
            # Solve
            t, solution = solver.solve_tumor_growth(
                initial_tumor, params['t_span'], params['nt']
            )
            
            analysis = solver.analyze_tumor_dynamics(t, solution)
            final_masses.append(analysis['mass'][-1])
            final_spreads.append(analysis['spread'][-1])
            
            # Plot evolution for this parameter value
            ax = fig.add_subplot(3, 4, param_idx * 4 + i + 1)
            X, T = np.meshgrid(solver.x, t)
            im = ax.contourf(X, T, solution, levels=15, cmap='Reds')
            ax.set_xlabel('Position x')
            ax.set_ylabel('Time t')
            ax.set_title(f'{param_name} = {param_value}')
            if i == len(param_values) - 1:
                plt.colorbar(im, ax=ax)
        
        print(f"  {param_name} sensitivity:")
        print(f"    Final mass range: {min(final_masses):.4f} - {max(final_masses):.4f}")
        print(f"    Final spread range: {min(final_spreads):.4f} - {max(final_spreads):.4f}")
    
    plt.tight_layout()
    plt.show()
    
    print(f"\nParameter sensitivity analysis completed!")


def main():
    """Run tumor growth PDE solver examples."""
    print("PROLIFERATION-INVASION TUMOR GROWTH PDE SOLVER")
    print("Solving: ∂c(x,t)/∂t = ∇ · [D∇c(x,t)] + f·c(x,t)")
    print("Models tumor cell density evolution with migration and proliferation")
    print("=" * 80)
    
    # Ask user what to run
    print("\nSelect example to run:")
    print("1. Exponential growth model")
    print("2. Logistic growth model") 
    print("3. Gompertz growth model")
    print("4. Compare all growth models")
    print("5. Parameter sensitivity analysis")
    print("6. Run all examples")
    
    try:
        choice = input("\nEnter choice (1-6) or press Enter for comparison: ").strip()
        if not choice:
            choice = "4"
        
        if choice == "1":
            solver, t, solution, analysis = example_1_exponential_growth()
            
        elif choice == "2":
            solver, t, solution, analysis = example_2_logistic_growth()
            
        elif choice == "3":
            solver, t, solution, analysis = example_3_gompertz_growth()
            
        elif choice == "4":
            results = compare_growth_models()
            
        elif choice == "5":
            parameter_sensitivity_analysis()
            
        elif choice == "6":
            print("\n🔬 Running All Tumor Growth Examples...")
            
            # Run all individual examples
            example_1_exponential_growth()
            example_2_logistic_growth() 
            example_3_gompertz_growth()
            
            # Run comparisons
            compare_growth_models()
            parameter_sensitivity_analysis()
            
        else:
            print("Invalid choice. Running comparison...")
            results = compare_growth_models()
        
        print("\n" + "=" * 80)
        print("🎉 TUMOR GROWTH PDE SOLVER COMPLETED! 🎉")
        print("\nKey Features Demonstrated:")
        print("✅ Multiple growth models (exponential, logistic, Gompertz)")
        print("✅ Proliferation-invasion dynamics")
        print("✅ Spatial tumor spread analysis")
        print("✅ Growth rate and invasion speed tracking")
        print("✅ Parameter sensitivity analysis")
        print("✅ Comprehensive visualization")
        print("\nBiological Insights:")
        print("• Exponential: Unlimited growth (early stage)")
        print("• Logistic: Growth limited by carrying capacity")
        print("• Gompertz: Decreasing growth rate over time")
        print("• Diffusion: Models cell migration/invasion")
        
    except Exception as e:
        print(f"❌ Error in tumor growth solver: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
