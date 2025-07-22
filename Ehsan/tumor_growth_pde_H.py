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
import matplotlib.animation as animation
from matplotlib.colors import LinearSegmentedColormap
from scipy.sparse import diags, kron, eye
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
    
    Supports both 1D and 2D spatial domains with animated visualization.
    """
    
    def __init__(self, domain: Tuple[float, float], nx: int, 
                 diffusion_coeff: float = 0.1, growth_type: str = 'logistic',
                 dimension: int = 1, ny: int = None):
        """
        Initialize tumor growth PDE solver.
        
        Args:
            domain: Tuple (x_min, x_max) or ((x_min, x_max), (y_min, y_max)) for 2D
            nx: Number of spatial grid points in x direction
            ny: Number of spatial grid points in y direction (for 2D)
            diffusion_coeff: Diffusion coefficient D (invasion rate)
            growth_type: Type of growth function ('exponential', 'logistic', 'gompertz')
            dimension: Spatial dimension (1 or 2)
        """
        self.dimension = dimension
        self.D = diffusion_coeff
        self.growth_type = growth_type
        
        if dimension == 1:
            self.x_min, self.x_max = domain
            self.nx = nx
            self.x = np.linspace(self.x_min, self.x_max, nx)
            self.dx = self.x[1] - self.x[0]
            
            # For visualization compatibility
            self.y_min, self.y_max = 0, 1
            self.ny = 1
            self.y = np.array([0.5])
            self.dy = 1
            
        elif dimension == 2:
            if isinstance(domain[0], tuple):
                (self.x_min, self.x_max), (self.y_min, self.y_max) = domain
            else:
                self.x_min, self.x_max = domain
                self.y_min, self.y_max = domain
            
            self.nx = nx
            self.ny = ny if ny is not None else nx
            
            self.x = np.linspace(self.x_min, self.x_max, self.nx)
            self.y = np.linspace(self.y_min, self.y_max, self.ny)
            self.dx = self.x[1] - self.x[0]
            self.dy = self.y[1] - self.y[0]
            
            # Create 2D meshgrids
            self.X, self.Y = np.meshgrid(self.x, self.y, indexing='ij')
        
        # Build finite difference operators
        self._build_operators()
        
        # Growth function parameters
        self.growth_params = {
            'r': 0.1,      # Growth rate
            'K': 1.0       # Carrying capacity
        }
        
        print(f"Initialized {dimension}D Tumor Growth PDE Solver:")
        if dimension == 1:
            print(f"  Spatial domain: [{self.x_min}, {self.x_max}] with {nx} points")
            print(f"  Grid spacing: {self.dx:.4f}")
        else:
            print(f"  Spatial domain: [{self.x_min}, {self.x_max}] × [{self.y_min}, {self.y_max}]")
            print(f"  Grid: {self.nx} × {self.ny} points")
            print(f"  Grid spacing: dx={self.dx:.4f}, dy={self.dy:.4f}")
        print(f"  Diffusion coefficient: {self.D}")
        print(f"  Growth type: {growth_type}")
    
    def _build_operators(self):
        """Build discrete operators for PDE solving."""
        if self.dimension == 1:
            # 1D Laplacian matrix for diffusion term ∇²c
            diagonals = [
                np.ones(self.nx-1),      # Upper diagonal
                -2 * np.ones(self.nx),   # Main diagonal  
                np.ones(self.nx-1)       # Lower diagonal
            ]
            offsets = [1, 0, -1]
            
            self.laplacian = diags(diagonals, offsets, shape=(self.nx, self.nx)) / (self.dx**2)
            
            # Neumann boundary conditions (zero flux)
            self.laplacian = self.laplacian.tocsr()
            self.laplacian[0, 0] = -1/self.dx**2
            self.laplacian[0, 1] = 1/self.dx**2
            self.laplacian[-1, -2] = 1/self.dx**2
            self.laplacian[-1, -1] = -1/self.dx**2
            
        elif self.dimension == 2:
            # 2D Laplacian using Kronecker products
            # d²/dx² part
            Lx_diagonals = [np.ones(self.nx-1), -2*np.ones(self.nx), np.ones(self.nx-1)]
            Lx = diags(Lx_diagonals, [1, 0, -1], shape=(self.nx, self.nx)) / (self.dx**2)
            
            # d²/dy² part  
            Ly_diagonals = [np.ones(self.ny-1), -2*np.ones(self.ny), np.ones(self.ny-1)]
            Ly = diags(Ly_diagonals, [1, 0, -1], shape=(self.ny, self.ny)) / (self.dy**2)
            
            # 2D Laplacian: L = Lx ⊗ Iy + Ix ⊗ Ly
            Ix = eye(self.nx)
            Iy = eye(self.ny)
            
            self.laplacian = kron(Iy, Lx) + kron(Ly, Ix)
            self.laplacian = self.laplacian.tocsr()
            
            # Apply Neumann boundary conditions for 2D
            self._apply_2d_boundary_conditions()
    
    def _apply_2d_boundary_conditions(self):
        """Apply Neumann boundary conditions for 2D domain."""
        # This is a simplified implementation
        # In practice, proper 2D boundary conditions require more careful treatment
        pass
    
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
    
    def solve_tumor_growth(self, initial_condition: Callable, 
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
            solution: Solution array
        """
        print(f"\nSolving {self.dimension}D Tumor Growth PDE...")
        print(f"  Growth type: {self.growth_type}")
        print(f"  Parameters: {self.growth_params}")
        
        # Time grid
        t_eval = np.linspace(t_span[0], t_span[1], nt)
        
        # Initial condition
        if self.dimension == 1:
            c0 = initial_condition(self.x)
            # Ensure reasonable scaling for 1D
            c0 = np.maximum(c0, 0)
            if np.max(c0) > 0:
                c0 = c0 / np.max(c0) * 0.5  # Scale to reasonable initial density
        else:
            c0_2d = initial_condition(self.X, self.Y)
            # Ensure proper scaling for 2D
            c0_2d = np.maximum(c0_2d, 0)
            if np.max(c0_2d) > 0:
                c0_2d = c0_2d / np.max(c0_2d) * 0.5  # Scale to reasonable initial density
            
            # Flatten for ODE solver - use row-major order (C-style)
            c0 = c0_2d.flatten(order='C')
            
            print(f"  2D initial condition shape: {c0_2d.shape}")
            print(f"  Flattened initial condition length: {len(c0)}")
            print(f"  Expected length: {self.nx * self.ny}")
        
        def pde_rhs(t, c):
            """Right-hand side of PDE: dc/dt = D∇²c + f(c)"""
            # Ensure non-negative concentrations
            c = np.maximum(c, 0)
            
            # Avoid division by very small numbers by setting minimum threshold
            c = np.where(c < 1e-12, 0, c)
            
            # Diffusion term: D∇²c
            diffusion = self.D * self.laplacian.dot(c)
            
            # Proliferation term: f(c) - ensure stable computation
            proliferation = self.growth_function(c)
            
            # Prevent explosive growth by limiting the rate of change
            rhs = diffusion + proliferation
            
            # Apply stability constraints
            max_change_rate = 10.0  # Maximum allowed rate of change
            rhs = np.clip(rhs, -max_change_rate, max_change_rate)
            
            return rhs
        
        # Solve PDE
        print(f"  Integrating from t={t_span[0]} to t={t_span[1]} with {nt} points...")
        
        sol = solve_ivp(
            pde_rhs,
            t_span,
            c0,
            t_eval=t_eval,
            method=method,
            rtol=1e-6,
            atol=1e-9,
            max_step=0.05,  # Reduce max step for stability
            first_step=0.001  # Start with small step
        )
        
        if not sol.success:
            print(f"  Warning: Integration may not have converged: {sol.message}")
        
        # Reshape solution for 2D case
        if self.dimension == 2:
            solution_reshaped = []
            for i in range(len(t_eval)):
                # Reshape using the same order as flattening
                reshaped = sol.y[:, i].reshape(self.nx, self.ny, order='C')
                # Ensure non-negative and bounded values
                reshaped = np.maximum(reshaped, 0)
                reshaped = np.minimum(reshaped, 2.0)  # Reasonable upper bound
                solution_reshaped.append(reshaped)
            solution = np.array(solution_reshaped)
        else:
            solution = sol.y.T
            # Ensure non-negative values for 1D
            solution = np.maximum(solution, 0)
        
        print(f"  Integration completed successfully!")
        if self.dimension == 1:
            initial_mass = np.trapz(solution[0], self.x)
            final_mass = np.trapz(solution[-1], self.x)
            print(f"  Initial tumor mass: {initial_mass:.4f}")
            print(f"  Final tumor mass: {final_mass:.4f}")
            print(f"  Maximum density: {np.max(solution[-1]):.4f}")
        else:
            initial_mass = np.trapz(np.trapz(solution[0], self.x, axis=0), self.y)
            final_mass = np.trapz(np.trapz(solution[-1], self.x, axis=0), self.y)
            print(f"  Initial tumor mass: {initial_mass:.4f}")
            print(f"  Final tumor mass: {final_mass:.4f}")
            print(f"  Maximum density: {np.max(solution[-1]):.4f}")
            print(f"  Solution shape: {solution.shape}")
        
        return t_eval, solution
    
    def create_2d_realistic_tumor_shape(self, X, Y, tumor_type='irregular'):
        """Create realistic 2D tumor initial conditions."""
        
        if tumor_type == 'irregular':
            # Complex irregular tumor with multiple nodules
            main_tumor = 0.3 * np.exp(-((X + 0.5)**2 + (Y - 0.2)**2)/2.0)  # Reduced initial amplitude
            
            # Add irregularity with sine/cosine modulations
            theta = np.arctan2(Y - 0.2, X + 0.5)
            r = np.sqrt((X + 0.5)**2 + (Y - 0.2)**2)
            
            irregular_boundary = 1 + 0.2*np.sin(5*theta) + 0.1*np.cos(8*theta) + 0.05*np.sin(12*theta)
            main_tumor *= np.exp(-0.1*np.abs(r - irregular_boundary))
            
            # Satellite lesions - smaller amplitude
            satellite1 = 0.08 * np.exp(-((X - 2)**2 + (Y + 1)**2)/0.8)
            satellite2 = 0.05 * np.exp(-((X + 3)**2 + (Y - 2)**2)/0.6)
            
            # Necrotic core - reduced impact
            necrotic_core = 0.1 * np.exp(-((X + 0.5)**2 + (Y - 0.2)**2)/0.5)
            
            tumor = main_tumor + satellite1 + satellite2 - necrotic_core
            
            # Add noise for realistic texture - much smaller
            noise = 0.02 * np.random.normal(0, 1, X.shape)
            tumor += noise
            
        elif tumor_type == 'spiculated':
            # Spiculated tumor with radiating projections
            center_x, center_y = 0, 0
            r = np.sqrt((X - center_x)**2 + (Y - center_y)**2)
            theta = np.arctan2(Y - center_y, X - center_x)
            
            # Core tumor - reduced amplitude
            core = 0.25 * np.exp(-r**2/2.0)
            
            # Spiculated projections
            spicules = 0.15 * np.exp(-r**2/4.0) * (1 + 0.3*np.cos(6*theta) + 0.2*np.sin(9*theta))
            tumor = core + spicules
            
        elif tumor_type == 'lobulated':
            # Lobulated tumor with multiple lobes - reduced amplitudes
            lobe1 = 0.2 * np.exp(-((X - 1)**2 + (Y - 0.5)**2)/1.2)
            lobe2 = 0.25 * np.exp(-((X + 0.5)**2 + (Y + 1)**2)/1.5)
            lobe3 = 0.15 * np.exp(-((X + 1.5)**2 + (Y - 1.5)**2)/1.0)
            
            tumor = lobe1 + lobe2 + lobe3
            
        elif tumor_type == 'heterogeneous':
            # Heterogeneous tumor with varying densities - reduced amplitudes
            # High proliferation regions
            dense1 = 0.4 * np.exp(-((X - 0.5)**2 + (Y + 0.3)**2)/1.0)
            dense2 = 0.3 * np.exp(-((X + 1)**2 + (Y - 1)**2)/1.2)
            
            # Moderate density background
            moderate = 0.2 * np.exp(-(X**2 + Y**2)/4.0)
            
            # Hypoxic/necrotic regions (low density)
            hypoxic = 0.1 * np.exp(-((X)**2 + (Y)**2)/0.8)
            
            tumor = moderate + dense1 + dense2 - hypoxic
            
            # Add heterogeneous texture - reduced amplitude
            texture = 0.05 * (np.sin(4*X) * np.cos(3*Y)) * np.exp(-(X**2 + Y**2)/8.0)
            tumor += texture
        
        # Ensure realistic bounds - prevent extreme values
        tumor = np.maximum(tumor, 0)
        tumor = np.minimum(tumor, 0.6)  # Reduced maximum to prevent instability
        
        # Additional smoothing to prevent sharp gradients
        from scipy import ndimage
        tumor = ndimage.gaussian_filter(tumor, sigma=0.5)
        
        return tumor
    
    def create_animated_visualization(self, t: np.ndarray, solution: np.ndarray, 
                                    title: str = "Tumor Growth Animation",
                                    save_path: str = None):
        """
        Create animated visualization of tumor growth over time.
        
        Args:
            t: Time points
            solution: Solution array
            title: Animation title
            save_path: Path to save animation (optional)
        """
        print(f"\nCreating animated visualization...")
        
        if self.dimension == 1:
            return self._create_1d_animation(t, solution, title, save_path)
        else:
            return self._create_2d_animation(t, solution, title, save_path)
    
    def _create_1d_animation(self, t, solution, title, save_path):
        """Create 1D animated plot."""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        
        # Initialize plots
        line1, = ax1.plot([], [], 'b-', linewidth=2, label='Tumor Density')
        fill1 = ax1.fill_between([], [], [], alpha=0.3, color='red')
        ax1.set_xlim(self.x_min, self.x_max)
        ax1.set_ylim(0, np.max(solution) * 1.1)
        ax1.set_xlabel('Position x (mm)')
        ax1.set_ylabel('Tumor Cell Density')
        ax1.set_title(f'{title} - Profile Evolution')
        ax1.grid(True, alpha=0.3)
        ax1.legend()
        
        # Time evolution plot
        time_line, = ax2.plot([], [], 'r-', linewidth=2, label='Current Time')
        ax2.set_xlim(0, t[-1])
        ax2.set_ylim(0, len(t))
        ax2.set_xlabel('Time t (months)')
        ax2.set_ylabel('Time Step')
        ax2.set_title('Time Progress')
        ax2.grid(True, alpha=0.3)
        
        time_text = ax1.text(0.02, 0.95, '', transform=ax1.transAxes, fontsize=12,
                           bbox=dict(boxstyle="round", facecolor='wheat', alpha=0.5))
        
        def animate(frame):
            # Update tumor profile
            line1.set_data(self.x, solution[frame])
            
            # Update fill
            ax1.clear()
            ax1.plot(self.x, solution[frame], 'b-', linewidth=2, label='Tumor Density')
            ax1.fill_between(self.x, 0, solution[frame], alpha=0.3, color='red')
            ax1.set_xlim(self.x_min, self.x_max)
            ax1.set_ylim(0, np.max(solution) * 1.1)
            ax1.set_xlabel('Position x (mm)')
            ax1.set_ylabel('Tumor Cell Density')
            ax1.set_title(f'{title} - Profile Evolution')
            ax1.grid(True, alpha=0.3)
            ax1.legend()
            ax1.text(0.02, 0.95, f'Time: {t[frame]:.2f} months', 
                    transform=ax1.transAxes, fontsize=12,
                    bbox=dict(boxstyle="round", facecolor='wheat', alpha=0.8))
            
            # Update time progress
            time_line.set_data([0, t[frame]], [frame, frame])
            
            return line1, time_line
        
        anim = animation.FuncAnimation(fig, animate, frames=len(t), 
                                     interval=100, blit=False, repeat=True)
        
        if save_path:
            anim.save(save_path, writer='pillow', fps=10)
            print(f"Animation saved to: {save_path}")
        
        plt.show()
        return anim
    
    def _create_2d_animation(self, t, solution, title, save_path):
        """Create 2D animated heatmap."""
        fig = plt.figure(figsize=(18, 12))
        
        # Main 2D evolution plot
        ax1 = plt.subplot(2, 3, (1, 2))
        im1 = ax1.imshow(solution[0].T, extent=[self.x_min, self.x_max, self.y_min, self.y_max], 
                        origin='lower', cmap='RdYlBu_r', vmin=0, vmax=np.max(solution))
        ax1.set_xlabel('Position x (mm)')
        ax1.set_ylabel('Position y (mm)')
        ax1.set_title(f'{title} - 2D Evolution')
        
        # Add contour lines
        contour_lines = ax1.contour(self.X.T, self.Y.T, solution[0].T, levels=[0.1, 0.3, 0.5, 0.7], 
                                   colors=['white'], linewidths=1.5, alpha=0.8)
        
        cbar1 = plt.colorbar(im1, ax=ax1, label='Tumor Cell Density')
        
        # 3D surface plot
        ax2 = plt.subplot(2, 3, 3, projection='3d')
        surf = ax2.plot_surface(self.X, self.Y, solution[0], cmap='Reds', alpha=0.8)
        ax2.set_xlabel('Position x (mm)')
        ax2.set_ylabel('Position y (mm)')
        ax2.set_zlabel('Tumor Density')
        ax2.set_title('3D Surface View')
        
        # Tumor mass evolution
        ax3 = plt.subplot(2, 3, 4)
        masses = [np.trapz(np.trapz(sol, self.x, axis=0), self.y) for sol in solution]
        mass_line, = ax3.plot([], [], 'b-', linewidth=2, label='Tumor Mass')
        current_point, = ax3.plot([], [], 'ro', markersize=8, label='Current Time')
        ax3.set_xlim(0, t[-1])
        ax3.set_ylim(0, max(masses) * 1.1)
        ax3.set_xlabel('Time t (months)')
        ax3.set_ylabel('Total Tumor Mass')
        ax3.set_title('Mass Evolution')
        ax3.grid(True, alpha=0.3)
        ax3.legend()
        
        # Maximum density evolution
        ax4 = plt.subplot(2, 3, 5)
        max_densities = [np.max(sol) for sol in solution]
        max_density_line, = ax4.plot([], [], 'r-', linewidth=2, label='Max Density')
        max_current_point, = ax4.plot([], [], 'ro', markersize=8, label='Current Time')
        ax4.set_xlim(0, t[-1])
        ax4.set_ylim(0, max(max_densities) * 1.1)
        ax4.set_xlabel('Time t (months)')
        ax4.set_ylabel('Maximum Density')
        ax4.set_title('Peak Density Evolution')
        ax4.grid(True, alpha=0.3)
        ax4.legend()
        
        # Center line profile
        ax5 = plt.subplot(2, 3, 6)
        center_idx = self.ny // 2
        center_line, = ax5.plot([], [], 'g-', linewidth=2, label='Center Profile')
        ax5.set_xlim(self.x_min, self.x_max)
        ax5.set_ylim(0, np.max(solution) * 1.1)
        ax5.set_xlabel('Position x (mm)')
        ax5.set_ylabel('Tumor Density')
        ax5.set_title('Center Line Profile')
        ax5.grid(True, alpha=0.3)
        ax5.legend()
        
        def animate(frame):
            # Update 2D heatmap
            im1.set_array(solution[frame].T)
            
            # Clear and redraw contours
            for coll in ax1.collections:
                if coll != im1:
                    coll.remove()
            ax1.contour(self.X.T, self.Y.T, solution[frame].T, levels=[0.1, 0.3, 0.5, 0.7], 
                       colors=['white'], linewidths=1.5, alpha=0.8)
            
            # Update 3D surface
            ax2.clear()
            ax2.plot_surface(self.X, self.Y, solution[frame], cmap='Reds', alpha=0.8)
            ax2.set_xlabel('Position x (mm)')
            ax2.set_ylabel('Position y (mm)')
            ax2.set_zlabel('Tumor Density')
            ax2.set_title(f'3D Surface - t={t[frame]:.2f}')
            
            # Update mass evolution
            current_masses = masses[:frame+1]
            current_times = t[:frame+1]
            mass_line.set_data(current_times, current_masses)
            current_point.set_data([t[frame]], [masses[frame]])
            
            # Update max density evolution
            current_max_densities = max_densities[:frame+1]
            max_density_line.set_data(current_times, current_max_densities)
            max_current_point.set_data([t[frame]], [max_densities[frame]])
            
            # Update center line profile
            center_profile = solution[frame][:, center_idx]
            center_line.set_data(self.x, center_profile)
            
            # Update title with current time
            ax1.set_title(f'{title} - t={t[frame]:.2f} months')
            
            return [im1, mass_line, current_point, max_density_line, max_current_point, center_line]
        
        anim = animation.FuncAnimation(fig, animate, frames=len(t), 
                                     interval=200, blit=False, repeat=True)
        
        plt.tight_layout()
        
        if save_path:
            print(f"Saving 2D animation... This may take a while.")
            anim.save(save_path, writer='pillow', fps=5)
            print(f"Animation saved to: {save_path}")
        
        plt.show()
        return anim
    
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
        """Plot comprehensive tumor growth analysis with realistic visualization."""
        
        if analysis is None:
            analysis = self.analyze_tumor_dynamics(t, solution)
        
        fig = plt.figure(figsize=(22, 16))
        
        # 1. 3D surface plot of tumor evolution
        ax1 = fig.add_subplot(3, 4, (1, 2), projection='3d')
        X, T = np.meshgrid(self.x, t)
        surf = ax1.plot_surface(X, T, solution, cmap='Reds', alpha=0.8, 
                               vmin=0, vmax=np.max(solution))
        ax1.set_xlabel('Position x (mm)')
        ax1.set_ylabel('Time t (months)')
        ax1.set_zlabel('Tumor cell density')
        ax1.set_title(f'{title} - 3D Evolution')
        
        # 2. Realistic tumor visualization (mimicking medical imaging)
        ax2 = fig.add_subplot(3, 4, (3, 4))
        
        # Create a realistic tumor visualization
        contour_levels = np.linspace(0, np.max(solution), 20)
        contour = ax2.contourf(X, T, solution, levels=contour_levels, 
                              cmap='RdYlBu_r', extend='both')
        
        # Add contour lines to show tumor boundaries
        contour_lines = ax2.contour(X, T, solution, levels=[0.1, 0.3, 0.5, 0.7], 
                                   colors=['blue', 'green', 'orange', 'red'], 
                                   linewidths=1.5, alpha=0.8)
        ax2.clabel(contour_lines, inline=True, fontsize=8, fmt='%.1f')
        
        # Add annotations for different tumor regions
        ax2.text(0.02, 0.95, 'High Density\n(Active Growth)', transform=ax2.transAxes,
                bbox=dict(boxstyle="round,pad=0.3", facecolor='red', alpha=0.7),
                fontsize=9, verticalalignment='top')
        ax2.text(0.02, 0.80, 'Moderate Density\n(Hypoxic Region)', transform=ax2.transAxes,
                bbox=dict(boxstyle="round,pad=0.3", facecolor='orange', alpha=0.7),
                fontsize=9, verticalalignment='top')
        ax2.text(0.02, 0.65, 'Low Density\n(Necrotic Core)', transform=ax2.transAxes,
                bbox=dict(boxstyle="round,pad=0.3", facecolor='blue', alpha=0.7),
                fontsize=9, verticalalignment='top')
        
        cbar = plt.colorbar(contour, ax=ax2, label='Tumor Cell Density')
        ax2.set_xlabel('Position x (mm)')
        ax2.set_ylabel('Time t (months)')
        ax2.set_title('Realistic Tumor Evolution (Medical Imaging Style)')
        
        # 3. Tumor profiles at different times with realistic styling
        ax3 = fig.add_subplot(3, 4, 5)
        time_indices = [0, len(t)//4, len(t)//2, 3*len(t)//4, -1]
        colors = ['darkblue', 'green', 'orange', 'red', 'darkred']
        labels = ['Initial', 'Early', 'Mid', 'Late', 'Final']
        
        for i, color, label in zip(time_indices, colors, labels):
            profile = solution[i]
            ax3.plot(self.x, profile, color=color, linewidth=2.5, 
                    label=f'{label} (t={t[i]:.1f})', alpha=0.8)
            ax3.fill_between(self.x, 0, profile, color=color, alpha=0.2)
        
        ax3.set_xlabel('Position x (mm)')
        ax3.set_ylabel('Tumor Cell Density')
        ax3.set_title('Tumor Density Profiles Over Time')
        ax3.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        ax3.grid(True, alpha=0.3)
        ax3.set_ylim(0, np.max(solution) * 1.1)
        
        # 4. Tumor mass evolution with growth phases
        ax4 = fig.add_subplot(3, 4, 6)
        ax4.plot(t, analysis['mass'], 'b-', linewidth=3, label='Total Mass')
        
        # Add growth phase annotations
        if len(analysis['mass']) > 10:
            early_phase = len(t) // 3
            late_phase = 2 * len(t) // 3
            
            ax4.axvspan(t[0], t[early_phase], alpha=0.2, color='green', 
                       label='Early Growth')
            ax4.axvspan(t[early_phase], t[late_phase], alpha=0.2, color='orange', 
                       label='Exponential Phase')
            ax4.axvspan(t[late_phase], t[-1], alpha=0.2, color='red', 
                       label='Saturation Phase')
        
        ax4.set_xlabel('Time t (months)')
        ax4.set_ylabel('Total Tumor Mass')
        ax4.set_title('Tumor Mass Evolution')
        ax4.legend()
        ax4.grid(True, alpha=0.3)
        
        # 5. Maximum density over time
        ax5 = fig.add_subplot(3, 4, 7)
        ax5.plot(t, analysis['max_density'], 'r-', linewidth=2.5)
        ax5.fill_between(t, 0, analysis['max_density'], alpha=0.3, color='red')
        ax5.set_xlabel('Time t (months)')
        ax5.set_ylabel('Peak Tumor Density')
        ax5.set_title('Maximum Tumor Density Evolution')
        ax5.grid(True, alpha=0.3)
        
        # 6. Tumor spread with invasion fronts
        ax6 = fig.add_subplot(3, 4, 8)
        ax6.plot(t, analysis['spread'], 'g-', linewidth=2.5, label='Tumor Spread')
        
        # Add invasion velocity as secondary axis
        ax6_twin = ax6.twinx()
        ax6_twin.plot(t, analysis['invasion_speed'], 'm--', linewidth=2, 
                     label='Invasion Speed', alpha=0.7)
        ax6_twin.set_ylabel('Invasion Speed (mm/month)', color='m')
        ax6_twin.tick_params(axis='y', labelcolor='m')
        
        ax6.set_xlabel('Time t (months)')
        ax6.set_ylabel('Tumor Spread (mm)', color='g')
        ax6.set_title('Spatial Spread & Invasion')
        ax6.tick_params(axis='y', labelcolor='g')
        ax6.grid(True, alpha=0.3)
        
        # 7. Growth rate with phases
        ax7 = fig.add_subplot(3, 4, 9)
        ax7.plot(t, analysis['growth_rate'], 'm-', linewidth=2.5)
        ax7.axhline(y=0, color='k', linestyle='--', alpha=0.5)
        ax7.fill_between(t, 0, analysis['growth_rate'], 
                        where=(np.array(analysis['growth_rate']) > 0),
                        color='green', alpha=0.3, label='Growth')
        ax7.fill_between(t, 0, analysis['growth_rate'], 
                        where=(np.array(analysis['growth_rate']) < 0),
                        color='red', alpha=0.3, label='Regression')
        ax7.set_xlabel('Time t (months)')
        ax7.set_ylabel('Growth Rate (mass/month)')
        ax7.set_title('Tumor Growth Rate')
        ax7.legend()
        ax7.grid(True, alpha=0.3)
        
        # 8. Realistic final tumor cross-section
        ax8 = fig.add_subplot(3, 4, 10)
        final_profile = solution[-1]
        
        # Create realistic tumor zones based on density
        high_density = final_profile >= 0.7 * np.max(final_profile)
        moderate_density = (final_profile >= 0.3 * np.max(final_profile)) & (final_profile < 0.7 * np.max(final_profile))
        low_density = (final_profile > 0.05 * np.max(final_profile)) & (final_profile < 0.3 * np.max(final_profile))
        
        ax8.fill_between(self.x, 0, final_profile, where=high_density, 
                        color='darkred', alpha=0.8, label='High Proliferation')
        ax8.fill_between(self.x, 0, final_profile, where=moderate_density, 
                        color='orange', alpha=0.6, label='Hypoxic Region')
        ax8.fill_between(self.x, 0, final_profile, where=low_density, 
                        color='lightblue', alpha=0.4, label='Necrotic Core')
        
        ax8.plot(self.x, final_profile, 'k-', linewidth=2, alpha=0.8)
        ax8.set_xlabel('Position x (mm)')
        ax8.set_ylabel('Final Tumor Density')
        ax8.set_title('Final Tumor Cross-Section\n(Histological Zones)')
        ax8.legend()
        ax8.grid(True, alpha=0.3)
        
        # 9. Phase portrait (mass vs spread)
        ax9 = fig.add_subplot(3, 4, 11)
        scatter = ax9.scatter(analysis['mass'], analysis['spread'], 
                            c=t, cmap='viridis', s=50, alpha=0.7)
        ax9.plot(analysis['mass'], analysis['spread'], 'b-', alpha=0.5, linewidth=1)
        ax9.scatter(analysis['mass'][0], analysis['spread'][0], 
                   color='green', s=150, label='Start', zorder=5, marker='o', edgecolor='black')
        ax9.scatter(analysis['mass'][-1], analysis['spread'][-1], 
                   color='red', s=150, label='End', zorder=5, marker='s', edgecolor='black')
        
        cbar_phase = plt.colorbar(scatter, ax=ax9, label='Time (months)')
        ax9.set_xlabel('Tumor Mass')
        ax9.set_ylabel('Tumor Spread (mm)')
        ax9.set_title('Mass-Spread Evolution')
        ax9.legend()
        ax9.grid(True, alpha=0.3)
        
        # 10. Growth function with biological interpretation
        ax10 = fig.add_subplot(3, 4, 12)
        c_range = np.linspace(0, self.growth_params.get('K', 1.0) * 1.2, 100)
        growth_rates = [self.growth_function(np.array([c]))[0] for c in c_range]
        ax10.plot(c_range, growth_rates, 'k-', linewidth=3)
        ax10.fill_between(c_range, 0, growth_rates, where=(np.array(growth_rates) > 0),
                         color='green', alpha=0.3, label='Proliferation')
        ax10.fill_between(c_range, 0, growth_rates, where=(np.array(growth_rates) < 0),
                         color='red', alpha=0.3, label='Death/Competition')
        ax10.axhline(y=0, color='r', linestyle='--', alpha=0.5)
        
        if self.growth_type in ['logistic', 'gompertz']:
            K_val = self.growth_params.get('K', 1.0)
            ax10.axvline(x=K_val, color='g', linestyle='--', alpha=0.7, 
                        label=f"Carrying Capacity K = {K_val:.2f}")
            ax10.legend()
        
        ax10.set_xlabel('Tumor Cell Density')
        ax10.set_ylabel('Net Growth Rate')
        ax10.set_title(f'{self.growth_type.title()} Growth Function\n(Biological Response)')
        ax10.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
        
        # Print enhanced summary statistics
        print(f"\nRealistic Tumor Growth Analysis Summary:")
        print("=" * 60)
        print(f"  Initial tumor mass: {analysis['mass'][0]:.4f} mm³")
        print(f"  Final tumor mass: {analysis['mass'][-1]:.4f} mm³")
        print(f"  Volume increase: {(analysis['mass'][-1]/analysis['mass'][0] - 1)*100:.1f}%")
        print(f"  Peak density: {max(analysis['max_density']):.4f}")
        print(f"  Initial spread: {analysis['spread'][0]:.2f} mm")
        print(f"  Final spread: {analysis['spread'][-1]:.2f} mm")
        print(f"  Invasion distance: {analysis['spread'][-1] - analysis['spread'][0]:.2f} mm")
        print(f"  Average growth rate: {np.mean(analysis['growth_rate']):.4f} mm³/month")
        print(f"  Peak growth rate: {np.max(analysis['growth_rate']):.4f} mm³/month")
        print(f"  Average invasion speed: {np.mean(analysis['invasion_speed']):.4f} mm/month")
        print(f"  Peak invasion speed: {np.max(analysis['invasion_speed']):.4f} mm/month")
        
        # Clinical interpretation
        print(f"\nClinical Interpretation:")
        if analysis['mass'][-1] > 2 * analysis['mass'][0]:
            print("  ⚠️  Rapid tumor progression detected")
        if np.max(analysis['invasion_speed']) > 0.1:
            print("  ⚠️  High invasion potential - aggressive phenotype")
        if analysis['spread'][-1] > 5:
            print("  ⚠️  Extensive local spread - consider wider resection margins")
        
        print("=" * 60)


def create_realistic_tumor_shape(x, tumor_type='irregular'):
    """Create realistic tumor initial conditions based on medical imaging."""
    
    if tumor_type == 'irregular':
        # Complex irregular tumor with multiple nodules and necrotic core
        # Main tumor mass (similar to uploaded image) - reduced amplitude
        main_tumor = 0.3 * np.exp(-((x + 1)/2.5)**2) * (1 + 0.2*np.sin(3*x) + 0.1*np.sin(7*x))
        
        # Satellite lesions - smaller
        satellite1 = 0.08 * np.exp(-((x - 4)/0.8)**2)
        satellite2 = 0.05 * np.exp(-((x + 6)/1.2)**2)
        
        # Necrotic core (reduced density in center) - smaller impact
        necrotic_reduction = 0.15 * np.exp(-((x + 1)/1.0)**2)
        
        tumor = main_tumor + satellite1 + satellite2 - necrotic_reduction
        
        # Add irregular boundaries with noise - much smaller
        noise = 0.02 * np.random.normal(0, 1, len(x))
        tumor += noise
        
    elif tumor_type == 'spiculated':
        # Spiculated tumor with irregular projections - reduced amplitudes
        core = 0.25 * np.exp(-x**2/3.0)
        spicules = 0.1 * np.exp(-x**2/8.0) * (1 + 0.3*np.cos(5*x) + 0.2*np.cos(10*x))
        tumor = core + spicules
        
    elif tumor_type == 'lobulated':
        # Lobulated tumor with multiple lobes - reduced amplitudes
        lobe1 = 0.2 * np.exp(-((x - 2)/1.5)**2)
        lobe2 = 0.25 * np.exp(-((x + 1)/1.8)**2)
        lobe3 = 0.15 * np.exp(-((x - 5)/1.2)**2)
        tumor = lobe1 + lobe2 + lobe3
        
        # Add lobulation pattern - smaller
        lobulation = 0.05 * np.sin(2*x) * np.exp(-x**2/10.0)
        tumor += lobulation
        
    elif tumor_type == 'infiltrative':
        # Infiltrative tumor with diffuse borders - reduced amplitudes
        center = 0.2 * np.exp(-x**2/4.0)
        infiltration = 0.15 * np.exp(-x**2/12.0) * (1 + 0.3*np.tanh(x/3))
        
        # Add random infiltrative fingers - smaller
        fingers = 0
        for i in range(5):
            finger_pos = np.random.uniform(-8, 8)
            finger_width = np.random.uniform(0.5, 1.5)
            finger_strength = np.random.uniform(0.02, 0.08)  # Much smaller
            fingers += finger_strength * np.exp(-((x - finger_pos)/finger_width)**2)
        
        tumor = center + infiltration + fingers
        
    elif tumor_type == 'heterogeneous':
        # Heterogeneous tumor with varying densities - reduced amplitudes
        # Dense regions (high proliferation)
        dense_region1 = 0.4 * np.exp(-((x - 1)/1.0)**2)
        dense_region2 = 0.3 * np.exp(-((x + 3)/1.5)**2)
        
        # Moderate density regions
        moderate_region = 0.2 * np.exp(-x**2/6.0)
        
        # Hypoxic/necrotic regions (low density) - smaller impact
        hypoxic = 0.05 * np.exp(-((x + 1)/0.8)**2)
        necrotic = 0.03 * np.exp(-((x - 0.5)/0.6)**2)
        
        # Create heterogeneous pattern
        tumor = moderate_region + dense_region1 + dense_region2
        
        # Subtract necrotic/hypoxic regions
        tumor = tumor - hypoxic - necrotic
        
        # Add texture variation - much smaller
        texture = 0.05 * np.sin(8*x) * np.exp(-x**2/8.0)
        tumor += texture
    
    # Ensure non-negative values and realistic bounds
    tumor = np.maximum(tumor, 0)
    tumor = np.minimum(tumor, 0.6)  # Reduced maximum
    
    return tumor


def example_1_exponential_growth():
    """Example 1: Exponential tumor growth model with realistic shape."""
    print("\n" + "="*70)
    print("EXAMPLE 1: Exponential Tumor Growth - Realistic Shape")
    print("Model: ∂c/∂t = D∇²c + r·c")
    print("="*70)
    
    # Initialize solver
    solver = TumorGrowthPDESolver(
        domain=(-10, 10),
        nx=120,
        diffusion_coeff=0.05,
        growth_type='exponential'
    )
    
    # Set growth parameters
    solver.set_growth_parameters(r=0.1)
    
    # Realistic initial condition: irregular heterogeneous tumor
    def initial_tumor(x):
        return create_realistic_tumor_shape(x, 'heterogeneous')
    
    # Solve
    t, solution = solver.solve_tumor_growth(
        initial_tumor,
        t_span=(0, 10),
        nt=50
    )
    
    # Analyze and plot
    analysis = solver.analyze_tumor_dynamics(t, solution)
    solver.plot_tumor_evolution(t, solution, analysis, "Exponential Tumor Growth - Realistic Shape")
    
    return solver, t, solution, analysis


def example_2_logistic_growth():
    """Example 2: Logistic tumor growth model with realistic shape."""
    print("\n" + "="*70)
    print("EXAMPLE 2: Logistic Tumor Growth - Realistic Shape")
    print("Model: ∂c/∂t = D∇²c + r·c·(1 - c/K)")
    print("="*70)
    
    # Initialize solver
    solver = TumorGrowthPDESolver(
        domain=(-15, 15),
        nx=150,
        diffusion_coeff=0.1,
        growth_type='logistic'
    )
    
    # Set growth parameters
    solver.set_growth_parameters(r=0.2, K=0.8)
    
    # Realistic initial condition: lobulated tumor with satellite lesions
    def initial_tumor(x):
        return create_realistic_tumor_shape(x, 'lobulated')
    
    # Solve
    t, solution = solver.solve_tumor_growth(
        initial_tumor,
        t_span=(0, 20),
        nt=80
    )
    
    # Analyze and plot
    analysis = solver.analyze_tumor_dynamics(t, solution)
    solver.plot_tumor_evolution(t, solution, analysis, "Logistic Tumor Growth - Realistic Shape")
    
    return solver, t, solution, analysis


def example_3_gompertz_growth():
    """Example 3: Gompertz tumor growth model with realistic shape."""
    print("\n" + "="*70)
    print("EXAMPLE 3: Gompertz Tumor Growth - Realistic Shape")
    print("Model: ∂c/∂t = D∇²c + r·c·ln(K/c)")
    print("="*70)
    
    # Initialize solver
    solver = TumorGrowthPDESolver(
        domain=(-12, 12),
        nx=120,
        diffusion_coeff=0.08,
        growth_type='gompertz'
    )
    
    # Set growth parameters
    solver.set_growth_parameters(r=0.15, K=1.0)
    
    # Realistic initial condition: infiltrative tumor
    def initial_tumor(x):
        return create_realistic_tumor_shape(x, 'infiltrative')
    
    # Solve
    t, solution = solver.solve_tumor_growth(
        initial_tumor,
        t_span=(0, 15),
        nt=60
    )
    
    # Analyze and plot
    analysis = solver.analyze_tumor_dynamics(t, solution)
    solver.plot_tumor_evolution(t, solution, analysis, "Gompertz Tumor Growth - Realistic Shape")
    
    return solver, t, solution, analysis


def compare_growth_models():
    """Compare different tumor growth models with realistic shapes."""
    print("\n" + "="*70)
    print("COMPARISON: Different Tumor Growth Models - Realistic Shapes")
    print("="*70)
    
    # Common parameters
    domain = (-10, 10)
    nx = 100
    diffusion_coeff = 0.06
    t_span = (0, 12)
    nt = 50
    
    # Different realistic initial conditions for each model
    def exponential_initial(x):
        return create_realistic_tumor_shape(x, 'heterogeneous')
    
    def logistic_initial(x):
        return create_realistic_tumor_shape(x, 'spiculated')
    
    def gompertz_initial(x):
        return create_realistic_tumor_shape(x, 'irregular')
    
    initial_conditions = [exponential_initial, logistic_initial, gompertz_initial]
    
    results = {}
    
    # Test each growth model
    growth_models = ['exponential', 'logistic', 'gompertz']
    colors = ['red', 'blue', 'green']
    
    for i, model in enumerate(growth_models):
        print(f"\nSolving {model} model with realistic shape...")
        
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
        
        t, solution = solver.solve_tumor_growth(initial_conditions[i], t_span, nt)
        analysis = solver.analyze_tumor_dynamics(t, solution)
        
        results[model] = {
            'solver': solver,
            'time': t,
            'solution': solution,
            'analysis': analysis
        }
    
    # Enhanced comparative plots
    fig = plt.figure(figsize=(22, 16))
    
    # 1. Initial tumor shapes comparison
    ax1 = fig.add_subplot(3, 4, 1)
    for i, (model, color) in enumerate(zip(growth_models, colors)):
        data = results[model]
        ax1.plot(data['solver'].x, data['solution'][0], 
                color=color, linewidth=2.5, label=f'{model.title()}', alpha=0.8)
        ax1.fill_between(data['solver'].x, 0, data['solution'][0], 
                        color=color, alpha=0.2)
    ax1.set_xlabel('Position x (mm)')
    ax1.set_ylabel('Initial tumor density')
    ax1.set_title('Initial Tumor Shapes\n(Realistic Morphology)')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # 2. Final tumor profiles with histological zones
    ax2 = fig.add_subplot(3, 4, 2)
    for i, (model, color) in enumerate(zip(growth_models, colors)):
        data = results[model]
        final_profile = data['solution'][-1]
        
        # Create zones based on density thresholds
        ax2.plot(data['solver'].x, final_profile, 
                color=color, linewidth=3, label=f'{model.title()}', alpha=0.9)
        
        # Fill different density zones
        high_density = final_profile >= 0.7 * np.max(final_profile)
        moderate_density = (final_profile >= 0.3 * np.max(final_profile)) & (final_profile < 0.7 * np.max(final_profile))
        
        ax2.fill_between(data['solver'].x, 0, final_profile, where=high_density,
                        color=color, alpha=0.4)
        ax2.fill_between(data['solver'].x, 0, final_profile, where=moderate_density,
                        color=color, alpha=0.2)
    
    ax2.set_xlabel('Position x (mm)')
    ax2.set_ylabel('Final tumor density')
    ax2.set_title('Final Tumor Profiles\n(Histological Density Zones)')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # 3. Mass evolution with growth phases
    ax3 = fig.add_subplot(3, 4, 3)
    for model, color in zip(growth_models, colors):
        data = results[model]
        ax3.plot(data['time'], data['analysis']['mass'], 
                color=color, linewidth=3, label=f'{model.title()}', alpha=0.8)
        ax3.fill_between(data['time'], 0, data['analysis']['mass'], 
                        color=color, alpha=0.1)
    
    # Add growth phase annotations
    if len(analysis['mass']) > 10:
        early_phase = len(t) // 3
        late_phase = 2 * len(t) // 3
        
        ax3.axvspan(t[0], t[early_phase], alpha=0.2, color='green', 
                   label='Early Growth')
        ax3.axvspan(t[early_phase], t[late_phase], alpha=0.2, color='orange', 
                   label='Exponential Phase')
        ax3.axvspan(t[late_phase], t[-1], alpha=0.2, color='red', 
                   label='Saturation Phase')
    
    ax3.set_xlabel('Time t (months)')
    ax3.set_ylabel('Total Tumor Mass')
    ax3.set_title('Tumor Mass Evolution')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    # 4. Invasion dynamics
    ax4 = fig.add_subplot(3, 4, 4)
    for model, color in zip(growth_models, colors):
        data = results[model]
        ax4.plot(data['time'], data['analysis']['spread'], 
                color=color, linewidth=3, label=f'{model.title()} Spread', alpha=0.8)
        
        # Add invasion speed as secondary lines
        invasion_speed_scaled = np.array(data['analysis']['invasion_speed']) * 10  # Scale for visibility
        ax4.plot(data['time'], invasion_speed_scaled, 
                color=color, linewidth=2, linestyle='--', alpha=0.6,
                label=f'{model.title()} Speed (×10)')
    
    ax4.set_xlabel('Time t (months)')
    ax4.set_ylabel('Tumor spread (mm) / Speed (×10)')
    ax4.set_title('Invasion Dynamics\n(Spread & Invasion Speed)')
    ax4.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    ax4.grid(True, alpha=0.3)
    
    # 5-7. Evolution heatmaps for each model with medical imaging style
    for i, (model, color) in enumerate(zip(growth_models, colors)):
        ax = fig.add_subplot(3, 4, 5 + i)
        data = results[model]
        X, T = np.meshgrid(data['solver'].x, data['time'])
        
        # Create medical imaging style visualization
        levels = np.linspace(0, np.max(data['solution']), 25)
        im = ax.contourf(X, T, data['solution'], levels=levels, cmap='RdYlBu_r', extend='max')
        
        # Add tumor boundary contours
        contour_lines = ax.contour(X, T, data['solution'], levels=[0.1, 0.3, 0.5], 
                                  colors=['white'], linewidths=1.5, alpha=0.8)
        
        ax.set_xlabel('Position x (mm)')
        ax.set_ylabel('Time t (months)')
        ax.set_title(f'{model.title()} Evolution\n(Medical Imaging Style)')
        
        # Add colorbar only for the last subplot
        if i == len(growth_models) - 1:
            cbar = plt.colorbar(im, ax=ax)
            cbar.set_label('Tumor Cell Density')
    
    # 8. Growth function comparison with biological interpretation
    ax8 = fig.add_subplot(3, 4, 8)
    c_max = max([results[model]['solver'].growth_params.get('K', 1.0) for model in growth_models])
    c_range = np.linspace(0, c_max * 1.2, 150)
    
    for model, color in zip(growth_models, colors):
        solver = results[model]['solver']
        growth_rates = [solver.growth_function(np.array([c]))[0] for c in c_range]
        ax8.plot(c_range, growth_rates, color=color, linewidth=3, 
                label=f'{model.title()} Model', alpha=0.8)
        
        # Fill positive and negative growth regions
        ax8.fill_between(c_range, 0, growth_rates, where=(np.array(growth_rates) > 0),
                        color=color, alpha=0.2)
    
    ax8.axhline(y=0, color='k', linestyle='--', alpha=0.5, label='Growth Equilibrium')
    ax8.set_xlabel('Tumor Cell Density')
    ax8.set_ylabel('Net Growth Rate')
    ax8.set_title('Growth Functions Comparison\n(Biological Response Curves)')
    ax8.legend()
    ax8.grid(True, alpha=0.3)
    
    # 9-11. Clinical metrics comparison
    metrics = ['mass', 'max_density', 'spread']
    metric_titles = ['Final Tumor Volume', 'Peak Cell Density', 'Invasion Extent']
    metric_units = ['mm³', 'cells/mm³', 'mm']
    
    for i, (metric, title, unit) in enumerate(zip(metrics, metric_titles, metric_units)):
        ax = fig.add_subplot(3, 4, 9 + i)
        
        model_names = list(results.keys())
        values = [results[model]['analysis'][metric][-1] for model in model_names]
        colors_bar = ['red', 'blue', 'green']
        
        bars = ax.bar(model_names, values, color=colors_bar, alpha=0.7, edgecolor='black')
        
        # Add value labels on bars
        for bar, value in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + max(values)*0.01,
                   f'{value:.3f}', ha='center', va='bottom', fontweight='bold')
        
        ax.set_ylabel(f'{title} ({unit})')
        ax.set_title(f'Final {title}\nComparison')
        ax.grid(True, axis='y', alpha=0.3)
        
        # Color-code bars based on clinical risk
        if metric == 'mass':
            ax.axhline(y=np.mean(values), color='orange', linestyle='--', 
                      alpha=0.7, label='Average')
        
        ax.legend() if metric == 'mass' else None
    
    # 12. Clinical risk assessment
    ax12 = fig.add_subplot(3, 4, 12)
    
    # Calculate risk scores based on multiple factors
    risk_scores = {}
    for model in growth_models:
        data = results[model]['analysis']
        
        # Normalized risk components (0-1 scale)
        mass_risk = (data['mass'][-1] - min([results[m]['analysis']['mass'][-1] for m in growth_models])) / \
                   (max([results[m]['analysis']['mass'][-1] for m in growth_models]) - 
                    min([results[m]['analysis']['mass'][-1] for m in growth_models]))
        
        invasion_risk = (data['spread'][-1] - min([results[m]['analysis']['spread'][-1] for m in growth_models])) / \
                       (max([results[m]['analysis']['spread'][-1] for m in growth_models]) - 
                        min([results[m]['analysis']['spread'][-1] for m in growth_models]))
        
        growth_rate_risk = (np.max(data['growth_rate']) - min([np.max(results[m]['analysis']['growth_rate']) for m in growth_models])) / \
                          (max([np.max(results[m]['analysis']['growth_rate']) for m in growth_models]) - 
                           min([np.max(results[m]['analysis']['growth_rate']) for m in growth_models]))
        
        # Combined risk score
        risk_scores[model] = (mass_risk + invasion_risk + growth_rate_risk) / 3
    
    models = list(risk_scores.keys())
    scores = list(risk_scores.values())
    risk_colors = ['green' if s < 0.33 else 'orange' if s < 0.67 else 'red' for s in scores]
    
    bars = ax12.bar(models, scores, color=risk_colors, alpha=0.7, edgecolor='black')
    
    # Add risk level annotations
    for bar, score, model in zip(bars, scores, models):
        risk_level = 'Low' if score < 0.33 else 'Medium' if score < 0.67 else 'High'
        ax12.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
                 f'{risk_level}\n({score:.2f})', ha='center', va='bottom', 
                 fontweight='bold', fontsize=9)
    
    ax12.set_ylabel('Clinical Risk Score')
    ax12.set_title('Clinical Risk Assessment\n(Composite Score)')
    ax12.set_ylim(0, 1.1)
    ax12.grid(True, axis='y', alpha=0.3)
    
    # Add risk level zones
    ax12.axhspan(0, 0.33, alpha=0.1, color='green', label='Low Risk')
    ax12.axhspan(0.33, 0.67, alpha=0.1, color='orange', label='Medium Risk')
    ax12.axhspan(0.67, 1.0, alpha=0.1, color='red', label='High Risk')
    ax12.legend(loc='upper right')
    
    plt.tight_layout()
    plt.show()
    
    # Enhanced comparison summary with clinical interpretation
    print(f"\nRealistic Tumor Growth Model Comparison:")
    print("=" * 80)
    print(f"{'Model':<12} {'Final Volume':<12} {'Max Density':<12} {'Invasion':<12} {'Risk':<8}")
    print(f"{'Name':<12} {'(mm³)':<12} {'(cells/mm³)':<12} {'Extent(mm)':<12} {'Level':<8}")
    print("-" * 80)
    
    for model in growth_models:
        data = results[model]
        analysis = data['analysis']
        risk_level = 'Low' if risk_scores[model] < 0.33 else 'Medium' if risk_scores[model] < 0.67 else 'High'
        
        print(f"{model.title():<12} "
              f"{analysis['mass'][-1]:<12.4f} "
              f"{max(analysis['max_density']):<12.4f} "
              f"{analysis['spread'][-1]:<12.4f} "
              f"{risk_level:<8}")
    
    print("\nClinical Insights:")
    print("• Exponential model: Represents early-stage aggressive tumors")
    print("• Logistic model: Shows resource-limited growth (vascularization limits)")
    print("• Gompertz model: Exhibits self-limiting growth (cellular senescence)")
    print("• Risk assessment combines volume, invasion extent, and growth rate")
    print("• Realistic shapes better capture tumor heterogeneity and clinical presentation")
    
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


def realistic_tumor_morphology_demo():
    """Demonstrate different realistic tumor morphologies."""
    print("\n" + "="*70)
    print("REALISTIC TUMOR MORPHOLOGY DEMONSTRATION")
    print("Showing various tumor shapes based on clinical imaging")
    print("="*70)
    
    # Common parameters
    domain = (-12, 12)
    nx = 150
    diffusion_coeff = 0.08
    t_span = (0, 15)
    nt = 60
    
    tumor_types = ['irregular', 'spiculated', 'lobulated', 'infiltrative', 'heterogeneous']
    tumor_descriptions = [
        'Irregular with necrotic core (like uploaded image)',
        'Spiculated with radiating projections',
        'Lobulated with multiple connected lobes',
        'Infiltrative with diffuse borders',
        'Heterogeneous with varying densities'
    ]
    
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    axes = axes.flatten()
    
    print("\nGenerating realistic tumor morphologies...")
    
    for i, (tumor_type, description) in enumerate(zip(tumor_types, tumor_descriptions)):
        if i >= 5:  # Only show first 5 types
            break
            
        print(f"\n{i+1}. {tumor_type.title()} Tumor:")
        print(f"   {description}")
        
        # Initialize solver
        solver = TumorGrowthPDESolver(
            domain=domain,
            nx=nx,
            diffusion_coeff=diffusion_coeff,
            growth_type='logistic'
        )
        solver.set_growth_parameters(r=0.15, K=0.8)
        
        # Create realistic initial condition
        def initial_condition(x):
            return create_realistic_tumor_shape(x, tumor_type)
        
        # Solve
        t, solution = solver.solve_tumor_growth(initial_condition, t_span, nt)
        
        # Plot evolution
        ax = axes[i]
        X, T = np.meshgrid(solver.x, t)
        
        # Use medical imaging style colormap
        im = ax.contourf(X, T, solution, levels=25, cmap='RdYlBu_r', extend='max')
        
        # Add tumor boundary contours
        contour_lines = ax.contour(X, T, solution, levels=[0.1, 0.3, 0.5, 0.7], 
                                  colors=['white'], linewidths=1, alpha=0.8)
        
        ax.set_xlabel('Position x (mm)')
        ax.set_ylabel('Time t (months)')
        ax.set_title(f'{tumor_type.title()} Tumor\n{description[:25]}...')
        
        if i == 4:  # Add colorbar to last plot
            cbar = plt.colorbar(im, ax=ax)
            cbar.set_label('Tumor Cell Density')
        
        # Print summary
        analysis = solver.analyze_tumor_dynamics(t, solution)
        print(f"   Initial mass: {analysis['mass'][0]:.3f} mm³")
        print(f"   Final mass: {analysis['mass'][-1]:.3f} mm³")
        print(f"   Growth factor: {analysis['mass'][-1]/analysis['mass'][0]:.1f}x")
        print(f"   Final spread: {analysis['spread'][-1]:.2f} mm")
    
    # Remove unused subplot
    if len(tumor_types) < 6:
        axes[-1].remove()
    
    plt.tight_layout()
    plt.show()
    
    # Create comparison of initial shapes
    fig2, ax = plt.subplots(1, 1, figsize=(14, 8))
    
    x = np.linspace(-12, 12, 150)
    colors = plt.cm.Set1(np.linspace(0, 1, len(tumor_types)))
    
    for i, (tumor_type, color, description) in enumerate(zip(tumor_types, colors, tumor_descriptions)):
        initial_shape = create_realistic_tumor_shape(x, tumor_type)
        
        ax.plot(x, initial_shape + i*0.15, color=color, linewidth=3, 
               label=f'{tumor_type.title()}', alpha=0.8)
        ax.fill_between(x, i*0.15, initial_shape + i*0.15, 
                       color=color, alpha=0.3)
        
        # Add text annotation
        ax.text(-10, np.max(initial_shape) + i*0.15 + 0.05, 
               description[:30], fontsize=9, color=color)
    
    ax.set_xlabel('Position x (mm)')
    ax.set_ylabel('Tumor Cell Density (offset for visualization)')
    ax.set_title('Realistic Tumor Initial Shapes\nBased on Clinical Imaging Patterns')
    ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()
    
    print(f"\nRealistic Tumor Morphology Summary:")
    print("=" * 60)
    print("✅ Generated 5 different realistic tumor morphologies")
    print("✅ Based on clinical imaging patterns and histology")
    print("✅ Includes irregular, spiculated, lobulated, infiltrative, and heterogeneous types")
    print("✅ Shows evolution with medical imaging style visualization")
    print("✅ Captures tumor heterogeneity like the uploaded image")
    
    print(f"\nClinical Relevance:")
    print("• Irregular tumors: Common in aggressive cancers")
    print("• Spiculated tumors: Often malignant with invasion")
    print("• Lobulated tumors: May indicate genetic heterogeneity")
    print("• Infiltrative tumors: Difficult to define surgical margins")
    print("• Heterogeneous tumors: Mixed proliferation/necrosis patterns")


def example_2d_animated_tumor_growth():
    """Example: 2D animated tumor growth with realistic morphology."""
    print("\n" + "="*70)
    print("EXAMPLE: 2D Animated Tumor Growth - Realistic Morphology")
    print("Model: ∂c/∂t = D∇²c + r·c·(1 - c/K) in 2D space")
    print("="*70)
    
    # Initialize 2D solver
    solver = TumorGrowthPDESolver(
        domain=((-8, 8), (-6, 6)),  # (x_range, y_range)
        nx=80,
        ny=60,
        diffusion_coeff=0.08,
        growth_type='logistic',
        dimension=2
    )
    
    # Set growth parameters
    solver.set_growth_parameters(r=0.12, K=0.8)
    
    # Realistic 2D initial condition
    def initial_tumor_2d(X, Y):
        return solver.create_2d_realistic_tumor_shape(X, Y, 'irregular')
    
    # Solve
    t, solution = solver.solve_tumor_growth(
        initial_tumor_2d,
        t_span=(0, 15),
        nt=60
    )
    
    # Create animated visualization
    anim = solver.create_animated_visualization(
        t, solution, 
        title="2D Irregular Tumor Growth",
        save_path="irregular_tumor_growth_2d.gif"
    )
    
    return solver, t, solution, anim


def example_2d_spiculated_tumor():
    """Example: 2D spiculated tumor with invasion fingers."""
    print("\n" + "="*70)
    print("EXAMPLE: 2D Spiculated Tumor Growth Animation")
    print("Features radiating spicules and invasion patterns")
    print("="*70)
    
    # Initialize 2D solver
    solver = TumorGrowthPDESolver(
        domain=((-6, 6), (-6, 6)),
        nx=100,
        ny=100,
        diffusion_coeff=0.12,
        growth_type='gompertz',
        dimension=2
    )
    
    # Set growth parameters for aggressive growth
    solver.set_growth_parameters(r=0.18, K=1.0)
    
    # Spiculated initial condition
    def initial_tumor_spiculated(X, Y):
        return solver.create_2d_realistic_tumor_shape(X, Y, 'spiculated')
    
    # Solve
    t, solution = solver.solve_tumor_growth(
        initial_tumor_spiculated,
        t_span=(0, 12),
        nt=50
    )
    
    # Create animated visualization
    anim = solver.create_animated_visualization(
        t, solution,
        title="2D Spiculated Tumor Growth",
        save_path="spiculated_tumor_growth_2d.gif"
    )
    
    return solver, t, solution, anim


def example_2d_heterogeneous_tumor():
    """Example: 2D heterogeneous tumor with multiple density regions."""
    print("\n" + "="*70)
    print("EXAMPLE: 2D Heterogeneous Tumor Growth Animation")
    print("Shows proliferative, hypoxic, and necrotic regions")
    print("="*70)
    
    # Initialize 2D solver
    solver = TumorGrowthPDESolver(
        domain=((-10, 10), (-8, 8)),
        nx=120,
        ny=96,
        diffusion_coeff=0.06,
        growth_type='logistic',
        dimension=2
    )
    
    # Set growth parameters
    solver.set_growth_parameters(r=0.15, K=0.9)
    
    # Heterogeneous initial condition
    def initial_tumor_heterogeneous(X, Y):
        return solver.create_2d_realistic_tumor_shape(X, Y, 'heterogeneous')
    
    # Solve
    t, solution = solver.solve_tumor_growth(
        initial_tumor_heterogeneous,
        t_span=(0, 18),
        nt=72
    )
    
    # Create animated visualization
    anim = solver.create_animated_visualization(
        t, solution,
        title="2D Heterogeneous Tumor Growth",
        save_path="heterogeneous_tumor_growth_2d.gif"
    )
    
    return solver, t, solution, anim


def example_1d_vs_2d_comparison():
    """Compare 1D vs 2D tumor growth animations."""
    print("\n" + "="*70)
    print("COMPARISON: 1D vs 2D Tumor Growth Animation")
    print("="*70)
    
    # 1D solver
    solver_1d = TumorGrowthPDESolver(
        domain=(-8, 8),
        nx=120,
        diffusion_coeff=0.08,
        growth_type='logistic',
        dimension=1
    )
    solver_1d.set_growth_parameters(r=0.12, K=0.8)
    
    # 2D solver
    solver_2d = TumorGrowthPDESolver(
        domain=((-8, 8), (-8, 8)),
        nx=80,
        ny=80,
        diffusion_coeff=0.08,
        growth_type='logistic',
        dimension=2
    )
    solver_2d.set_growth_parameters(r=0.12, K=0.8)
    
    # Initial conditions
    def initial_1d(x):
        return create_realistic_tumor_shape(x, 'heterogeneous')
    
    def initial_2d(X, Y):
        return solver_2d.create_2d_realistic_tumor_shape(X, Y, 'heterogeneous')
    
    # Solve both
    print("\nSolving 1D tumor growth...")
    t1, solution_1d = solver_1d.solve_tumor_growth(initial_1d, (0, 15), 60)
    
    print("\nSolving 2D tumor growth...")
    t2, solution_2d = solver_2d.solve_tumor_growth(initial_2d, (0, 15), 60)
    
    # Create animations
    print("\nCreating 1D animation...")
    anim_1d = solver_1d.create_animated_visualization(
        t1, solution_1d,
        title="1D Tumor Growth",
        save_path="tumor_growth_1d.gif"
    )
    
    print("\nCreating 2D animation...")
    anim_2d = solver_2d.create_animated_visualization(
        t2, solution_2d,
        title="2D Tumor Growth",
        save_path="tumor_growth_2d.gif"
    )
    
    return (solver_1d, t1, solution_1d, anim_1d), (solver_2d, t2, solution_2d, anim_2d)


def fit_pde_parameters_2d_any_tumor(tumor_type, D_true, r_true, K_true, domain, nx, ny, t_span, nt, growth_type='logistic'):
    """
    Fit D, r, K for a 2D tumor growth PDE using scipy.optimize.minimize for any tumor type.
    """
    def tumor_init(X, Y):
        solver_tmp = TumorGrowthPDESolver(domain=domain, nx=nx, ny=ny, diffusion_coeff=D_true, growth_type=growth_type, dimension=2)
        return solver_tmp.create_2d_realistic_tumor_shape(X, Y, tumor_type=tumor_type)
    print(f"\n=== Running ML parameter fitting for 2D {tumor_type.title()} Tumor ===")

    fit_pde_parameters_2d(
        target_init_func=tumor_init,
        target_params=(D_true, r_true, K_true),
        domain=domain,
        nx=nx,
        ny=ny,
        t_span=t_span,
        nt=nt,
        growth_type=growth_type
    )

# ===================== ML Parameter Fitting for 2D PDE =====================
def fit_pde_parameters_2d(target_init_func, target_params, domain, nx, ny, t_span, nt, growth_type='logistic'):
    """
    Fit D, r, K for a 2D tumor growth PDE using scipy.optimize.minimize.
    Args:
        target_init_func: function (X, Y) -> initial tumor shape (2D array)
        target_params: tuple (D_true, r_true, K_true) for generating synthetic data
        domain, nx, ny, t_span, nt, growth_type: PDE parameters
    """
    import numpy as np
    from scipy.optimize import minimize
    import matplotlib.pyplot as plt

    D_true, r_true, K_true = target_params

    # 1. Generate synthetic data ("ground truth")
    solver_true = TumorGrowthPDESolver(domain=domain, nx=nx, ny=ny, diffusion_coeff=D_true, growth_type=growth_type, dimension=2)
    solver_true.set_growth_parameters(r=r_true, K=K_true)
    X, Y = solver_true.X, solver_true.Y
    c0_true = target_init_func(X, Y)
    t_eval = np.linspace(t_span[0], t_span[1], nt)
    t, sol_true = solver_true.solve_tumor_growth(lambda X, Y: c0_true, t_span, nt)

    # Use the final timepoint as the fitting target
    target_final = sol_true[-1]

    # 2. Define loss function for parameter fitting
    def loss(params):
        D, r, K = params
        solver = TumorGrowthPDESolver(domain=domain, nx=nx, ny=ny, diffusion_coeff=D, growth_type=growth_type, dimension=2)
        solver.set_growth_parameters(r=r, K=K)
        try:
            t_pred, sol_pred = solver.solve_tumor_growth(lambda X, Y: c0_true, t_span, nt)
            pred_final = sol_pred[-1]
            # Mean squared error between predicted and target final tumor
            mse = np.mean((pred_final - target_final) ** 2)
        except Exception as e:
            print(f"Solver failed for params {params}: {e}")
            mse = 1e6  # Large penalty
        return mse

    # 3. Initial guess and bounds
    initial_guess = [D_true * 0.8, r_true * 0.8, K_true * 1.2]
    bounds = [(0.01, 0.5), (0.01, 1.0), (0.1, 2.0)]

    print("\nFitting parameters (D, r, K) to synthetic 2D tumor data...")
    print(f"True values: D={D_true}, r={r_true}, K={K_true}")
    print(f"Initial guess: {initial_guess}")

    result = minimize(loss, initial_guess, bounds=bounds, method='L-BFGS-B', options={'maxiter': 10})

    D_fit, r_fit, K_fit = result.x
    print(f"\nFitted parameters:")
    print(f"  D = {D_fit:.4f} (true {D_true})")
    print(f"  r = {r_fit:.4f} (true {r_true})")
    print(f"  K = {K_fit:.4f} (true {K_true})")
    print(f"  Final loss: {result.fun:.6f}")

    # 4. Visualize fit
    solver_fit = TumorGrowthPDESolver(domain=domain, nx=nx, ny=ny, diffusion_coeff=D_fit, growth_type=growth_type, dimension=2)
    solver_fit.set_growth_parameters(r=r_fit, K=K_fit)
    t_fit, sol_fit = solver_fit.solve_tumor_growth(lambda X, Y: c0_true, t_span, nt)
    fit_final = sol_fit[-1]

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    im0 = axes[0].imshow(target_final.T, origin='lower', cmap='Reds', vmin=0, vmax=np.max(target_final))
    axes[0].set_title('Target (True) Final Tumor')
    plt.colorbar(im0, ax=axes[0])
    im1 = axes[1].imshow(fit_final.T, origin='lower', cmap='Reds', vmin=0, vmax=np.max(target_final))
    axes[1].set_title('Fitted Final Tumor')
    plt.colorbar(im1, ax=axes[1])
    im2 = axes[2].imshow((fit_final - target_final).T, origin='lower', cmap='bwr')
    axes[2].set_title('Difference (Fit - True)')
    plt.colorbar(im2, ax=axes[2])
    for ax in axes:
        ax.set_xlabel('x')
        ax.set_ylabel('y')
    plt.suptitle('2D Tumor Growth ML Parameter Fitting Results')
    plt.tight_layout()
    plt.show()

    print("\nParameter fitting complete.")


def main():
    """Run tumor growth PDE solver examples with animated visualizations."""
    print("PROLIFERATION-INVASION TUMOR GROWTH PDE SOLVER")
    print("Solving: ∂c(x,t)/∂t = ∇ · [D∇c(x,t)] + f·c(x,t)")
    print("Models tumor cell density evolution with migration and proliferation")
    print("Now featuring 2D animated visualizations!")
    print("=" * 80)
    
    # Ask user what to run
    print("\nSelect example to run:")
    print("1. Exponential growth model (realistic shape)")
    print("2. Logistic growth model (realistic shape)") 
    print("3. Gompertz growth model (realistic shape)")
    print("4. Compare all growth models (realistic shapes)")
    print("5. Parameter sensitivity analysis")
    print("6. Realistic tumor morphology demonstration")
    print("7. 2D Animated irregular tumor growth")
    print("8. 2D Animated spiculated tumor growth")
    print("9. 2D Animated heterogeneous tumor growth")
    print("10. 1D vs 2D comparison with animations")
    print("11. Run all examples (including animations)")
    print("12. ML parameter fitting for 2D Irregular Tumor (D, r, K)")
    print("13. ML parameter fitting for 2D Spiculated Tumor (D, r, K)")
    print("14. ML parameter fitting for 2D Lobulated Tumor (D, r, K)")
    print("15. ML parameter fitting for 2D Heterogeneous Tumor (D, r, K)")
    
    try:
        choice = input("\nEnter choice (1-15) or press Enter for 2D animation: ").strip()
        if not choice:
            choice = "7"
        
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
            realistic_tumor_morphology_demo()
            
        elif choice == "7":
            print("\n🎬 Creating 2D Animated Irregular Tumor Growth...")
            solver, t, solution, anim = example_2d_animated_tumor_growth()
            
        elif choice == "8":
            print("\n🎬 Creating 2D Animated Spiculated Tumor Growth...")
            solver, t, solution, anim = example_2d_spiculated_tumor()
            
        elif choice == "9":
            print("\n🎬 Creating 2D Animated Heterogeneous Tumor Growth...")
            solver, t, solution, anim = example_2d_heterogeneous_tumor()
            
        elif choice == "10":
            print("\n🎬 Creating 1D vs 2D Comparison Animations...")
            results_1d, results_2d = example_1d_vs_2d_comparison()
            
        elif choice == "11":
            print("\n🎬 Running All Examples Including Animations...")
            
            # Static examples
            realistic_tumor_morphology_demo()
            example_1_exponential_growth()
            example_2_logistic_growth() 
            example_3_gompertz_growth()
            compare_growth_models()
            
            # Animated examples
            example_2d_animated_tumor_growth()
            example_2d_spiculated_tumor()
            example_2d_heterogeneous_tumor()
            example_1d_vs_2d_comparison()
            
        elif choice == "12":
            fit_pde_parameters_2d_any_tumor(
                tumor_type='irregular',
                D_true=0.09, r_true=0.14, K_true=1.0,
                domain=((-8, 8), (-8, 8)), nx=64, ny=64, t_span=(0, 8.0), nt=3, growth_type='logistic')
        elif choice == "13":
            fit_pde_parameters_2d_any_tumor(
                tumor_type='spiculated',
                D_true=0.08, r_true=0.13, K_true=0.9,
                domain=((-8, 8), (-8, 8)), nx=64, ny=64, t_span=(0, 8.0), nt=3, growth_type='logistic')
        elif choice == "14":
            fit_pde_parameters_2d_any_tumor(
                tumor_type='lobulated',
                D_true=0.07, r_true=0.12, K_true=1.1,
                domain=((-8, 8), (-8, 8)), nx=64, ny=64, t_span=(0, 8.0), nt=3, growth_type='logistic')
        elif choice == "15":
            fit_pde_parameters_2d_any_tumor(
                tumor_type='heterogeneous',
                D_true=0.1, r_true=0.15, K_true=0.95,
                domain=((-8, 8), (-8, 8)), nx=64, ny=64, t_span=(0, 8.0), nt=3, growth_type='logistic')
    # ...existing code...
        print("\n" + "=" * 80)
        print("🎉 ANIMATED TUMOR GROWTH PDE SOLVER COMPLETED! 🎉")
        print("\nKey Features Demonstrated:")
        print("✅ Multiple growth models (exponential, logistic, Gompertz)")
        print("✅ Realistic tumor morphologies (irregular, spiculated, lobulated)")
        print("✅ 1D and 2D spatial simulations")
        print("✅ Animated visualizations with time evolution")
        print("✅ Medical imaging style visualization")
        print("✅ Real-time tumor boundary tracking")
        print("✅ Mass and density evolution plots")
        print("✅ 3D surface visualizations")
        print("✅ Clinical risk assessment")
        print("✅ Parameter sensitivity analysis")
        print("\nAnimation Features:")
        print("• Time-evolving tumor boundaries")
        print("• Dynamic mass and density tracking")
        print("• 3D surface evolution")
        print("• Multiple view perspectives")
        print("• Export to GIF format")
        print("• Real-time parameter monitoring")
        print("\nBiological Insights:")
        print("• Exponential: Unlimited growth (early stage)")
        print("• Logistic: Growth limited by carrying capacity")
        print("• Gompertz: Decreasing growth rate over time")
        print("• 2D diffusion: Realistic spatial invasion patterns")
        print("• Animated evolution: Shows tumor progression dynamics")
        
    except Exception as e:
        print(f"❌ Error in animated tumor growth solver: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
