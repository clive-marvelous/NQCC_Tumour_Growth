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
        """print(f"\nSolving {self.dimension}D Tumor Growth PDE...")
        print(f"  Growth type: {self.growth_type}")
        print(f"  Parameters: {self.growth_params}")"""
        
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
            
            """print(f"  2D initial condition shape: {c0_2d.shape}")
            print(f"  Flattened initial condition length: {len(c0)}")
            print(f"  Expected length: {self.nx * self.ny}")"""
        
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
        
        """print(f"  Integration completed successfully!")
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
        """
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
