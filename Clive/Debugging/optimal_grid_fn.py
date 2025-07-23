import math

# Automatically determine optimal 2D grid dimensions
def get_optimal_grid(n_points):
    """
    When simulating tumour growth over a 2D domain, you solve a PDE on a grid with nx × ny points.

    For example:
    With 8 qubits, 2^8 = 256 total points.
    get_optimal_grid(256) will return (16, 16) — a square grid.
    If you had 2^7 = 128, it would return (8, 16) — the next best rectangular grid.

    This ensures:
    1. PDE solvers work efficiently: Many solvers (e.g. finite difference, finite volume) assume rectangular grid structures.
    2. Visualizations are clean: A 16×16 tumour slice is intuitive to plot (vs. 1×256).
    3. Numerical stability is preserved: Very long or skinny grids can introduce directional bias in PDE discretisation.
    """
    sqrt_n = int(math.sqrt(n_points))
    
    # Find factors close to square
    for i in range(sqrt_n, 0, -1):
        if n_points % i == 0:
            nx, ny = i, n_points // i
            if nx <= ny:  # Prefer nx <= ny
                return nx, ny
    
    # Fallback (should not happen for powers of 2)
    return 1, n_points