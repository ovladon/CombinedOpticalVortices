# optimize_vortices.py

import numpy as np
from scipy.optimize import minimize
import psutil
import logging

# Set up logging
logging.basicConfig(filename='optimization.log', level=logging.INFO, format='%(asctime)s %(message)s')

def optimize_vortices(N, r_ring_start, r_ring_end, r_peripheral_start, r_max, P_total, alpha, l_bounds_range, computational_limit):
    """
    Optimize multiple optical vortices without enforcing them to be twins.
    
    Parameters:
    - N: Number of vortices
    - r_ring_start: Start radius of the inner ring
    - r_ring_end: End radius of the inner ring
    - r_peripheral_start: Start radius of the peripheral region
    - r_max: Maximum radial distance for calculations
    - P_total: Total power constraint
    - alpha: Beam width parameter
    - l_bounds_range: Tuple indicating (l_min, l_max) bounds for topological charges
    - computational_limit: Memory limit in GB
    
    Returns:
    - params_opt: Dictionary with optimized amplitudes, phases, and topological charges
    - objective_value: Optimized objective function value
    """
    # Evaluate computational resources
    available_memory = psutil.virtual_memory().available / (1024 ** 3)  # in GB
    if available_memory < computational_limit:
        logging.warning("Available memory ({:.2f} GB) is less than the computational limit ({:.2f} GB). Adjusting computations.".format(available_memory, computational_limit))
        # Adjust computations by reducing resolution
        num_r = 150
        num_theta = 150
    else:
        num_r = 300
        num_theta = 300

    # Constants and parameters
    r = np.linspace(0, r_max, num_r)
    theta = np.linspace(0, 2 * np.pi, num_theta)
    R, Theta = np.meshgrid(r, theta)

    # Define the electric field of a single vortex beam
    def E_single_vortex(r, theta, l, A, phi):
        # For l=0, set radial_component=1 for all r
        # For l!=0, set radial_component=r^|l| for r !=0, else 0
        if l == 0:
            radial_component = np.ones_like(r)
        else:
            radial_component = np.where((l != 0) & (r != 0), r ** abs(l), 0.0)
        return A * radial_component * np.exp(-alpha * r ** 2) * np.exp(1j * (int(l) * theta + phi))

    # Define the total electric field from N vortices
    def E_total(x):
        A_values = x[:N]
        phi_values = x[N:2*N]
        l_values = x[2*N:3*N]
        E_tot = np.zeros_like(R, dtype=complex)
        for n in range(N):
            l = int(round(l_values[n]))
            A = A_values[n]
            phi = phi_values[n]
            E = E_single_vortex(R, Theta, l, A, phi)
            E_tot += E
        return E_tot

    # Objective function to maximize central intensity and minimize ring and peripheral intensities
    def objective(x):
        E_tot = E_total(x)
        I_tot = np.abs(E_tot) ** 2

        # Central intensity (at r = 0)
        I_center = np.abs(np.sum(x[:N] * np.exp(1j * x[N:2*N]))) ** 2

        # Ring intensity
        ring_indices = np.where((r >= r_ring_start) & (r <= r_ring_end))[0]
        I_ring = np.mean(I_tot[:, ring_indices])

        # Peripheral intensity
        peripheral_indices = np.where((r >= r_peripheral_start) & (r <= r_max))[0]
        I_peripheral = np.mean(I_tot[:, peripheral_indices])

        # Objective function
        # We want to maximize I_center and minimize I_ring and I_peripheral
        # Negative sign because we minimize the objective function
        objective_value = -I_center / (I_ring + I_peripheral + 1e-12)  # Add small value to avoid division by zero
        return objective_value

    # Constraints and bounds
    def constraint_total_power(x):
        A_values = x[:N]
        total_power = np.sum(A_values ** 2)
        return P_total - total_power

    # Initial guesses
    A_init = np.ones(N) * np.sqrt(P_total / N)
    phi_init = np.random.uniform(0, 2 * np.pi, N)
    l_init = np.zeros(N)

    x0 = np.concatenate([A_init, phi_init, l_init])

    # Bounds for A (positive), phi (0 to 2*pi), l (integers between l_min and l_max)
    A_bounds = [(0, None)] * N
    phi_bounds = [(0, 2 * np.pi)] * N
    l_min, l_max = l_bounds_range
    l_bounds = [(l_min, l_max)] * N
    bounds = A_bounds + phi_bounds + l_bounds

    # Constraints
    constraints = [{'type': 'eq', 'fun': constraint_total_power}]

    # Optimize
    result = minimize(
        objective,
        x0,
        method='SLSQP',
        bounds=bounds,
        constraints=constraints,
        options={'disp': False, 'maxiter': 1000}
    )

    if result.success:
        x_opt = result.x
        A_opt = x_opt[:N]
        phi_opt = x_opt[N:2*N]
        l_opt = x_opt[2*N:3*N]
        # Round l values to nearest integer
        l_opt = np.round(l_opt).astype(int)
        params_opt = {'A': A_opt, 'phi': phi_opt, 'l': l_opt}
        objective_value = result.fun

        # Log results
        logging.info("Optimization successful for N = {}: Objective Value = {:.6f}".format(N, objective_value))
        for n in range(N):
            logging.info("Vortex {}: A = {:.4f}, phi = {:.4f}, l = {}".format(n+1, A_opt[n], phi_opt[n], l_opt[n]))
        return params_opt, objective_value
    else:
        logging.warning("Optimization failed for N = {}: {}".format(N, result.message))
        return None, None

def optimize_vortices_twins(N, r_ring_start, r_ring_end, r_peripheral_start, r_max, P_total, alpha, l_bounds_range, computational_limit):
    """
    Optimize multiple optical vortices with the constraint that all vortices are twins (same amplitude and phase).
    
    Parameters:
    - N: Number of vortices
    - r_ring_start: Start radius of the inner ring
    - r_ring_end: End radius of the inner ring
    - r_peripheral_start: Start radius of the peripheral region
    - r_max: Maximum radial distance for calculations
    - P_total: Total power constraint
    - alpha: Beam width parameter
    - l_bounds_range: Tuple indicating (l_min, l_max) bounds for topological charges
    - computational_limit: Memory limit in GB
    
    Returns:
    - params_opt: Dictionary with optimized amplitudes, phases, and topological charges
    - objective_value: Optimized objective function value
    """
    # Evaluate computational resources
    available_memory = psutil.virtual_memory().available / (1024 ** 3)  # in GB
    if available_memory < computational_limit:
        logging.warning("Available memory ({:.2f} GB) is less than the computational limit ({:.2f} GB). Adjusting computations.".format(available_memory, computational_limit))
        # Adjust computations by reducing resolution
        num_r = 150
        num_theta = 150
    else:
        num_r = 300
        num_theta = 300

    # Constants and parameters
    r = np.linspace(0, r_max, num_r)
    theta = np.linspace(0, 2 * np.pi, num_theta)
    R, Theta = np.meshgrid(r, theta)

    # Define the electric field of a single vortex beam (twins)
    def E_single_vortex_twins(r, theta, l, A, phi):
        # All vortices have the same amplitude and phase
        if l == 0:
            radial_component = np.ones_like(r)
        else:
            radial_component = np.where((l != 0) & (r != 0), r ** abs(l), 0.0)
        return A * radial_component * np.exp(-alpha * r ** 2) * np.exp(1j * (int(l) * theta + phi))

    # Define the total electric field from N vortices (twins)
    def E_total_twins(x):
        A = x[0]
        phi = x[1]
        E_tot = np.zeros_like(R, dtype=complex)
        for n in range(N):
            l = 0  # All vortices have l=0
            E = E_single_vortex_twins(R, Theta, l, A, phi)
            E_tot += E
        return E_tot

    # Objective function to maximize central intensity and minimize ring and peripheral intensities (twins)
    def objective_twins(x):
        E_tot = E_total_twins(x)
        I_tot = np.abs(E_tot) ** 2

        # Central intensity (at r = 0)
        I_center = np.abs(N * x[0] * np.exp(1j * x[1])) ** 2  # |sum_n A_n e^(i phi)|^2 = |N * A * e^(i phi)|^2 = N^2 * A^2

        # Ring intensity
        ring_indices = np.where((r >= r_ring_start) & (r <= r_ring_end))[0]
        I_ring = np.mean(I_tot[:, ring_indices])

        # Peripheral intensity
        peripheral_indices = np.where((r >= r_peripheral_start) & (r <= r_max))[0]
        I_peripheral = np.mean(I_tot[:, peripheral_indices])

        # Objective function
        # We want to maximize I_center and minimize I_ring and I_peripheral
        # Negative sign because we minimize the objective function
        objective_value = -I_center / (I_ring + I_peripheral + 1e-12)  # Add small value to avoid division by zero
        return objective_value

    # Constraints and bounds
    def constraint_total_power_twins(x):
        A = x[0]
        return P_total - (N * A ** 2)

    # Initial guesses
    A_init = np.sqrt(P_total / N)
    phi_init = np.random.uniform(0, 2 * np.pi)
    x0 = np.array([A_init, phi_init])

    # Bounds for A (positive), phi (0 to 2*pi)
    A_bounds = [(0, None)]
    phi_bounds = [(0, 2 * np.pi)]
    bounds = A_bounds + phi_bounds

    # Constraints
    constraints = [{'type': 'eq', 'fun': constraint_total_power_twins}]

    # Optimize
    result = minimize(
        objective_twins,
        x0,
        method='SLSQP',
        bounds=bounds,
        constraints=constraints,
        options={'disp': False, 'maxiter': 1000}
    )

    if result.success:
        x_opt = result.x
        A_opt = x_opt[0]
        phi_opt = x_opt[1]
        l_opt = [0] * N  # All vortices have l=0
        params_opt = {'A': [A_opt] * N, 'phi': [phi_opt] * N, 'l': l_opt}
        objective_value = result.fun

        # Log results
        logging.info("Optimization (Twins) successful for N = {}: Objective Value = {:.6f}".format(N, objective_value))
        for n in range(N):
            logging.info("Vortex {}: A = {:.4f}, phi = {:.4f}, l = {}".format(n+1, A_opt, phi_opt, l_opt[n]))
        return params_opt, objective_value
    else:
        logging.warning("Optimization (Twins) failed for N = {}: {}".format(N, result.message))
        return None, None

