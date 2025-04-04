# optimize_vortices.py

import numpy as np
from scipy.optimize import minimize
import psutil
import logging

# Set up logging
logging.basicConfig(filename='optimization.log', level=logging.INFO, format='%(asctime)s %(message)s')

def optimize_vortices(N, r_ring_start, r_ring_end, r_peripheral_start, r_max, P_total, alpha, l_bounds_range, computational_limit, objective_type, twin=True):
    """
    Optimize multiple optical vortices with specified objective function and configuration.
    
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
    - objective_type: Type of objective function ('ratio' or 'difference')
    - twin: Boolean indicating if vortices are twins (identical amplitudes, phases, and topological charges)
    
    Returns:
    - params_opt: Dictionary with optimized amplitudes, phases, and topological charges
    - objective_value: Optimized objective function value
    """
    # Evaluate computational resources
    available_memory = psutil.virtual_memory().available / (1024 ** 3)  # in GB
    if available_memory < computational_limit:
        logging.warning(f"Available memory ({available_memory:.2f} GB) is less than the computational limit ({computational_limit:.2f} GB). Adjusting computations.")
        # Adjust computations by reducing resolution
        num_r = 150
        num_theta = 150
    else:
        num_r = 300
        num_theta = 300

    # Define radial and angular coordinates
    r = np.linspace(0, r_max, num_r)
    theta = np.linspace(0, 2 * np.pi, num_theta)
    R, Theta = np.meshgrid(r, theta)

    # Define the electric field of a single vortex beam
    def E_single_vortex(r, theta, l, A, phi):
        # Handle radial component based on topological charge
        if l == 0:
            radial_component = np.ones_like(r)
        else:
            radial_component = np.where((l != 0) & (r != 0), r ** abs(l), 0.0)
        return A * radial_component * np.exp(-alpha * r ** 2) * np.exp(1j * (int(l) * theta + phi))

    # Define the total electric field from N vortices
    def E_total(x):
        if twin:
            # For twin vortices, all vortices have the same amplitude, phase, and topological charge
            A = x[0]
            phi = x[1]
            l = x[2]
            A_values = [A] * N
            phi_values = [phi] * N
            l_values = [int(round(l))] * N  # Ensure l is integer
        else:
            # For non-twin vortices, amplitudes, phases, and l are independent
            A_values = x[:N]
            phi_values = x[N:2*N]
            l_values = x[2*N:3*N]
            l_values = np.round(l_values).astype(int)  # Ensure l is integer

        E_tot = np.zeros_like(R, dtype=complex)
        for n in range(N):
            l = l_values[n]
            A = A_values[n]
            phi = phi_values[n]
            E = E_single_vortex(R, Theta, l, A, phi)
            E_tot += E
        return E_tot

    # Define objective functions
    def objective_ratio(x):
        E_tot = E_total(x)
        I_tot = np.abs(E_tot) ** 2

        if twin:
            # For twin vortices, central intensity is (N * A)^2
            A = x[0]
            I_center = (N * A) ** 2
        else:
            # For non-twin vortices, central intensity is |sum_n A_n * exp(i * phi_n)|^2
            I_center = np.abs(np.sum(x[:N] * np.exp(1j * x[N:2*N]))) ** 2

        # Ring intensity
        ring_indices = np.where((r >= r_ring_start) & (r <= r_ring_end))[0]
        I_ring = np.mean(I_tot[:, ring_indices])

        # Peripheral intensity
        peripheral_indices = np.where((r >= r_peripheral_start) & (r <= r_max))[0]
        I_peripheral = np.mean(I_tot[:, peripheral_indices])

        # Objective: maximize I_center / (I_ring + I_peripheral)
        # Negative sign because we minimize
        objective_value = -I_center / (I_ring + I_peripheral + 1e-12)
        return objective_value

    def objective_difference(x):
        E_tot = E_total(x)
        I_tot = np.abs(E_tot) ** 2

        if twin:
            # For twin vortices, central intensity is (N * A)^2
            A = x[0]
            I_center = (N * A) ** 2
        else:
            # For non-twin vortices, central intensity is |sum_n A_n * exp(i * phi_n)|^2
            I_center = np.abs(np.sum(x[:N] * np.exp(1j * x[N:2*N]))) ** 2

        # Ring intensity
        ring_indices = np.where((r >= r_ring_start) & (r <= r_ring_end))[0]
        I_ring = np.mean(I_tot[:, ring_indices])

        # Peripheral intensity
        peripheral_indices = np.where((r >= r_peripheral_start) & (r <= r_max))[0]
        I_peripheral = np.mean(I_tot[:, peripheral_indices])

        # Objective: maximize I_center - (I_ring + I_peripheral)
        # Negative sign because we minimize
        objective_value = -(I_center - (I_ring + I_peripheral))
        return objective_value

    # Select objective function
    if objective_type == 'ratio':
        objective = objective_ratio
    elif objective_type == 'difference':
        objective = objective_difference
    else:
        raise ValueError("Invalid objective_type. Choose 'ratio' or 'difference'.")

    # Constraints and bounds
    if twin:
        # For twin vortices, amplitude, phase, and topological charge are shared
        def constraint_total_power(x):
            A = x[0]
            return P_total - (N * A ** 2)

        # Initial guesses
        A_init = np.sqrt(P_total / N)
        phi_init = np.random.uniform(0, 2 * np.pi)
        l_init = 0  # Start with l=0
        x0 = np.array([A_init, phi_init, l_init])

        # Bounds for A (positive), phi (0 to 2*pi), and l within specified range
        A_bounds = [(0, None)]
        phi_bounds = [(0, 2 * np.pi)]
        l_min, l_max = l_bounds_range
        l_bounds = [(l_min, l_max)]
        bounds = A_bounds + phi_bounds + l_bounds

        # Constraints
        constraints = [{'type': 'eq', 'fun': constraint_total_power}]
    else:
        # For non-twin vortices, amplitudes, phases, and l are independent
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
        if twin:
            A_opt = [x_opt[0]] * N
            phi_opt = [x_opt[1]] * N
            l_opt = [int(round(x_opt[2]))] * N  # Shared l for all vortices
        else:
            A_opt = x_opt[:N]
            phi_opt = x_opt[N:2*N]
            l_opt = x_opt[2*N:3*N]
            l_opt = np.round(l_opt).astype(int)  # Ensure l is integer
        params_opt = {'A': A_opt, 'phi': phi_opt, 'l': l_opt}
        objective_value = result.fun

        # Log results
        config_type = 'Twins' if twin else 'Non-Twins'
        obj_func = 'Ratio' if objective_type == 'ratio' else 'Difference'
        logging.info(f"Optimization successful for {config_type} - N = {N}, alpha = {alpha}, Objective = {obj_func}: Objective Value = {objective_value:.6f}")
        for n in range(N):
            logging.info(f"  Vortex {n+1}: A = {A_opt[n]:.4f}, phi = {phi_opt[n]:.4f}, l = {l_opt[n]}")
        return params_opt, objective_value
    else:
        config_type = 'Twins' if twin else 'Non-Twins'
        obj_func = 'Ratio' if objective_type == 'ratio' else 'Difference'
        logging.warning(f"Optimization failed for {config_type} - N = {N}, alpha = {alpha}, Objective = {obj_func}: {result.message}")
        return None, None

