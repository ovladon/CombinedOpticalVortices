# optimize_vortices.py

import numpy as np
from scipy.optimize import minimize
import psutil
import logging

# Set up logging
logging.basicConfig(filename='optimization.log', level=logging.INFO, format='%(asctime)s %(message)s')

def optimize_vortices(N, r_ring_start, r_ring_end, r_peripheral_start, r_max, P_total, alpha, l_bounds_range, computational_limit):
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
    alpha = alpha  # Beam width parameter
    r_max = r_max  # Maximum radial distance for calculations
    r = np.linspace(0, r_max, num_r)
    theta = np.linspace(0, 2 * np.pi, num_theta)
    R, Theta = np.meshgrid(r, theta)

    # Define the electric field of a single vortex beam
    def E_single_vortex(r, theta, l, A, phi):
        # Avoid taking log of zero
        with np.errstate(divide='ignore', invalid='ignore'):
            radial_component = np.where(r != 0, r ** abs(int(l)), 0)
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
        center_idx = 0  # Since r[0] = 0
        I_center = I_tot[:, center_idx].mean()  # Average over theta

        # Ring intensity
        ring_indices = np.where((r >= r_ring_start) & (r <= r_ring_end))[0]
        I_ring = I_tot[:, ring_indices].mean()

        # Peripheral intensity
        peripheral_indices = np.where((r >= r_peripheral_start) & (r <= r_max))[0]
        I_peripheral = I_tot[:, peripheral_indices].mean()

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

