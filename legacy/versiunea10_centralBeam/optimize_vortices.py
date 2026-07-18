# optimize_vortices.py

import numpy as np
from scipy.optimize import minimize
import psutil
import logging

# Set up logging configuration to record optimization progress and issues.
logging.basicConfig(
    filename='optimization.log',
    level=logging.INFO,
    format='%(asctime)s %(message)s'
)

def optimize_vortices(
    N,
    r_ring_start,
    r_ring_end,
    r_peripheral_start,
    r_max,
    P_total,
    alpha,
    l_bounds_range,
    computational_limit,
    objective_type,
    twin=True
):
    """
    Optimize multiple optical vortices with specified objective function and configuration.
    
    Parameters:
    - N (int): Number of vortices.
    - r_ring_start (float): Start radius of the inner ring.
    - r_ring_end (float): End radius of the inner ring.
    - r_peripheral_start (float): Start radius of the peripheral region.
    - r_max (float): Maximum radial distance.
    - P_total (float): Total power constraint.
    - alpha (float): Beam width parameter.
    - l_bounds_range (tuple): (l_min, l_max) bounds for topological charges.
    - computational_limit (float): Memory limit in GB.
    - objective_type (str): Type of objective function ('ratio', 'difference', 'multi', 'central_max_ring_min').
    - twin (bool): If True, use Twin (symmetric) configuration.
    
    Returns:
    - params_opt (dict or None): Optimized parameters.
    - objective_value (float or None): Objective function value.
    """
    # Check available memory to adjust simulation resolution if necessary.
    available_memory = psutil.virtual_memory().available / (1024 ** 3)  # GB
    if available_memory < computational_limit:
        logging.warning(
            f"Available memory ({available_memory:.2f} GB) is less than computational limit ({computational_limit:.2f} GB). Reducing simulation resolution."
        )
        num_r = 150
        num_theta = 150
    else:
        num_r = 300
        num_theta = 300

    # Define radial and angular coordinates.
    r = np.linspace(0, r_max, num_r)
    theta = np.linspace(0, 2 * np.pi, num_theta)
    R, Theta = np.meshgrid(r, theta)

    def E_single_vortex(r, theta, l, A, phi):
        """
        Compute the electric field of a single optical vortex.
        
        Parameters:
        - r (numpy.ndarray): Radial coordinates.
        - theta (numpy.ndarray): Angular coordinates.
        - l (int): Topological charge.
        - A (float): Amplitude.
        - phi (float): Phase.
        
        Returns:
        - E (numpy.ndarray): Electric field of the vortex.
        """
        if l == 0:
            radial_component = np.ones_like(r)
        else:
            radial_component = np.where((l != 0) & (r != 0), r ** abs(l), 0.0)
        return A * radial_component * np.exp(-alpha * r ** 2) * np.exp(1j * (l * theta + phi))

    def E_total(x):
        """
        Compute the total electric field from all vortices.
        
        Parameters:
        - x (numpy.ndarray): Optimization variables.
        
        Returns:
        - E_tot (numpy.ndarray): Total electric field.
        """
        if twin:
            A = x[0]
            phi = x[1]
            l = x[2]
            A_values = [A] * N
            phi_values = [phi] * N
            l_values = [int(round(l))] * N
        else:
            A_values = x[:N]
            phi_values = x[N:2*N]
            l_values = x[2*N:3*N]
            l_values = np.round(l_values).astype(int)

        E_tot = np.zeros_like(R, dtype=complex)
        for n in range(N):
            l = l_values[n]
            A = A_values[n]
            phi = phi_values[n]
            E = E_single_vortex(R, Theta, l, A, phi)
            E_tot += E
        return E_tot

    def objective_central_max_ring_min(x):
        """
        Objective function to maximize central intensity and minimize ring intensity.
        
        Parameters:
        - x (numpy.ndarray): Optimization variables.
        
        Returns:
        - objective (float): Weighted difference to be minimized.
        """
        E_tot = E_total(x)
        I_tot = np.abs(E_tot) ** 2

        if twin:
            # Central intensity: Sum of amplitudes squared.
            I_center = (N * x[0]) ** 2
        else:
            # Central intensity: Magnitude squared of sum of complex amplitudes.
            I_center = np.abs(np.sum(x[:N] * np.exp(1j * x[N:2*N]))) ** 2

        # Define ring region indices.
        ring_indices = np.where((r >= r_ring_start) & (r <= r_ring_end))[0]
        I_ring = np.mean(I_tot[:, ring_indices])

        # Define dark ring weighting factor.
        lambda_ring = 1.0  # Adjust this factor as needed.

        # Objective: Maximize I_center and minimize I_ring.
        # Since we minimize, define objective as negative I_center plus lambda times I_ring.
        objective = -I_center + lambda_ring * I_ring
        return objective

    def multi_objective(x):
        """
        Existing multi-objective function.
        """
        # Implementation remains as previously defined.
        E_tot = E_total(x)
        I_tot = np.abs(E_tot) ** 2

        if twin:
            I_center = (N * x[0]) ** 2
        else:
            I_center = np.abs(np.sum(x[:N] * np.exp(1j * x[N:2*N]))) ** 2

        ring_indices = np.where((r >= r_ring_start) & (r <= r_ring_end))[0]
        I_ring = np.mean(I_tot[:, ring_indices])

        resilience = np.var(I_tot)
        amplitudes = np.array([v for v in x[:N]] if not twin else [x[0]] * N)
        probabilities = amplitudes ** 2 / np.sum(amplitudes ** 2)
        information_capacity = -np.sum(probabilities * np.log(probabilities + 1e-12))

        energy_consumption = np.sum(amplitudes ** 2)
        total_OAM = np.sum(x[2*N:3*N]) if not twin else N * x[2]

        alpha_resilience = 1.0
        alpha_info = 1.0
        alpha_energy = 0.1
        alpha_OAM = 1.0

        objective = (
            alpha_resilience * resilience -
            alpha_info * information_capacity +
            alpha_energy * energy_consumption -
            alpha_OAM * total_OAM
        )
        return objective

    # Select the appropriate objective function.
    if objective_type == 'central_max_ring_min':
        objective = objective_central_max_ring_min
    elif objective_type == 'multi':
        objective = multi_objective
    elif objective_type == 'ratio':
        # Retain existing ratio-based objective.
        def objective_ratio(x):
            E_tot = E_total(x)
            I_tot = np.abs(E_tot) ** 2

            if twin:
                I_center = (N * x[0]) ** 2
            else:
                I_center = np.abs(np.sum(x[:N] * np.exp(1j * x[N:2*N]))) ** 2

            ring_indices = np.where((r >= r_ring_start) & (r <= r_ring_end))[0]
            I_ring = np.mean(I_tot[:, ring_indices])

            objective_value = -I_center / (I_ring + 1e-12)
            return objective_value

        objective = objective_ratio
    elif objective_type == 'difference':
        # Retain existing difference-based objective.
        def objective_difference(x):
            E_tot = E_total(x)
            I_tot = np.abs(E_tot) ** 2

            if twin:
                I_center = (N * x[0]) ** 2
            else:
                I_center = np.abs(np.sum(x[:N] * np.exp(1j * x[N:2*N]))) ** 2

            ring_indices = np.where((r >= r_ring_start) & (r <= r_ring_end))[0]
            I_ring = np.mean(I_tot[:, ring_indices])

            objective_value = -(I_center - I_ring)
            return objective_value

        objective = objective_difference
    else:
        raise ValueError("Invalid objective_type. Choose 'ratio', 'difference', 'multi', or 'central_max_ring_min'.")

    # Define constraints and bounds based on configuration type.
    if twin:
        # Constraint: Total power conservation.
        def constraint_total_power(x):
            A = x[0]
            return P_total - (N * A ** 2)

        # Initial guess: Uniform amplitude, zero phase, zero topological charge.
        A_init = np.sqrt(P_total / N)
        phi_init = 0.0
        l_init = 1  # Start with l=1 for constructive interference.
        x0 = np.array([A_init, phi_init, l_init])

        # Define bounds for each parameter.
        A_bounds = [(0, None)]  # Amplitude must be non-negative.
        phi_bounds = [(0, 2 * np.pi)]  # Phase between 0 and 2π.
        l_min, l_max = l_bounds_range
        l_bounds = [(l_min, l_max)]  # Topological charge bounds.
        bounds = A_bounds + phi_bounds + l_bounds

        # Define constraints.
        constraints = [{'type': 'eq', 'fun': constraint_total_power}]
    else:
        # Constraint: Total power conservation.
        def constraint_total_power(x):
            A_values = x[:N]
            total_power = np.sum(A_values ** 2)
            return P_total - total_power

        # Initial guess: Uniform amplitudes, zero phases, zero topological charges.
        A_init = np.sqrt(P_total / N) * np.ones(N)
        phi_init = np.zeros(N)
        l_init = np.ones(N)  # Start with l=1 for all vortices.
        x0 = np.concatenate([A_init, phi_init, l_init])

        # Define bounds for each parameter.
        A_bounds = [(0, None)] * N  # Amplitudes must be non-negative.
        phi_bounds = [(0, 2 * np.pi)] * N  # Phases between 0 and 2π.
        l_min, l_max = l_bounds_range
        l_bounds = [(l_min, l_max)] * N  # Topological charge bounds.
        bounds = A_bounds + phi_bounds + l_bounds

        # Define constraints.
        constraints = [{'type': 'eq', 'fun': constraint_total_power}]

    # Perform the optimization using Sequential Least Squares Programming (SLSQP).
    result = minimize(
        objective,  # Objective function to minimize.
        x0,  # Initial guess.
        method='SLSQP',  # Optimization method.
        bounds=bounds,  # Bounds for variables.
        constraints=constraints,  # Constraints.
        options={'disp': False, 'maxiter': 1000}  # Optimization options.
    )

    if result.success:
        x_opt = result.x
        if twin:
            A_opt = [x_opt[0]] * N
            phi_opt = [x_opt[1]] * N
            l_opt = [int(round(x_opt[2]))] * N
        else:
            A_opt = x_opt[:N]
            phi_opt = x_opt[N:2*N]
            l_opt = x_opt[2*N:3*N]
            l_opt = np.round(l_opt).astype(int)

        params_opt = {'A': A_opt, 'phi': phi_opt, 'l': l_opt}
        objective_value = result.fun

        # Log the successful optimization.
        config_type = 'Twins' if twin else 'Non-Twins'
        obj_func = objective_type.capitalize()
        logging.info(
            f"Optimization successful for {config_type} - N = {N}, alpha = {alpha}, Objective = {obj_func}: Objective Value = {objective_value:.6f}"
        )
        for n in range(N):
            logging.info(
                f"  Vortex {n+1}: A = {A_opt[n]:.4f}, phi = {phi_opt[n]:.4f}, l = {l_opt[n]}"
            )
        return params_opt, objective_value
    else:
        # Log the optimization failure.
        config_type = 'Twins' if twin else 'Non-Twins'
        obj_func = objective_type.capitalize()
        logging.warning(
            f"Optimization failed for {config_type} - N = {N}, alpha = {alpha}, Objective = {obj_func}: {result.message}"
        )
        return None, None

