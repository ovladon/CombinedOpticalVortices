# optimize_vortices.py

# Import necessary libraries for numerical computations, optimization, system monitoring, and logging.

import numpy as np  # NumPy is used for numerical operations, particularly for handling arrays and mathematical functions.
from scipy.optimize import minimize  # SciPy's minimize function is employed for performing constrained optimization.
import psutil  # Provides an interface for retrieving information on system utilization (CPU, memory, etc.).
import logging  # Facilitates logging of information, warnings, and errors to a file or other output streams.

# Set up logging configuration to record the progress and any issues during optimization.
logging.basicConfig(
    filename='optimization.log',  # Specifies the log file name.
    level=logging.INFO,  # Sets the logging level to INFO, capturing informational messages and above (WARNING, ERROR, etc.).
    format='%(asctime)s %(message)s'  # Defines the format of log messages, including the timestamp and the actual message.
)

def optimize_vortices(N, r_ring_start, r_ring_end, r_peripheral_start, r_max, P_total, alpha, l_bounds_range, computational_limit, objective_type, twin=True):
    """
    Optimizes the parameters of multiple optical vortices based on specified objective functions and configurations.

    This function adjusts the amplitudes, phases, and topological charges of vortices to minimize the chosen objective function.
    It supports both Twin (symmetric) and Non-Twin (asymmetric) configurations, handling constraints such as total power.

    Parameters:
    - N (int): Number of vortices to optimize.
    - r_ring_start (float): Starting radius of the inner ring where vortices are placed.
    - r_ring_end (float): Ending radius of the inner ring.
    - r_peripheral_start (float): Starting radius of the peripheral region beyond the inner ring.
    - r_max (float): Maximum radial distance considered for calculations.
    - P_total (float): Total power constraint for the system, ensuring energy conservation.
    - alpha (float): Beam width parameter, influencing the beam's spread.
    - l_bounds_range (tuple of int): Minimum and maximum bounds for topological charges (e.g., (-5, 5)).
    - computational_limit (float): Memory usage limit in GB to prevent excessive memory consumption during computations.
    - objective_type (str): Type of objective function to use ('ratio', 'difference', or 'multi').
    - twin (bool): Indicates whether the configuration is Twin (symmetric) or Non-Twin (asymmetric).

    Returns:
    - params_opt (dict or None): Dictionary containing optimized parameters ('A', 'phi', 'l') if successful; otherwise, None.
    - objective_value (float or None): Value of the objective function after optimization if successful; otherwise, None.

    Process:
    1. Checks available system memory and adjusts computational resolution if necessary.
    2. Defines the electric field contributions from individual vortices based on their parameters.
    3. Constructs the total electric field by summing contributions from all vortices.
    4. Defines and selects the appropriate objective function based on the 'objective_type' parameter.
    5. Sets up constraints and bounds for the optimization problem.
    6. Performs the optimization using SciPy's minimize function.
    7. Returns optimized parameters and the corresponding objective function value if successful.
    8. Logs all relevant information, including successes and failures.
    """
    # Assess the available system memory to ensure the program does not exceed the computational limit.
    available_memory = psutil.virtual_memory().available / (1024 ** 3)  # Convert available memory from bytes to gigabytes.
    if available_memory < computational_limit:
        logging.warning(
            f"Available memory ({available_memory:.2f} GB) is less than the computational limit ({computational_limit:.2f} GB). Adjusting computations."
        )
        # If memory is limited, reduce the resolution of the grid to save memory.
        num_r = 150  # Reduced number of radial points.
        num_theta = 150  # Reduced number of angular points.
    else:
        # If sufficient memory is available, use higher resolution for better accuracy.
        num_r = 300  # Number of radial points.
        num_theta = 300  # Number of angular points.

    # Create linearly spaced arrays for radial and angular coordinates.
    r = np.linspace(0, r_max, num_r)  # Radial positions from 0 to r_max.
    theta = np.linspace(0, 2 * np.pi, num_theta)  # Angular positions from 0 to 2π radians.

    # Create a meshgrid for polar coordinates to facilitate vectorized computations.
    R, Theta = np.meshgrid(r, theta)  # R: radial coordinates, Theta: angular coordinates.

    def E_single_vortex(r, theta, l, A, phi):
        """
        Computes the electric field of a single optical vortex at given polar coordinates.

        Parameters:
        - r (numpy.ndarray): Radial positions.
        - theta (numpy.ndarray): Angular positions.
        - l (int): Topological charge of the vortex.
        - A (float): Amplitude of the vortex.
        - phi (float): Phase of the vortex.

        Returns:
        - E (numpy.ndarray): Electric field of the vortex.
        """
        if l == 0:
            radial_component = np.ones_like(r)  # For l=0, the radial component is uniform.
        else:
            # For l ≠ 0, the radial component scales with r^|l|.
            # To avoid division by zero, set radial_component to 0 where r=0.
            radial_component = np.where((l != 0) & (r != 0), r ** abs(l), 0.0)
        # Compute the electric field using the provided formula.
        return A * radial_component * np.exp(-alpha * r ** 2) * np.exp(1j * (l * theta + phi))

    def E_total(x):
        """
        Computes the total electric field from all vortices based on their parameters.

        Parameters:
        - x (numpy.ndarray): Array of optimization variables.
          - For Twin configuration: [A, phi, l].
          - For Non-Twin configuration: [A1, A2, ..., AN, phi1, phi2, ..., phiN, l1, l2, ..., lN].

        Returns:
        - E_tot (numpy.ndarray): Total electric field from all vortices.
        """
        if twin:
            # In Twin configuration, all vortices share the same amplitude, phase, and topological charge.
            A = x[0]  # Shared amplitude.
            phi = x[1]  # Shared phase.
            l = x[2]  # Shared topological charge.
            A_values = [A] * N  # List of amplitudes for each vortex.
            phi_values = [phi] * N  # List of phases for each vortex.
            l_values = [int(round(l))] * N  # List of topological charges (as integers) for each vortex.
        else:
            # In Non-Twin configuration, each vortex has its own amplitude, phase, and topological charge.
            A_values = x[:N]  # First N elements are amplitudes.
            phi_values = x[N:2*N]  # Next N elements are phases.
            l_values = x[2*N:3*N]  # Last N elements are topological charges.
            l_values = np.round(l_values).astype(int)  # Ensure l is an integer value.

        # Initialize the total electric field as a complex array filled with zeros.
        E_tot = np.zeros_like(R, dtype=complex)

        # Iterate over each vortex to compute and sum their electric field contributions.
        for n in range(N):
            l = l_values[n]  # Topological charge of the nth vortex.
            A = A_values[n]  # Amplitude of the nth vortex.
            phi = phi_values[n]  # Phase of the nth vortex.
            # Compute the electric field of the nth vortex.
            E = E_single_vortex(R, Theta, l, A, phi)
            E_tot += E  # Add the nth vortex's field to the total electric field.

        return E_tot

    def multi_objective(x):
        """
        Defines the multi-objective function combining multiple performance metrics.

        This function calculates various metrics such as resilience, information capacity, energy consumption, and total OAM,
        then combines them with predefined weights to form a single scalar objective value.

        Parameters:
        - x (numpy.ndarray): Array of optimization variables.

        Returns:
        - objective (float): Combined objective function value to be minimized.
        """
        E_tot = E_total(x)  # Compute the total electric field.
        I_tot = np.abs(E_tot) ** 2  # Compute the intensity distribution.

        if twin:
            # In Twin configuration, central intensity is (N * A)^2.
            A = x[0]
            I_center = (N * A) ** 2
        else:
            # In Non-Twin configuration, central intensity is |sum(A_n * exp(i * phi_n))|^2.
            I_center = np.abs(np.sum(x[:N] * np.exp(1j * x[N:2*N]))) ** 2

        # Identify indices corresponding to the inner ring.
        ring_indices = np.where((r >= r_ring_start) & (r <= r_ring_end))[0]
        I_ring = np.mean(I_tot[:, ring_indices])  # Average intensity in the inner ring.

        # Identify indices corresponding to the peripheral region.
        peripheral_indices = np.where((r >= r_peripheral_start) & (r <= r_max))[0]
        I_peripheral = np.mean(I_tot[:, peripheral_indices])  # Average intensity in the peripheral region.

        # Calculate performance metrics.
        resilience = np.var(I_tot)  # Variance of the intensity distribution (lower variance implies higher resilience).
        # Calculate information capacity based on the amplitudes.
        amplitudes = np.array([v for v in x[:N]] if not twin else [x[0]] * N)
        probabilities = amplitudes ** 2 / np.sum(amplitudes ** 2)  # Normalized probabilities.
        information_capacity = -np.sum(probabilities * np.log(probabilities + 1e-12))  # Shannon entropy.

        energy_consumption = np.sum(amplitudes ** 2)  # Total energy consumed (sum of squared amplitudes).
        total_OAM = np.sum(x[2*N:3*N]) if not twin else N * x[2]  # Total Orbital Angular Momentum.

        # Assign weights to each metric based on their importance.
        alpha_resilience = 1.0
        alpha_info = 1.0
        alpha_energy = 0.1
        alpha_OAM = 1.0

        # Combine metrics into a single objective value.
        # The goal is to minimize resilience (reduce variance), maximize information capacity (increase entropy),
        # minimize energy consumption, and maximize total OAM.
        objective = (
            alpha_resilience * resilience -
            alpha_info * information_capacity +
            alpha_energy * energy_consumption -
            alpha_OAM * total_OAM
        )

        return objective  # Return the combined objective value for optimization.

    # Select and define the appropriate objective function based on 'objective_type'.
    if objective_type == 'multi':
        objective = multi_objective  # Use the multi-objective function defined above.
    elif objective_type == 'ratio':
        # Define the ratio-based objective function.
        def objective_ratio(x):
            E_tot = E_total(x)  # Compute the total electric field.
            I_tot = np.abs(E_tot) ** 2  # Compute the intensity distribution.

            if twin:
                # In Twin configuration, central intensity is (N * A)^2.
                A = x[0]
                I_center = (N * A) ** 2
            else:
                # In Non-Twin configuration, central intensity is |sum(A_n * exp(i * phi_n))|^2.
                I_center = np.abs(np.sum(x[:N] * np.exp(1j * x[N:2*N]))) ** 2

            # Identify indices corresponding to the inner ring.
            ring_indices = np.where((r >= r_ring_start) & (r <= r_ring_end))[0]
            I_ring = np.mean(I_tot[:, ring_indices])  # Average intensity in the inner ring.

            # Identify indices corresponding to the peripheral region.
            peripheral_indices = np.where((r >= r_peripheral_start) & (r <= r_max))[0]
            I_peripheral = np.mean(I_tot[:, peripheral_indices])  # Average intensity in the peripheral region.

            # Objective: Maximize the ratio of central intensity to the sum of ring and peripheral intensities.
            # Since SciPy's minimize function minimizes the objective, take the negative of the ratio.
            objective_value = -I_center / (I_ring + I_peripheral + 1e-12)  # Add epsilon to prevent division by zero.
            return objective_value  # Return the negative ratio for minimization.

        objective = objective_ratio  # Assign the ratio-based objective function.
    elif objective_type == 'difference':
        # Define the difference-based objective function.
        def objective_difference(x):
            E_tot = E_total(x)  # Compute the total electric field.
            I_tot = np.abs(E_tot) ** 2  # Compute the intensity distribution.

            if twin:
                # In Twin configuration, central intensity is (N * A)^2.
                A = x[0]
                I_center = (N * A) ** 2
            else:
                # In Non-Twin configuration, central intensity is |sum(A_n * exp(i * phi_n))|^2.
                I_center = np.abs(np.sum(x[:N] * np.exp(1j * x[N:2*N]))) ** 2

            # Identify indices corresponding to the inner ring.
            ring_indices = np.where((r >= r_ring_start) & (r <= r_ring_end))[0]
            I_ring = np.mean(I_tot[:, ring_indices])  # Average intensity in the inner ring.

            # Identify indices corresponding to the peripheral region.
            peripheral_indices = np.where((r >= r_peripheral_start) & (r <= r_max))[0]
            I_peripheral = np.mean(I_tot[:, peripheral_indices])  # Average intensity in the peripheral region.

            # Objective: Maximize the difference between central intensity and the sum of ring and peripheral intensities.
            # Since SciPy's minimize function minimizes the objective, take the negative of the difference.
            objective_value = -(I_center - (I_ring + I_peripheral))  # Negative for minimization.
            return objective_value  # Return the negative difference for minimization.

        objective = objective_difference  # Assign the difference-based objective function.
    else:
        # Raise an error if an invalid objective_type is provided.
        raise ValueError("Invalid objective_type. Choose 'ratio', 'difference', or 'multi'.")

    # Define constraints and bounds based on the configuration type (Twin or Non-Twin).
    if twin:
        # Define a constraint to ensure that the total power is conserved.
        def constraint_total_power(x):
            A = x[0]  # Shared amplitude for all vortices.
            return P_total - (N * A ** 2)  # Total power should equal P_total.

        # Initialize the starting guess for the optimization variables.
        A_init = np.sqrt(P_total / N)  # Initial amplitude guess based on power distribution.
        phi_init = np.random.uniform(0, 2 * np.pi)  # Initial phase guess randomly between 0 and 2π.
        l_init = 0  # Initial topological charge guess (start with l=0 for simplicity).
        x0 = np.array([A_init, phi_init, l_init])  # Initial guess array.

        # Define bounds for each optimization variable.
        A_bounds = [(0, None)]  # Amplitude must be non-negative.
        phi_bounds = [(0, 2 * np.pi)]  # Phase is bounded between 0 and 2π radians.
        l_min, l_max = l_bounds_range  # Unpack the bounds for topological charges.
        l_bounds = [(l_min, l_max)]  # Bounds for topological charge.
        bounds = A_bounds + phi_bounds + l_bounds  # Combine all bounds into a single list.

        # Define constraints for the optimization problem.
        constraints = [{'type': 'eq', 'fun': constraint_total_power}]  # Equality constraint for total power.
    else:
        # Define a constraint to ensure that the total power is conserved.
        def constraint_total_power(x):
            A_values = x[:N]  # Extract amplitudes for each vortex.
            total_power = np.sum(A_values ** 2)  # Calculate the total power.
            return P_total - total_power  # Total power should equal P_total.

        # Initialize the starting guess for the optimization variables.
        A_init = np.ones(N) * np.sqrt(P_total / N)  # Uniform initial amplitudes based on power distribution.
        phi_init = np.random.uniform(0, 2 * np.pi, N)  # Random initial phases for each vortex.
        l_init = np.zeros(N)  # Initial topological charges (start with l=0 for all vortices).

        # Concatenate all initial guesses into a single array.
        x0 = np.concatenate([A_init, phi_init, l_init])

        # Define bounds for each optimization variable.
        A_bounds = [(0, None)] * N  # Each amplitude must be non-negative.
        phi_bounds = [(0, 2 * np.pi)] * N  # Each phase is bounded between 0 and 2π radians.
        l_min, l_max = l_bounds_range  # Unpack the bounds for topological charges.
        l_bounds = [(l_min, l_max)] * N  # Bounds for topological charge of each vortex.
        bounds = A_bounds + phi_bounds + l_bounds  # Combine all bounds into a single list.

        # Define constraints for the optimization problem.
        constraints = [{'type': 'eq', 'fun': constraint_total_power}]  # Equality constraint for total power.

    # Perform the optimization using SciPy's 'minimize' function with Sequential Least Squares Programming (SLSQP) method.
    result = minimize(
        objective,  # The objective function to minimize.
        x0,  # Initial guess for the optimization variables.
        method='SLSQP',  # Optimization algorithm suitable for constrained problems.
        bounds=bounds,  # Bounds for the optimization variables.
        constraints=constraints,  # Constraints for the optimization.
        options={'disp': False, 'maxiter': 1000}  # Optimization options: no display of convergence messages, maximum iterations set to 1000.
    )

    # Check if the optimization was successful.
    if result.success:
        x_opt = result.x  # Extract the optimized variables from the result.

        if twin:
            # For Twin configuration, assign the same optimized amplitude, phase, and topological charge to all vortices.
            A_opt = [x_opt[0]] * N  # List of amplitudes.
            phi_opt = [x_opt[1]] * N  # List of phases.
            l_opt = [int(round(x_opt[2]))] * N  # List of topological charges, rounded to nearest integer.
        else:
            # For Non-Twin configuration, extract optimized amplitudes, phases, and topological charges for each vortex.
            A_opt = x_opt[:N]  # Amplitudes for each vortex.
            phi_opt = x_opt[N:2*N]  # Phases for each vortex.
            l_opt = x_opt[2*N:3*N]  # Topological charges for each vortex.
            l_opt = np.round(l_opt).astype(int)  # Round and convert topological charges to integers.

        # Create a dictionary to store optimized parameters.
        params_opt = {'A': A_opt, 'phi': phi_opt, 'l': l_opt}

        # Extract the optimized objective function value.
        objective_value = result.fun

        # Determine the configuration type for logging.
        config_type = 'Twins' if twin else 'Non-Twins'

        # Capitalize the first letter of the objective function type for readability.
        obj_func = objective_type.capitalize()

        # Log the successful optimization details.
        logging.info(
            f"Optimization successful for {config_type} - N = {N}, alpha = {alpha}, Objective = {obj_func}: Objective Value = {objective_value:.6f}"
        )
        # Log each vortex's optimized parameters.
        for n in range(N):
            logging.info(
                f"  Vortex {n+1}: A = {A_opt[n]:.4f}, phi = {phi_opt[n]:.4f}, l = {l_opt[n]}"
            )

        # Return the optimized parameters and the objective value.
        return params_opt, objective_value
    else:
        # If optimization failed, log a warning with the failure message.
        config_type = 'Twins' if twin else 'Non-Twins'
        obj_func = objective_type.capitalize()
        logging.warning(
            f"Optimization failed for {config_type} - N = {N}, alpha = {alpha}, Objective = {obj_func}: {result.message}"
        )
        # Return None to indicate failure.
        return None, None

