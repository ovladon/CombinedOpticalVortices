# optimize_vortices.py

"""
Optical Vortex Optimization Module
==================================

This module optimizes multiple optical vortices arranged symmetrically to create a powerful central beam
with a surrounding dark ring. It employs multi-objective Pareto optimization to balance the enhancement of
the central beam's intensity and the minimization of the surrounding ring's intensity. Additionally, it
calculates beam propagation over 10,000 km, power requirements, and system efficiency.

Dependencies:
- numpy
- scipy
- pymoo
- psutil
- logging

Author: Vlad Belciug
Date: 2024-04-27
"""

import numpy as np
from scipy.optimize import minimize
import psutil
import logging
from pymoo.core.problem import Problem
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.optimize import minimize as pymoo_minimize
from pymoo.termination import get_termination

# Set up logging to record optimization progress and issues.
logging.basicConfig(
    filename='optimization.log',
    level=logging.INFO,
    format='%(asctime)s %(levelname)s: %(message)s'
)

class VortexOptimizationProblem(Problem):
    """
    Defines the optimization problem for arranging multiple optical vortices.

    Objectives:
    1. Maximize central beam intensity (I_center).
    2. Minimize surrounding ring intensity (I_ring).

    Constraint:
    - Total power across all vortices equals P_total.

    Attributes:
    - N (int): Number of vortices.
    - r_ring_start (float): Start radius of the inner ring.
    - r_ring_end (float): End radius of the inner ring.
    - r_max (float): Maximum radial distance for calculations.
    - P_total (float): Total power constraint.
    - alpha (float): Beam width parameter controlling Gaussian envelope spread.
    - l_min (int): Minimum topological charge.
    - l_max (int): Maximum topological charge.
    - twin (bool): If True, use symmetric (Twin) configuration.
    """

    def __init__(self, N, r_ring_start, r_ring_end, r_max, P_total, alpha, l_bounds_range, twin):
        self.N = N
        self.r_ring_start = r_ring_start
        self.r_ring_end = r_ring_end
        self.r_max = r_max
        self.P_total = P_total
        self.alpha = alpha
        self.l_min, self.l_max = l_bounds_range
        self.twin = twin

        # Define finite upper bounds for Amplitude (A) to prevent numerical overflows
        A_max = 10.0  # Adjust based on physical constraints and problem specifics

        # Determine number of variables:
        # - Twin configuration: [A, phi, l]
        # - Non-Twin configuration: [A1, A2, ..., AN, phi1, phi2, ..., phiN, l1, l2, ..., lN]
        if self.twin:
            n_var = 3  # A, phi, l
            xl = np.array([0.0, 0.0, self.l_min])
            xu = np.array([A_max, 2 * np.pi, self.l_max])
        else:
            n_var = 3 * self.N  # A1...AN, phi1...phiN, l1...lN
            xl = np.concatenate([np.zeros(self.N), np.zeros(self.N), np.full(self.N, self.l_min)])
            xu = np.concatenate([np.full(self.N, A_max), np.full(self.N, 2 * np.pi), np.full(self.N, self.l_max)])

        super().__init__(
            n_var=n_var,
            n_obj=2,  # [f1, f2] => [I_center maximization, I_ring minimization]
            n_constr=1,  # [g1] => [P_total - P_current >= 0]
            xl=xl,
            xu=xu
        )

    def _evaluate(self, X, out, *args, **kwargs):
        """
        Evaluates the objectives and constraints for a given set of variables.

        Parameters:
        - X (numpy.ndarray): Array of variables for each solution.
        - out (dict): Dictionary to store objective and constraint values.
        """

        num_samples = X.shape[0]
        N = self.N

        # Initialize arrays to store electric fields
        E_tot_samples = np.zeros((num_samples, 300, 300), dtype=complex)  # Grid resolution: 300x300

        # Define radial and angular coordinates
        r = np.linspace(0, self.r_max, 300)
        theta = np.linspace(0, 2 * np.pi, 300)
        R, Theta = np.meshgrid(r, theta)

        # Iterate over each sample to compute the total electric field
        for sample in range(num_samples):
            if self.twin:
                A = X[sample, 0]
                phi = X[sample, 1]
                l = int(round(X[sample, 2]))
                # Ensure l is within bounds
                l = max(self.l_min, min(l, self.l_max))
                A_values = [A] * N
                phi_values = [phi] * N
                l_values = [l] * N
            else:
                A_values = X[sample, :N]
                phi_values = X[sample, N:2*N]
                l_values = np.round(X[sample, 2*N:3*N]).astype(int)
                # Ensure l_values are within bounds
                l_values = np.clip(l_values, self.l_min, self.l_max)

            # Sum contributions from all vortices
            for n in range(N):
                A = A_values[n]
                phi = phi_values[n]
                l = l_values[n]

                if l == 0:
                    radial_component = np.ones_like(R)
                else:
                    radial_component = np.where((l != 0) & (R != 0), R ** abs(l), 0.0)

                try:
                    E = A * radial_component * np.exp(-self.alpha * R**2) * np.exp(1j * (l * Theta + phi))
                    E_tot_samples[sample] += E
                except FloatingPointError:
                    # Handle potential overflows or invalid operations
                    logging.error(f"Invalid operation encountered during electric field calculation for sample {sample}.")
                    E_tot_samples[sample] = np.nan

        # Calculate intensity distributions
        I_tot_samples = np.abs(E_tot_samples) ** 2

        # Handle any NaN values that may have arisen
        I_tot_samples = np.nan_to_num(I_tot_samples, nan=0.0, posinf=0.0, neginf=0.0)

        # Calculate central intensity (I_center)
        # Assuming the center is at (0,0), corresponding to index [150, 150] in the grid
        I_center = I_tot_samples[:, 150, 150]

        # Calculate average intensity in the ring (I_ring)
        # Define the ring between r_ring_start and r_ring_end
        r_indices = np.where((r >= self.r_ring_start) & (r <= self.r_ring_end))[0]
        if len(r_indices) == 0:
            I_ring = np.zeros(num_samples)
            logging.warning("No radial indices found within the specified ring radii.")
        else:
            I_ring = I_tot_samples[:, r_indices, :].mean(axis=(1, 2))

        # Define objectives:
        # f1 = -I_center (to maximize I_center)
        # f2 = I_ring (to minimize I_ring)
        f1 = -I_center
        f2 = I_ring

        out["F"] = np.column_stack([f1, f2])

        # Constraint: Total power equals P_total
        if self.twin:
            power = self.N * (X[:, 0] ** 2)  # P = sum(A_i^2) for twin configuration
        else:
            power = np.sum(X[:, :N] ** 2, axis=1)  # P = sum(A_i^2) for non-twin

        # Constraint function: P_total - power >= 0
        out["G"] = self.P_total - power

    def calculate_beam_propagation(self, I_center, I_ring):
        """
        Estimates beam propagation over 10,000 km, calculates power requirements, and system efficiency.

        Parameters:
        - I_center (float): Central beam intensity at the target distance.
        - I_ring (float): Surrounding ring intensity at the target distance.

        Returns:
        - power_required_at_source (float): Power required at the source to maintain beam at 10,000 km.
        - system_efficiency (float): Efficiency of the system.
        """

        # Beam propagation parameters
        z = 10_000_000  # 10,000 km in meters
        wavelength = 633e-9  # Wavelength of light in meters (e.g., 633 nm for He-Ne laser)

        # Calculate Rayleigh range (z_R)
        # Assume beam waist w0 based on alpha (Gaussian beam parameter)
        # w0 = sqrt(1 / alpha)
        w0 = np.sqrt(1 / self.alpha)

        z_R = np.pi * w0**2 / wavelength

        # Beam width at distance z
        w_z = w0 * np.sqrt(1 + (z / z_R)**2)

        # Beam divergence angle theta = w0 / z_R
        theta = w0 / z_R  # in radians

        # Assuming the beam spreads symmetrically, calculate beam area at distance z
        beam_area_z = np.pi * w_z**2

        # Beam divergence causes intensity to decrease
        # Power remains constant in free space (no absorption), but intensity decreases
        # To maintain I_center at distance z, power required:
        # I_center = P / beam_area_z => P = I_center * beam_area_z
        power_required = I_center * beam_area_z

        # Assume some atmospheric attenuation over 10,000 km
        # For example, atmospheric attenuation coefficient k (1/km)
        # Total attenuation factor = exp(-k * z_km)
        z_km = z / 1000  # Convert to kilometers
        k = 0.1  # Example attenuation coefficient (1/km); adjust as needed

        attenuation_factor = np.exp(-k * z_km)

        # Adjust power required considering attenuation
        power_required_at_source = power_required / attenuation_factor

        # System efficiency: Power output / Power input
        # Power output is power_required (after attenuation)
        # Power input is power_required_at_source
        system_efficiency = power_required / power_required_at_source  # Should be equal to attenuation_factor

        return power_required_at_source, system_efficiency

def optimize_vortices(
    N,
    r_ring_start,
    r_ring_end,
    r_max,
    P_total,
    alpha,
    l_bounds_range,
    computational_limit,
    objective_type,
    twin=True
):
    """
    Optimizes the arrangement of optical vortices based on specified parameters.

    Parameters:
    - N (int): Number of vortices.
    - r_ring_start (float): Start radius of the inner ring.
    - r_ring_end (float): End radius of the inner ring.
    - r_max (float): Maximum radial distance for calculations.
    - P_total (float): Total power constraint.
    - alpha (float): Beam width parameter controlling Gaussian envelope spread.
    - l_bounds_range (tuple): (l_min, l_max) bounds for topological charges.
    - computational_limit (float): Memory limit in GB to prevent overloading.
    - objective_type (str): Type of objective function ('central_max_ring_min').
    - twin (bool): If True, use symmetric (Twin) configuration.

    Returns:
    - params_opt (dict or None): Optimized parameters {'A': [...], 'phi': [...], 'l': [...]}.
    - beam_metrics (dict or None): Beam propagation metrics {'power_required': ..., 'system_efficiency': ...}.
    """

    # Check available memory
    available_memory = psutil.virtual_memory().available / (1024 ** 3)  # GB
    if available_memory < computational_limit:
        logging.warning(
            f"Available memory ({available_memory:.2f} GB) is less than computational limit ({computational_limit:.2f} GB). "
            f"Optimization may proceed with reduced resources."
        )

    # Initialize the optimization problem
    problem = VortexOptimizationProblem(
        N=N,
        r_ring_start=r_ring_start,
        r_ring_end=r_ring_end,
        r_max=r_max,
        P_total=P_total,
        alpha=alpha,
        l_bounds_range=l_bounds_range,
        twin=twin
    )

    # Choose the optimization algorithm based on the objective type
    if objective_type == 'central_max_ring_min':
        algorithm = NSGA2(pop_size=100)
        termination = get_termination("n_gen", 200)  # 200 generations; adjust as needed
    else:
        logging.error(f"Unsupported objective_type '{objective_type}'.")
        return None, None

    # Perform the optimization using PyMoo's minimize function
    try:
        res = pymoo_minimize(
            problem,
            algorithm,
            termination,
            seed=1,
            save_history=True,
            verbose=False
        )
    except Exception as e:
        logging.error(f"Optimization failed: {str(e)}")
        return None, None

    # Extract Pareto front solutions
    pareto_solutions = res.X
    pareto_objectives = res.F

    # Select the best solution based on a custom criterion (e.g., maximize I_center - lambda * I_ring)
    lambda_ring = 1.0  # Weighting factor for I_ring
    scores = (-pareto_objectives[:, 0]) - (lambda_ring * pareto_objectives[:, 1])  # I_center - lambda * I_ring
    best_index = np.argmax(scores)
    best_solution = pareto_solutions[best_index]
    best_objective = pareto_objectives[best_index]

    # Reconstruct optimized parameters
    if twin:
        A_opt = [best_solution[0]] * N
        phi_opt = [best_solution[1]] * N
        l_opt = [int(round(best_solution[2]))] * N
    else:
        A_opt = best_solution[:N]
        phi_opt = best_solution[N:2*N]
        l_opt = np.round(best_solution[2*N:3*N]).astype(int)

    params_opt = {'A': A_opt, 'phi': phi_opt, 'l': l_opt}

    # Calculate beam propagation metrics
    beam_metrics = {}
    beam_metrics['power_required'], beam_metrics['system_efficiency'] = problem.calculate_beam_propagation(I_center=-best_objective[0], I_ring=best_objective[1])

    # Log successful optimization
    config_type = 'Twin Vortices' if twin else 'Non-Twin Vortices'
    logging.info(
        f"Optimization successful for {config_type} - N = {N}, alpha = {alpha}, Objective = {objective_type}:\n"
        f"Power Required at Source: {beam_metrics['power_required']:.4e} W\n"
        f"System Efficiency: {beam_metrics['system_efficiency']:.4f}\n"
    )
    for n in range(N):
        logging.info(
            f"  Vortex {n+1}: A = {A_opt[n]:.4f}, phi = {phi_opt[n]:.4f}, l = {l_opt[n]}"
        )

    return params_opt, beam_metrics

