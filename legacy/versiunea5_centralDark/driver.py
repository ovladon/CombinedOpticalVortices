# driver.py

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm  # Import LogNorm
from optimize_vortices import optimize_vortices
import multiprocessing
import psutil
import logging
import os

# Set up logging
logging.basicConfig(filename='driver.log', level=logging.INFO, format='%(asctime)s %(message)s')

def run_parameter_sweep():
    """
    Runs the optimization sweep over different numbers of vortices and beam width parameters.
    Performs both twin and non-twin vortices optimizations with multiple objective functions.
    """
    # Define parameter ranges
    N_values = range(2, 11)  # Number of vortices from 2 to 10
    alpha_values = [0.5, 1.0, 1.5]  # Beam width parameters
    P_total = 1.0  # Total power constraint
    r_ring_start = 1.0
    r_ring_end = 3.0
    r_peripheral_start = 5.0  # Start of peripheral region
    r_max = 10.0  # Maximum radial distance
    l_bounds_range = (-3, 3)
    computational_limit = 4.0  # GB of memory to limit computations

    # Define objective functions
    objective_functions = ['ratio', 'difference']  # 'ratio' corresponds to Objective 1, 'difference' to Objective 2

    # Prepare to store results
    results = []

    # Evaluate computational resources
    num_cores = multiprocessing.cpu_count()
    available_memory = psutil.virtual_memory().available / (1024 ** 3)  # in GB
    logging.info(f"Available CPU cores: {num_cores}")
    logging.info(f"Available memory: {available_memory:.2f} GB")

    # Iterate over beam width parameters
    for alpha in alpha_values:
        # Iterate over number of vortices
        for N in N_values:
            # Iterate over objective functions
            for obj_func in objective_functions:
                # Twin Vortices Optimization
                logging.info(f"Running Twin Vortices Optimization for N = {N}, alpha = {alpha}, Objective = {obj_func}")
                params_opt, objective_value = optimize_vortices(
                    N=N,
                    r_ring_start=r_ring_start,
                    r_ring_end=r_ring_end,
                    r_peripheral_start=r_peripheral_start,
                    r_max=r_max,
                    P_total=P_total,
                    alpha=alpha,
                    l_bounds_range=l_bounds_range,
                    computational_limit=computational_limit,
                    objective_type=obj_func,
                    twin=True
                )
                if params_opt:
                    result = {
                        'N': N,
                        'alpha': alpha,
                        'params': params_opt,
                        'objective_value': objective_value,
                        'type': 'Twins',
                        'objective_function': obj_func
                    }
                    results.append(result)
                    # Generate plots for each run
                    plot_results(N, params_opt, alpha, r_ring_start, r_ring_end, r_peripheral_start, r_max, twin=True, objective_function=obj_func)
                else:
                    logging.warning(f"Twin Vortices Optimization failed for N = {N}, alpha = {alpha}, Objective = {obj_func}")

                # Non-Twin Vortices Optimization
                logging.info(f"Running Non-Twin Vortices Optimization for N = {N}, alpha = {alpha}, Objective = {obj_func}")
                params_opt_nt, objective_value_nt = optimize_vortices(
                    N=N,
                    r_ring_start=r_ring_start,
                    r_ring_end=r_ring_end,
                    r_peripheral_start=r_peripheral_start,
                    r_max=r_max,
                    P_total=P_total,
                    alpha=alpha,
                    l_bounds_range=l_bounds_range,
                    computational_limit=computational_limit,
                    objective_type=obj_func,
                    twin=False
                )
                if params_opt_nt:
                    result_nt = {
                        'N': N,
                        'alpha': alpha,
                        'params': params_opt_nt,
                        'objective_value': objective_value_nt,
                        'type': 'Non-Twins',
                        'objective_function': obj_func
                    }
                    results.append(result_nt)
                    # Generate plots for each run
                    plot_results(N, params_opt_nt, alpha, r_ring_start, r_ring_end, r_peripheral_start, r_max, twin=False, objective_function=obj_func)
                else:
                    logging.warning(f"Non-Twin Vortices Optimization failed for N = {N}, alpha = {alpha}, Objective = {obj_func}")

    # Generate comprehensive report
    generate_report(results)

def plot_results(N, params_opt, alpha, r_ring_start, r_ring_end, r_peripheral_start, r_max, twin=True, objective_function='ratio'):
    """
    Generates and saves the intensity distribution plot for a given configuration.
    
    Parameters:
    - N: Number of vortices
    - params_opt: Dictionary with optimized amplitudes, phases, and topological charges
    - alpha: Beam width parameter
    - r_ring_start: Start radius of the inner ring
    - r_ring_end: End radius of the inner ring
    - r_peripheral_start: Start radius of the peripheral region
    - r_max: Maximum radial distance for calculations
    - twin: Boolean indicating if the configuration is twin vortices
    - objective_function: The objective function used ('ratio' or 'difference')
    """
    # Reconstruct the fields for plotting
    num_r = 300
    num_theta = 300
    r = np.linspace(0, r_max, num_r)
    theta = np.linspace(0, 2 * np.pi, num_theta)
    R, Theta = np.meshgrid(r, theta)

    # Electric field reconstruction
    E_tot = np.zeros_like(R, dtype=complex)
    for n in range(N):
        A = params_opt['A'][n]
        phi = params_opt['phi'][n]
        l = params_opt['l'][n]

        # Handle radial component
        if l == 0:
            radial_component = np.ones_like(R)
        else:
            radial_component = np.where((l != 0) & (R != 0), R ** abs(l), 0.0)

        E = A * radial_component * np.exp(-alpha * R ** 2) * np.exp(1j * (l * Theta + phi))
        E_tot += E

    I_tot = np.abs(E_tot) ** 2

    # Plot intensity distribution with logarithmic scale
    plt.figure(figsize=(8, 6))
    epsilon = 1e-12
    I_tot += epsilon  # Prevent log(0)

    contour = plt.contourf(R * np.cos(Theta), R * np.sin(Theta), I_tot, levels=100,
                          cmap='inferno', norm=LogNorm(vmin=I_tot.min(), vmax=I_tot.max()))
    plt.colorbar(contour, label='Intensity (log scale)')

    # Title reflecting configuration and objective function
    config_type = 'Twin Vortices' if twin else 'Non-Twin Vortices'
    obj_func = 'Ratio' if objective_function == 'ratio' else 'Difference'
    plt.title(f'Intensity Distribution for N = {N}, α = {alpha}, {config_type}, Objective = {obj_func}')
    plt.xlabel('x')
    plt.ylabel('y')
    plt.axis('equal')
    plt.tight_layout()

    # Draw circles to indicate regions
    circle1 = plt.Circle((0, 0), r_ring_start, color='white', linestyle='--', fill=False, linewidth=1)
    circle2 = plt.Circle((0, 0), r_ring_end, color='white', linestyle='--', fill=False, linewidth=1)
    circle3 = plt.Circle((0, 0), r_peripheral_start, color='white', linestyle='--', fill=False, linewidth=1)
    plt.gca().add_artist(circle1)
    plt.gca().add_artist(circle2)
    plt.gca().add_artist(circle3)

    # Annotate regions
    plt.text(r_ring_start + 0.1, 0, 'Inner Ring Start', color='white', fontsize=8)
    plt.text(r_ring_end + 0.1, 0, 'Inner Ring End', color='white', fontsize=8)
    plt.text(r_peripheral_start + 0.1, 0, 'Peripheral Start', color='white', fontsize=8)

    # Save plot with descriptive filename
    plot_type = 'twins' if twin else 'non_twins'
    plot_filename = f'intensity_{plot_type}_N{N}_alpha{alpha}_{objective_function}.png'
    plt.savefig(plot_filename)
    plt.close()

def generate_report(results):
    """
    Generates a comprehensive optimization report and highlights the best results.
    
    Parameters:
    - results: List of result dictionaries from optimizations
    """
    report_filename = 'optimization_report.txt'
    with open(report_filename, 'w') as report_file:
        report_file.write('Optimization Report\n')
        report_file.write('===================\n\n')
        for result in results:
            N = result['N']
            alpha = result['alpha']
            params = result['params']
            objective_value = result['objective_value']
            optimization_type = result['type']
            objective_function = result['objective_function']
            report_file.write(f"{optimization_type} Optimization - N = {N}, alpha = {alpha}, Objective Function = {objective_function}\n")
            report_file.write(f"Objective Value: {objective_value:.6f}\n")
            for n in range(N):
                report_file.write(f"  Vortex {n+1}:\n")
                report_file.write(f"    Amplitude (A): {params['A'][n]:.4f}\n")
                report_file.write(f"    Phase (phi): {params['phi'][n]:.4f}\n")
                report_file.write(f"    Topological charge (l): {params['l'][n]}\n")
            report_file.write('\n')

    # Analyze and highlight the best results based on objective values
    best_results = {}
    for result in results:
        key = (result['alpha'], result['objective_function'], result['type'])
        if key not in best_results:
            best_results[key] = result
        else:
            # For 'ratio' and 'difference', more negative is better
            if result['objective_value'] < best_results[key]['objective_value']:
                best_results[key] = result

    with open(report_filename, 'a') as report_file:
        report_file.write('Best Results for Each Configuration:\n')
        report_file.write('===================================\n\n')
        for key, result in best_results.items():
            alpha, obj_func, opt_type = key
            N = result['N']
            objective_value = result['objective_value']
            report_file.write(f"Alpha = {alpha}, Objective Function = {obj_func}, Configuration = {opt_type}\n")
            report_file.write(f"  Best Configuration: N = {N}\n")
            report_file.write(f"  Objective Value: {objective_value:.6f}\n")
            report_file.write(f"  Vortex Parameters:\n")
            for n in range(N):
                report_file.write(f"    Vortex {n+1}: A = {result['params']['A'][n]:.4f}, phi = {result['params']['phi'][n]:.4f}, l = {result['params']['l'][n]}\n")
            report_file.write('\n')

    logging.info(f"Report generated: {report_filename}")

if __name__ == "__main__":
    run_parameter_sweep()

