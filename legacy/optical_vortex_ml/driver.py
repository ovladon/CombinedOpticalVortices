# driver.py

"""
Optical Vortex Simulation Driver
===============================

This script orchestrates the optimization of multiple optical vortices across various parameter sets.
It manages the execution of optimizations, collects simulation data, calculates power requirements and
system efficiencies, and generates comprehensive reports. It ensures that each run's results are stored
in unique directories to prevent data overwriting.

Dependencies:
- numpy
- matplotlib
- optimize_vortices.py
- pandas
- logging
- os
- datetime
- tqdm

Author: Vlad Belciug
Date: 2024-10-17
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from optimize_vortices import optimize_vortices
import psutil
import logging
import os
import pandas as pd
from datetime import datetime
from tqdm import tqdm
import sys

# Configure logging to output to both file and console
logger = logging.getLogger()
logger.setLevel(logging.INFO)

# Create handlers
file_handler = logging.FileHandler('driver.log')
console_handler = logging.StreamHandler(sys.stdout)

# Set level for handlers
file_handler.setLevel(logging.INFO)
console_handler.setLevel(logging.INFO)

# Create formatter and add it to handlers
formatter = logging.Formatter('%(asctime)s %(levelname)s: %(message)s')
file_handler.setFormatter(formatter)
console_handler.setFormatter(formatter)

# Add handlers to the logger
logger.addHandler(file_handler)
logger.addHandler(console_handler)

def create_run_directory(base_dir='ml_runs'):
    """
    Creates a new run directory with a timestamp to store results of the current simulation run.

    Parameters:
    - base_dir (str): Base directory to store run folders.

    Returns:
    - run_dir (str): Path to the newly created run directory.
    """
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    run_dir = os.path.join(base_dir, f'run_{timestamp}')
    os.makedirs(run_dir, exist_ok=True)
    return run_dir

def plot_intensity_distribution(N, params_opt, beam_metrics, alpha, r_ring_start, r_ring_end, r_peripheral_start, r_max, twin, objective_type, run_dir):
    """
    Generates and saves the intensity distribution plot for a given vortex configuration.

    Parameters:
    - N (int): Number of vortices.
    - params_opt (dict): Optimized parameters {'A': [...], 'phi': [...], 'l': [...]}.
    - beam_metrics (dict): Beam propagation metrics {'power_required': ..., 'system_efficiency': ...}.
    - alpha (float): Beam width parameter.
    - r_ring_start (float): Start radius of the inner ring.
    - r_ring_end (float): End radius of the inner ring.
    - r_peripheral_start (float): Start radius of the peripheral region.
    - r_max (float): Maximum radial distance for calculations.
    - twin (bool): If True, use symmetric (Twin) configuration.
    - objective_type (str): Type of objective function used.
    - run_dir (str): Directory to save the plot.
    """

    # Define grid resolution
    num_r = 300
    num_theta = 300
    r = np.linspace(0, r_max, num_r)
    theta = np.linspace(0, 2 * np.pi, num_theta)
    R, Theta = np.meshgrid(r, theta)

    # Initialize total electric field
    E_tot = np.zeros_like(R, dtype=complex)

    # Sum contributions from all vortices
    for n in range(N):
        A = params_opt['A'][n]
        phi = params_opt['phi'][n]
        l = params_opt['l'][n]

        if l == 0:
            radial_component = np.ones_like(R)
        else:
            radial_component = np.where((l != 0) & (R != 0), R ** abs(l), 0.0)

        E = A * radial_component * np.exp(-alpha * R**2) * np.exp(1j * (l * Theta + phi))
        E_tot += E

    # Calculate intensity distribution
    I_tot = np.abs(E_tot) ** 2

    # Initialize plot
    plt.figure(figsize=(8, 6))
    epsilon = 1e-12  # Prevent log(0)
    I_tot += epsilon

    # Create contour plot with logarithmic normalization
    contour = plt.contourf(
        R * np.cos(Theta),
        R * np.sin(Theta),
        I_tot,
        levels=100,
        cmap='inferno',
        norm=LogNorm(vmin=I_tot.min(), vmax=I_tot.max())
    )
    cbar = plt.colorbar(contour, label='Intensity (log scale)')

    # Define configuration type for title
    config_type = 'Twin Vortices' if twin else 'Non-Twin Vortices'
    obj_func = objective_type.replace('_', ' ').capitalize()

    # Set plot title with beam metrics
    plt.title(
        f'Intensity Distribution for N = {N}, α = {alpha}, {config_type}, Objective = {obj_func}\n'
        f'Power Required: {beam_metrics["power_required"]:.4e} W, System Efficiency: {beam_metrics["system_efficiency"]:.4f}',
        color='white'
    )
    plt.xlabel('x (m)')
    plt.ylabel('y (m)')
    plt.axis('equal')
    plt.tight_layout()

    # Overlay concentric circles to denote specific regions
    circle1 = plt.Circle((0, 0), r_ring_start, color='white', linestyle='--', fill=False, linewidth=1)
    circle2 = plt.Circle((0, 0), r_ring_end, color='white', linestyle='--', fill=False, linewidth=1)
    circle3 = plt.Circle((0, 0), r_peripheral_start, color='white', linestyle='--', fill=False, linewidth=1)
    plt.gca().add_artist(circle1)
    plt.gca().add_artist(circle2)
    plt.gca().add_artist(circle3)

    # Define annotations with vertical offsets to prevent overlapping
    annotations = [
        {'text': 'Inner Ring Start', 'radius': r_ring_start + 0.1, 'theta': 0, 'offset': 0.1},
        {'text': 'Inner Ring End', 'radius': r_ring_end + 0.1, 'theta': 0, 'offset': -0.1},
        {'text': 'Peripheral Start', 'radius': r_peripheral_start + 0.1, 'theta': 0, 'offset': -0.3}
    ]

    for anno in annotations:
        x = anno['radius'] * np.cos(anno['theta'])
        y = anno['radius'] * np.sin(anno['theta']) + anno['offset']
        plt.text(
            x,
            y,
            anno['text'],
            color='white',
            fontsize=8,
            ha='left',
            va='center',
            bbox=dict(
                facecolor='black',
                alpha=0.5,
                edgecolor='none',
                pad=1
            )
        )

    # Define plot type for filename
    plot_type = 'twins' if twin else 'non_twins'

    # Create descriptive filename
    plot_filename = f'intensity_{plot_type}_N{N}_alpha{alpha}_rStart{r_ring_start}_rEnd{r_ring_end}_rPeripheral{r_peripheral_start}_{objective_type}.png'

    # Save plot with high resolution and appropriate background color
    try:
        plt.savefig(
            os.path.join(run_dir, plot_filename),
            dpi=300,
            bbox_inches='tight',
            facecolor='black'
        )
        logger.info(f"Saved intensity distribution plot to '{os.path.join(run_dir, plot_filename)}'.")
    except Exception as e:
        logger.error(f"Failed to save intensity distribution plot: {str(e)}")
    finally:
        plt.close()

def generate_report(results, run_dir):
    """
    Generates a comprehensive optimization report and highlights the best configurations.

    Parameters:
    - results (list of dict): List containing optimization results.
    - run_dir (str): Directory to save the report.
    """

    report_filename = os.path.join(run_dir, 'optimization_report.txt')
    try:
        with open(report_filename, 'w') as report_file:
            report_file.write('Optimization Report\n')
            report_file.write('===================\n\n')
            report_file.write('This report details the outcomes of optimizing multiple optical vortices to create a stable central beam with a surrounding dark ring. The system\'s ability to maintain beam integrity over 10,000 km was evaluated, including power requirements and system efficiencies.\n\n')

            for result in results:
                N = result['N']
                alpha = result['alpha']
                r_ring_start = result['r_ring_start']
                r_ring_end = result['r_ring_end']
                r_peripheral_start = result['r_peripheral_start']
                params = result['params_opt']
                beam_metrics = result['beam_metrics']
                optimization_type = result['type']
                objective_function = result['objective_function']

                report_file.write(f"{optimization_type} Optimization - N = {N}, alpha = {alpha}, Objective Function = {objective_function}\n")
                report_file.write(f"Arrangement Radii: r_ring_start = {r_ring_start} m, r_ring_end = {r_ring_end} m, r_peripheral_start = {r_peripheral_start} m\n")
                report_file.write(f"Beam Metrics:\n")
                report_file.write(f"  Power Required at Source: {beam_metrics['power_required']:.4e} W\n")
                report_file.write(f"  System Efficiency: {beam_metrics['system_efficiency']:.4f}\n")
                report_file.write(f"Vortex Parameters:\n")
                for n in range(N):
                    report_file.write(f"  Vortex {n+1}:\n")
                    report_file.write(f"    Amplitude (A): {params['A'][n]:.4f}\n")
                    report_file.write(f"    Phase (phi): {params['phi'][n]:.4f} radians\n")
                    report_file.write(f"    Topological Charge (l): {params['l'][n]}\n")
                report_file.write('\n')

        # Identify the best results based on system efficiency
        best_results = {}
        for result in results:
            key = (result['alpha'], result['objective_function'], result['type'], result['r_ring_start'], result['r_ring_end'], result['r_peripheral_start'])
            if key not in best_results:
                best_results[key] = result
            else:
                # Select the configuration with higher system efficiency
                if result['beam_metrics']['system_efficiency'] > best_results[key]['beam_metrics']['system_efficiency']:
                    best_results[key] = result

        with open(report_filename, 'a') as report_file:
            report_file.write('Best Results for Each Configuration:\n')
            report_file.write('===================================\n\n')
            for key, result in best_results.items():
                alpha, obj_func, opt_type, r_start, r_end, r_periph = key
                N = result['N']
                beam_metrics = result['beam_metrics']
                params = result['params_opt']

                report_file.write(f"Alpha = {alpha}, Objective Function = {obj_func}, Configuration = {opt_type}, Radii = [{r_start}, {r_end}, {r_periph}] m\n")
                report_file.write(f"  Best Configuration: N = {N}\n")
                report_file.write(f"  Beam Metrics:\n")
                report_file.write(f"    Power Required at Source: {beam_metrics['power_required']:.4e} W\n")
                report_file.write(f"    System Efficiency: {beam_metrics['system_efficiency']:.4f}\n")
                report_file.write(f"  Vortex Parameters:\n")
                for n in range(N):
                    report_file.write(f"    Vortex {n+1}:\n")
                    report_file.write(f"      Amplitude (A): {params['A'][n]:.4f}\n")
                    report_file.write(f"      Phase (phi): {params['phi'][n]:.4f} radians\n")
                    report_file.write(f"      Topological Charge (l): {params['l'][n]}\n")
                report_file.write('\n')

        logger.info(f"Report generated: {report_filename}")
    except Exception as e:
        logger.error(f"Failed to generate report: {e}")

def run_parameter_sweep():
    """
    Executes the optimization sweep across various parameter sets, performs optimizations, collects results,
    generates intensity distribution plots, and compiles a comprehensive report.
    """

    # Create a new run directory
    run_dir = create_run_directory()
    logger.info(f"Created new run directory: {run_dir}")

    # Define parameter ranges
    N_values = range(6, 11)  # Number of vortices: 6 to 10
    alpha_values = [0.5, 1.0, 1.5]  # Beam width parameters
    P_total = 1.0  # Total power constraint in Watts
    r_ring_start_values = [3.0, 4.0]  # Start radius of the inner ring in meters
    r_ring_end_values = [5.0, 6.0]  # End radius of the inner ring in meters
    r_peripheral_start_values = [6.0, 7.0]  # Start radius of the peripheral region in meters
    r_max = 10.0  # Maximum radial distance for calculations in meters
    l_bounds_range = (1, 3)  # Range for topological charges (1 to 3)
    computational_limit = 4.0  # GB of memory limit to prevent overloading

    # Define objective functions to explore
    objective_functions = ['central_max_ring_min']  # Currently supporting only multi-objective optimization

    # Prepare to store results
    results = []

    # Evaluate computational resources
    num_cores = psutil.cpu_count(logical=False)
    available_memory = psutil.virtual_memory().available / (1024 ** 3)  # GB
    logger.info(f"Available CPU cores: {num_cores}")
    logger.info(f"Available memory: {available_memory:.2f} GB")

    # Calculate total number of iterations for progress bar
    total_iterations = len(alpha_values) * len(r_ring_start_values) * len(r_ring_end_values) * len(r_peripheral_start_values) * len(N_values) * len(objective_functions)

    # Iterate over all combinations of parameters with a progress bar
    with tqdm(total=total_iterations, desc="Parameter Sweep Progress") as pbar:
        for alpha in alpha_values:
            for r_ring_start in r_ring_start_values:
                for r_ring_end in r_ring_end_values:
                    for r_peripheral_start in r_peripheral_start_values:
                        for N in N_values:
                            for obj_func in objective_functions:
                                # Twin Vortices Optimization
                                logger.info(
                                    f"Starting Twin Vortices Optimization - N: {N}, alpha: {alpha}, "
                                    f"r_ring_start: {r_ring_start}, r_ring_end: {r_ring_end}, "
                                    f"r_peripheral_start: {r_peripheral_start}, Objective: {obj_func}"
                                )
                                try:
                                    params_opt, beam_metrics = optimize_vortices(
                                        N=N,
                                        r_ring_start=r_ring_start,
                                        r_ring_end=r_ring_end,
                                        r_max=r_max,
                                        P_total=P_total,
                                        alpha=alpha,
                                        l_bounds_range=l_bounds_range,
                                        computational_limit=computational_limit,
                                        objective_type=obj_func,
                                        twin=True
                                    )
                                    if params_opt and beam_metrics:
                                        # Store the results
                                        result = {
                                            'N': N,
                                            'alpha': alpha,
                                            'r_ring_start': r_ring_start,
                                            'r_ring_end': r_ring_end,
                                            'r_peripheral_start': r_peripheral_start,
                                            'params_opt': params_opt,
                                            'beam_metrics': beam_metrics,
                                            'type': 'Twin',
                                            'objective_function': obj_func
                                        }
                                        results.append(result)

                                        # Generate and save intensity distribution plot
                                        plot_intensity_distribution(
                                            N=N,
                                            params_opt=params_opt,
                                            beam_metrics=beam_metrics,
                                            alpha=alpha,
                                            r_ring_start=r_ring_start,
                                            r_ring_end=r_ring_end,
                                            r_peripheral_start=r_peripheral_start,
                                            r_max=r_max,
                                            twin=True,
                                            objective_type=obj_func,
                                            run_dir=run_dir
                                        )
                                    else:
                                        logger.warning(
                                            f"Twin Vortices Optimization failed - N: {N}, alpha: {alpha}, "
                                            f"r_ring_start: {r_ring_start}, r_ring_end: {r_ring_end}, "
                                            f"r_peripheral_start: {r_peripheral_start}, Objective: {obj_func}"
                                        )
                                except Exception as e:
                                    logger.error(f"Error during Twin Vortices Optimization: {e}")
                                finally:
                                    pbar.update(1)

                                # Non-Twin Vortices Optimization
                                logger.info(
                                    f"Starting Non-Twin Vortices Optimization - N: {N}, alpha: {alpha}, "
                                    f"r_ring_start: {r_ring_start}, r_ring_end: {r_ring_end}, "
                                    f"r_peripheral_start: {r_peripheral_start}, Objective: {obj_func}"
                                )
                                try:
                                    params_opt_nt, beam_metrics_nt = optimize_vortices(
                                        N=N,
                                        r_ring_start=r_ring_start,
                                        r_ring_end=r_ring_end,
                                        r_max=r_max,
                                        P_total=P_total,
                                        alpha=alpha,
                                        l_bounds_range=l_bounds_range,
                                        computational_limit=computational_limit,
                                        objective_type=obj_func,
                                        twin=False
                                    )
                                    if params_opt_nt and beam_metrics_nt:
                                        # Store the results
                                        result_nt = {
                                            'N': N,
                                            'alpha': alpha,
                                            'r_ring_start': r_ring_start,
                                            'r_ring_end': r_ring_end,
                                            'r_peripheral_start': r_peripheral_start,
                                            'params_opt': params_opt_nt,
                                            'beam_metrics': beam_metrics_nt,
                                            'type': 'Non-Twin',
                                            'objective_function': obj_func
                                        }
                                        results.append(result_nt)

                                        # Generate and save intensity distribution plot
                                        plot_intensity_distribution(
                                            N=N,
                                            params_opt=params_opt_nt,
                                            beam_metrics=beam_metrics_nt,
                                            alpha=alpha,
                                            r_ring_start=r_ring_start,
                                            r_ring_end=r_ring_end,
                                            r_peripheral_start=r_peripheral_start,
                                            r_max=r_max,
                                            twin=False,
                                            objective_type=obj_func,
                                            run_dir=run_dir
                                        )
                                    else:
                                        logger.warning(
                                            f"Non-Twin Vortices Optimization failed - N: {N}, alpha: {alpha}, "
                                            f"r_ring_start: {r_ring_start}, r_ring_end: {r_ring_end}, "
                                            f"r_peripheral_start: {r_peripheral_start}, Objective: {obj_func}"
                                        )
                                except Exception as e:
                                    logger.error(f"Error during Non-Twin Vortices Optimization: {e}")
                                finally:
                                    pbar.update(1)

    # Generate a comprehensive optimization report
    generate_report(results, run_dir)

def main():
    """
    Main function to execute the parameter sweep and initiate optimizations.
    """
    logger.info("Starting parameter sweep for optical vortex optimization.")
    try:
        run_parameter_sweep()
        logger.info("Parameter sweep completed successfully.")
    except Exception as e:
        logger.error(f"An unexpected error occurred during the parameter sweep: {e}")

if __name__ == "__main__":
    main()

