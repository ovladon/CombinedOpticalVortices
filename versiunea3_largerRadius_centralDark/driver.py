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
    # Define parameter ranges
    N_values = range(2, 6)  # Number of vortices from 2 to 5
    alpha_values = [0.5, 1.0, 1.5]  # Beam width parameters
    P_total = 1.0  # Total power constraint
    r_ring_start = 1.0
    r_ring_end = 3.0
    r_peripheral_start = 5.0  # Start of peripheral region
    r_max = 10.0  # Maximum radial distance
    l_bounds_range = (-3, 3)
    computational_limit = 4.0  # GB of memory to limit computations

    # Prepare to store results
    results = []

    # Evaluate computational resources
    num_cores = multiprocessing.cpu_count()
    available_memory = psutil.virtual_memory().available / (1024 ** 3)  # in GB
    logging.info("Available CPU cores: {}".format(num_cores))
    logging.info("Available memory: {:.2f} GB".format(available_memory))

    # Loop over parameters
    for alpha in alpha_values:
        for N in N_values:
            logging.info("Running optimization for N = {}, alpha = {}".format(N, alpha))
            params_opt, objective_value = optimize_vortices(
                N, r_ring_start, r_ring_end, r_peripheral_start, r_max, P_total, alpha, l_bounds_range, computational_limit
            )
            if params_opt:
                result = {
                    'N': N,
                    'alpha': alpha,
                    'params': params_opt,
                    'objective_value': objective_value
                }
                results.append(result)
                # Generate plots for each run
                plot_results(N, params_opt, alpha, r_ring_start, r_ring_end, r_peripheral_start, r_max)
            else:
                logging.warning("Optimization failed for N = {}, alpha = {}".format(N, alpha))

    # Generate comprehensive report
    generate_report(results)

def plot_results(N, params_opt, alpha, r_ring_start, r_ring_end, r_peripheral_start, r_max):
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
        # Avoid taking log of zero
        with np.errstate(divide='ignore', invalid='ignore'):
            radial_component = np.where(R != 0, R ** abs(l), 0)
        E = A * radial_component * np.exp(-alpha * R ** 2) * np.exp(1j * (l * Theta + phi))
        E_tot += E

    I_tot = np.abs(E_tot) ** 2

    # Plot intensity distribution with logarithmic scale
    plt.figure(figsize=(8, 6))
    plt.contourf(R * np.cos(Theta), R * np.sin(Theta), I_tot, levels=100,
                 cmap='inferno', norm=LogNorm())  # Use LogNorm()
    plt.colorbar(label='Intensity (log scale)')
    plt.title('Intensity Distribution for N = {}, alpha = {}'.format(N, alpha))
    plt.xlabel('x')
    plt.ylabel('y')
    plt.axis('equal')
    plt.tight_layout()

    # Draw circles to indicate regions
    circle1 = plt.Circle((0, 0), r_ring_start, color='white', linestyle='--', fill=False)
    circle2 = plt.Circle((0, 0), r_ring_end, color='white', linestyle='--', fill=False)
    circle3 = plt.Circle((0, 0), r_peripheral_start, color='white', linestyle='--', fill=False)
    plt.gca().add_artist(circle1)
    plt.gca().add_artist(circle2)
    plt.gca().add_artist(circle3)

    # Save plot
    plot_filename = 'intensity_N{}_alpha{}.png'.format(N, alpha)
    plt.savefig(plot_filename)
    plt.close()

def generate_report(results):
    report_filename = 'optimization_report.txt'
    with open(report_filename, 'w') as report_file:
        report_file.write('Optimization Report\n')
        report_file.write('===================\n\n')
        for result in results:
            N = result['N']
            alpha = result['alpha']
            params = result['params']
            objective_value = result['objective_value']
            report_file.write('N = {}, alpha = {}\n'.format(N, alpha))
            report_file.write('Objective Value: {:.6f}\n'.format(objective_value))
            for n in range(N):
                report_file.write('  Vortex {}:\n'.format(n+1))
                report_file.write('    Amplitude (A): {:.4f}\n'.format(params['A'][n]))
                report_file.write('    Phase (phi): {:.4f}\n'.format(params['phi'][n]))
                report_file.write('    Topological charge (l): {}\n'.format(params['l'][n]))
            report_file.write('\n')

    logging.info("Report generated: {}".format(report_filename))

if __name__ == "__main__":
    run_parameter_sweep()

