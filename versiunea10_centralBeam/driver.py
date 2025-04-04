# driver.py

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from optimize_vortices import optimize_vortices
import multiprocessing
import psutil
import logging
import os

# Set up logging configuration to record the driver progress and issues.
logging.basicConfig(
    filename='driver.log',
    level=logging.INFO,
    format='%(asctime)s %(message)s'
)

def run_parameter_sweep():
    """
    Runs the optimization sweep over different numbers of vortices and beam width parameters.
    Performs both Twin and Non-Twin vortices optimizations with multiple objective functions,
    including the new 'central_max_ring_min' objective to enhance central beam and form dark ring.
    """
    # Define parameter ranges.
    N_values = range(6, 11)  # Starting from 6 to align with minimal symmetry considerations.
    alpha_values = [0.5, 1.0, 1.5]  # Beam width parameters.
    P_total = 1.0  # Total power constraint.
    r_ring_start = 3.0  # Start radius of the inner ring (adjusted based on desired ring size).
    r_ring_end = 5.0  # End radius of the inner ring.
    r_peripheral_start = 6.0  # Start radius of the peripheral region (for potential further expansions).
    r_max = 10.0  # Maximum radial distance for calculations.
    l_bounds_range = (1, 3)  # Adjusted range for topological charges (start from 1 for constructive interference).
    computational_limit = 4.0  # GB of memory to limit computations.

    # Define objective functions, including the new 'central_max_ring_min'.
    objective_functions = ['central_max_ring_min', 'multi', 'ratio', 'difference']

    # Prepare to store results.
    results = []

    # Evaluate computational resources.
    num_cores = multiprocessing.cpu_count()
    available_memory = psutil.virtual_memory().available / (1024 ** 3)  # in GB
    logging.info(f"Available CPU cores: {num_cores}")
    logging.info(f"Available memory: {available_memory:.2f} GB")

    # Iterate over beam width parameters.
    for alpha in alpha_values:
        # Iterate over number of vortices.
        for N in N_values:
            # Iterate over objective functions.
            for obj_func in objective_functions:
                # Twin Vortices Optimization.
                logging.info(
                    f"Running Twin Vortices Optimization for N = {N}, alpha = {alpha}, Objective = {obj_func}"
                )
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
                    # Generate intensity distribution plots.
                    plot_results(
                        N,
                        params_opt,
                        alpha,
                        r_ring_start,
                        r_ring_end,
                        r_peripheral_start,
                        r_max,
                        twin=True,
                        objective_function=obj_func
                    )
                else:
                    logging.warning(
                        f"Twin Vortices Optimization failed for N = {N}, alpha = {alpha}, Objective = {obj_func}"
                    )

                # Non-Twin Vortices Optimization.
                logging.info(
                    f"Running Non-Twin Vortices Optimization for N = {N}, alpha = {alpha}, Objective = {obj_func}"
                )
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
                    # Generate intensity distribution plots.
                    plot_results(
                        N,
                        params_opt_nt,
                        alpha,
                        r_ring_start,
                        r_ring_end,
                        r_peripheral_start,
                        r_max,
                        twin=False,
                        objective_function=obj_func
                    )
                else:
                    logging.warning(
                        f"Non-Twin Vortices Optimization failed for N = {N}, alpha = {alpha}, Objective = {obj_func}"
                    )

    # Generate comprehensive optimization report.
    generate_report(results)

def plot_results(
    N,
    params_opt,
    alpha,
    r_ring_start,
    r_ring_end,
    r_peripheral_start,
    r_max,
    twin=True,
    objective_function='central_max_ring_min'
):
    """
    Generates and saves the intensity distribution plot for a given vortex configuration.
    
    Parameters:
    - N (int): Number of vortices.
    - params_opt (dict): Optimized parameters ('A', 'phi', 'l').
    - alpha (float): Beam width parameter.
    - r_ring_start (float): Start radius of the inner ring.
    - r_ring_end (float): End radius of the inner ring.
    - r_peripheral_start (float): Start radius of the peripheral region.
    - r_max (float): Maximum radial distance for calculations.
    - twin (bool): Indicates if the configuration is Twin (symmetric).
    - objective_function (str): Type of objective function used.
    
    Process:
    1. Reconstruct the total electric field based on optimized parameters.
    2. Calculate the intensity distribution.
    3. Plot the intensity distribution using logarithmic normalization.
    4. Overlay concentric circles to denote specific regions.
    5. Annotate regions for clarity.
    6. Save the plot with a descriptive filename.
    """
    # Define the resolution of the grid.
    num_r = 300
    num_theta = 300
    r = np.linspace(0, r_max, num_r)
    theta = np.linspace(0, 2 * np.pi, num_theta)
    R, Theta = np.meshgrid(r, theta)

    # Initialize the total electric field.
    E_tot = np.zeros_like(R, dtype=complex)
    for n in range(N):
        A = params_opt['A'][n]
        phi = params_opt['phi'][n]
        l = params_opt['l'][n]

        # Compute the radial component.
        if l == 0:
            radial_component = np.ones_like(R)
        else:
            radial_component = np.where((l != 0) & (R != 0), R ** abs(l), 0.0)

        # Compute the electric field for the nth vortex.
        E = A * radial_component * np.exp(-alpha * R ** 2) * np.exp(1j * (l * Theta + phi))
        E_tot += E

    # Calculate the intensity distribution.
    I_tot = np.abs(E_tot) ** 2

    # Initialize the plot.
    plt.figure(figsize=(8, 6))
    epsilon = 1e-12  # Prevent log(0) by adding a small constant.
    I_tot += epsilon

    # Create a contour plot with logarithmic normalization.
    contour = plt.contourf(
        R * np.cos(Theta),
        R * np.sin(Theta),
        I_tot,
        levels=100,
        cmap='inferno',
        norm=LogNorm(vmin=I_tot.min(), vmax=I_tot.max())
    )
    cbar = plt.colorbar(contour, label='Intensity (log scale)')

    # Define configuration type for the plot title.
    config_type = 'Twin Vortices' if twin else 'Non-Twin Vortices'
    obj_func = objective_function.replace('_', ' ').capitalize()

    # Set the plot title with relevant details.
    plt.title(
        f'Intensity Distribution for N = {N}, α = {alpha}, {config_type}, Objective = {obj_func}',
        color='white'
    )
    plt.xlabel('x')
    plt.ylabel('y')
    plt.axis('equal')
    plt.tight_layout()

    # Overlay concentric circles to denote specific regions.
    circle1 = plt.Circle(
        (0, 0),
        r_ring_start,
        color='white',
        linestyle='--',
        fill=False,
        linewidth=1
    )
    circle2 = plt.Circle(
        (0, 0),
        r_ring_end,
        color='white',
        linestyle='--',
        fill=False,
        linewidth=1
    )
    circle3 = plt.Circle(
        (0, 0),
        r_peripheral_start,
        color='white',
        linestyle='--',
        fill=False,
        linewidth=1
    )
    plt.gca().add_artist(circle1)
    plt.gca().add_artist(circle2)
    plt.gca().add_artist(circle3)

    # Define annotations with vertical offsets to prevent overlapping.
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

    # Define the plot type for the filename.
    plot_type = 'twins' if twin else 'non_twins'

    # Create a descriptive filename.
    plot_filename = f'intensity_{plot_type}_N{N}_alpha{alpha}_{objective_function}.png'

    # Save the plot with high resolution and appropriate background color.
    plt.savefig(
        plot_filename,
        dpi=300,
        bbox_inches='tight',
        facecolor='black'
    )
    plt.close()

def generate_report(results):
    """
    Generates a comprehensive optimization report and highlights the best results.
    
    Parameters:
    - results (list of dict): List containing optimization results.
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
            report_file.write(
                f"{optimization_type} Optimization - N = {N}, alpha = {alpha}, Objective Function = {objective_function}\n"
            )
            report_file.write(f"Objective Value: {objective_value:.6f}\n")
            for n in range(N):
                report_file.write(f"  Vortex {n+1}:\n")
                report_file.write(f"    Amplitude (A): {params['A'][n]:.4f}\n")
                report_file.write(f"    Phase (phi): {params['phi'][n]:.4f}\n")
                report_file.write(f"    Topological charge (l): {params['l'][n]}\n")
            report_file.write('\n')

    # Identify the best results based on objective values.
    best_results = {}
    for result in results:
        key = (result['alpha'], result['objective_function'], result['type'])
        if key not in best_results:
            best_results[key] = result
        else:
            # For 'central_max_ring_min', lower objective value is better.
            if result['objective_value'] < best_results[key]['objective_value']:
                best_results[key] = result

    with open(report_filename, 'a') as report_file:
        report_file.write('Best Results for Each Configuration:\n')
        report_file.write('===================================\n\n')
        for key, result in best_results.items():
            alpha, obj_func, opt_type = key
            N = result['N']
            objective_value = result['objective_value']
            report_file.write(
                f"Alpha = {alpha}, Objective Function = {obj_func}, Configuration = {opt_type}\n"
            )
            report_file.write(f"  Best Configuration: N = {N}\n")
            report_file.write(f"  Objective Value: {objective_value:.6f}\n")
            report_file.write(f"  Vortex Parameters:\n")
            for n in range(N):
                report_file.write(
                    f"    Vortex {n+1}: A = {result['params']['A'][n]:.4f}, phi = {result['params']['phi'][n]:.4f}, l = {result['params']['l'][n]}\n"
                )
            report_file.write('\n')

    logging.info(f"Report generated: {report_filename}")

def plot_results(
    N,
    params_opt,
    alpha,
    r_ring_start,
    r_ring_end,
    r_peripheral_start,
    r_max,
    twin=True,
    objective_function='central_max_ring_min'
):
    """
    Generates and saves the intensity distribution plot for a given vortex configuration.
    
    Parameters:
    - N (int): Number of vortices.
    - params_opt (dict): Optimized parameters ('A', 'phi', 'l').
    - alpha (float): Beam width parameter.
    - r_ring_start (float): Start radius of the inner ring.
    - r_ring_end (float): End radius of the inner ring.
    - r_peripheral_start (float): Start radius of the peripheral region.
    - r_max (float): Maximum radial distance for calculations.
    - twin (bool): Indicates if the configuration is Twin (symmetric).
    - objective_function (str): Type of objective function used.
    
    Process:
    1. Reconstruct the total electric field based on optimized parameters.
    2. Calculate the intensity distribution.
    3. Plot the intensity distribution using logarithmic normalization.
    4. Overlay concentric circles to denote specific regions.
    5. Annotate regions for clarity.
    6. Save the plot with a descriptive filename.
    """
    # Define the resolution of the grid.
    num_r = 300
    num_theta = 300
    r = np.linspace(0, r_max, num_r)
    theta = np.linspace(0, 2 * np.pi, num_theta)
    R, Theta = np.meshgrid(r, theta)

    # Initialize the total electric field.
    E_tot = np.zeros_like(R, dtype=complex)
    for n in range(N):
        A = params_opt['A'][n]
        phi = params_opt['phi'][n]
        l = params_opt['l'][n]

        # Compute the radial component.
        if l == 0:
            radial_component = np.ones_like(R)
        else:
            radial_component = np.where((l != 0) & (R != 0), R ** abs(l), 0.0)

        # Compute the electric field for the nth vortex.
        E = A * radial_component * np.exp(-alpha * R ** 2) * np.exp(1j * (l * Theta + phi))
        E_tot += E

    # Calculate the intensity distribution.
    I_tot = np.abs(E_tot) ** 2

    # Initialize the plot.
    plt.figure(figsize=(8, 6))
    epsilon = 1e-12  # Prevent log(0) by adding a small constant.
    I_tot += epsilon

    # Create a contour plot with logarithmic normalization.
    contour = plt.contourf(
        R * np.cos(Theta),
        R * np.sin(Theta),
        I_tot,
        levels=100,
        cmap='inferno',
        norm=LogNorm(vmin=I_tot.min(), vmax=I_tot.max())
    )
    cbar = plt.colorbar(contour, label='Intensity (log scale)')

    # Define configuration type for the plot title.
    config_type = 'Twin Vortices' if twin else 'Non-Twin Vortices'
    obj_func = objective_function.replace('_', ' ').capitalize()

    # Set the plot title with relevant details.
    plt.title(
        f'Intensity Distribution for N = {N}, α = {alpha}, {config_type}, Objective = {obj_func}',
        color='white'
    )
    plt.xlabel('x')
    plt.ylabel('y')
    plt.axis('equal')
    plt.tight_layout()

    # Overlay concentric circles to denote specific regions.
    circle1 = plt.Circle(
        (0, 0),
        r_ring_start,
        color='white',
        linestyle='--',
        fill=False,
        linewidth=1
    )
    circle2 = plt.Circle(
        (0, 0),
        r_ring_end,
        color='white',
        linestyle='--',
        fill=False,
        linewidth=1
    )
    circle3 = plt.Circle(
        (0, 0),
        r_peripheral_start,
        color='white',
        linestyle='--',
        fill=False,
        linewidth=1
    )
    plt.gca().add_artist(circle1)
    plt.gca().add_artist(circle2)
    plt.gca().add_artist(circle3)

    # Define annotations with vertical offsets to prevent overlapping.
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

    # Define the plot type for the filename.
    plot_type = 'twins' if twin else 'non_twins'

    # Create a descriptive filename.
    plot_filename = f'intensity_{plot_type}_N{N}_alpha{alpha}_{objective_function}.png'

    # Save the plot with high resolution and appropriate background color.
    plt.savefig(
        plot_filename,
        dpi=300,
        bbox_inches='tight',
        facecolor='black'
    )
    plt.close()

def generate_report(results):
    """
    Generates a comprehensive optimization report and highlights the best results.
    
    Parameters:
    - results (list of dict): List containing optimization results.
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
            report_file.write(
                f"{optimization_type} Optimization - N = {N}, alpha = {alpha}, Objective Function = {objective_function}\n"
            )
            report_file.write(f"Objective Value: {objective_value:.6f}\n")
            for n in range(N):
                report_file.write(f"  Vortex {n+1}:\n")
                report_file.write(f"    Amplitude (A): {params['A'][n]:.4f}\n")
                report_file.write(f"    Phase (phi): {params['phi'][n]:.4f}\n")
                report_file.write(f"    Topological charge (l): {params['l'][n]}\n")
            report_file.write('\n')

    # Identify the best results based on objective values.
    best_results = {}
    for result in results:
        key = (result['alpha'], result['objective_function'], result['type'])
        if key not in best_results:
            best_results[key] = result
        else:
            # For 'central_max_ring_min', lower objective value is better.
            if result['objective_value'] < best_results[key]['objective_value']:
                best_results[key] = result

    with open(report_filename, 'a') as report_file:
        report_file.write('Best Results for Each Configuration:\n')
        report_file.write('===================================\n\n')
        for key, result in best_results.items():
            alpha, obj_func, opt_type = key
            N = result['N']
            objective_value = result['objective_value']
            report_file.write(
                f"Alpha = {alpha}, Objective Function = {obj_func}, Configuration = {opt_type}\n"
            )
            report_file.write(f"  Best Configuration: N = {N}\n")
            report_file.write(f"  Objective Value: {objective_value:.6f}\n")
            report_file.write(f"  Vortex Parameters:\n")
            for n in range(N):
                report_file.write(
                    f"    Vortex {n+1}: A = {result['params']['A'][n]:.4f}, phi = {result['params']['phi'][n]:.4f}, l = {result['params']['l'][n]}\n"
                )
            report_file.write('\n')

    logging.info(f"Report generated: {report_filename}")

if __name__ == "__main__":
    """
    The main entry point of the script. Initiates the parameter sweep to perform multiple optimizations 
    across defined configurations and objective functions, including the new 'central_max_ring_min' objective.
    """
    run_parameter_sweep()

