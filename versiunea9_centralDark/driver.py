# driver.py

# Import necessary libraries for numerical computations, plotting, optimization, and system monitoring.

import numpy as np  # NumPy is essential for numerical operations, especially for handling arrays and mathematical functions.
import matplotlib.pyplot as plt  # Matplotlib's pyplot is used for creating static, interactive, and animated visualizations.
from matplotlib.colors import LogNorm  # LogNorm is used for logarithmic normalization of colors in plots, useful for displaying a wide range of intensity values.
from optimize_vortices import optimize_vortices  # Custom module containing the vortex optimization function.
import multiprocessing  # Allows the program to create multiple processes, leveraging multiple CPU cores for parallel computations.
import psutil  # Provides an interface for retrieving information on running processes and system utilization (CPU, memory, etc.).
import logging  # Facilitates logging of information, warnings, and errors to a file or other output streams.
import os  # Offers a way of using operating system dependent functionality, such as checking file paths or environment variables.

# Set up logging configuration to record the progress and any issues during execution.
logging.basicConfig(
    filename='driver.log',  # Specifies the log file name.
    level=logging.INFO,  # Sets the logging level to INFO, capturing informational messages and above (WARNING, ERROR, etc.).
    format='%(asctime)s %(message)s'  # Defines the format of log messages, including the timestamp and the actual message.
)

def run_parameter_sweep():
    """
    Executes a comprehensive optimization sweep over various parameters to explore optimal vortex configurations.

    This function systematically varies the number of vortices (N), beam width parameters (alpha), and 
    objective functions to identify the best-performing configurations under different scenarios. Both twin 
    (symmetric) and non-twin (asymmetric) vortex arrangements are considered.

    Steps Involved:
    1. Define the range of parameters to explore.
    2. Iterate over each combination of parameters.
    3. Perform optimization for both twin and non-twin configurations.
    4. Log the results and generate corresponding intensity distribution plots.
    5. Compile all results into a comprehensive report.
    """
    # Define the range of parameters for the optimization sweep.

    N_values = range(6, 9)  # Number of vortices, ranging from 6 to 8 inclusive.
    alpha_values = [0.5, 1.0, 1.5]  # Beam width parameters, influencing the spread of the beam.
    P_total = 1.0  # Total power constraint for the system, ensuring energy conservation.
    r_ring_start = 1.0  # Starting radius of the inner ring where vortices are placed.
    r_ring_end = 3.0  # Ending radius of the inner ring.
    r_peripheral_start = 5.0  # Starting radius of the peripheral region beyond the inner ring.
    r_max = 10.0  # Maximum radial distance considered for calculations, defining the plot boundaries.
    l_bounds_range = (-5, 5)  # Range for topological charges (l), defining the number of phase twists.
    computational_limit = 4.0  # Memory limit in GB to prevent excessive memory usage during computations.

    # Define the set of objective functions to evaluate, including a multi-objective function.
    objective_functions = ['ratio', 'difference', 'multi']  # 'ratio' assesses intensity ratios, 'difference' measures intensity deviations, 'multi' combines multiple criteria.

    # Initialize a list to store all optimization results for later analysis.
    results = []

    # Assess the available computational resources to ensure the program doesn't exceed memory limits.
    num_cores = multiprocessing.cpu_count()  # Retrieves the number of available CPU cores for potential parallel processing.
    available_memory = psutil.virtual_memory().available / (1024 ** 3)  # Converts available memory from bytes to gigabytes.
    logging.info(f"Available CPU cores: {num_cores}")  # Logs the number of CPU cores.
    logging.info(f"Available memory: {available_memory:.2f} GB")  # Logs the amount of available memory.

    # Iterate over each beam width parameter (alpha).
    for alpha in alpha_values:
        # Iterate over each number of vortices (N).
        for N in N_values:
            # Iterate over each objective function type.
            for obj_func in objective_functions:
                # Begin optimization for Twin Vortices configuration.
                logging.info(
                    f"Running Twin Vortices Optimization for N = {N}, alpha = {alpha}, Objective = {obj_func}"
                )
                # Call the optimize_vortices function with Twin configuration.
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
                    twin=True  # Indicates that the vortices are in Twin (symmetric) configuration.
                )
                # Check if optimization was successful (params_opt is not None).
                if params_opt:
                    # Create a dictionary to store the optimization results.
                    result = {
                        'N': N,
                        'alpha': alpha,
                        'params': params_opt,
                        'objective_value': objective_value,
                        'type': 'Twins',  # Specifies the configuration type.
                        'objective_function': obj_func
                    }
                    results.append(result)  # Append the result to the results list.
                    # Generate and save the intensity distribution plot for this configuration.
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
                    # Log a warning if Twin Vortices optimization failed.
                    logging.warning(
                        f"Twin Vortices Optimization failed for N = {N}, alpha = {alpha}, Objective = {obj_func}"
                    )

                # Begin optimization for Non-Twin Vortices configuration.
                logging.info(
                    f"Running Non-Twin Vortices Optimization for N = {N}, alpha = {alpha}, Objective = {obj_func}"
                )
                # Call the optimize_vortices function with Non-Twin configuration.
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
                    twin=False  # Indicates that the vortices are in Non-Twin (asymmetric) configuration.
                )
                # Check if optimization was successful (params_opt_nt is not None).
                if params_opt_nt:
                    # Create a dictionary to store the optimization results.
                    result_nt = {
                        'N': N,
                        'alpha': alpha,
                        'params': params_opt_nt,
                        'objective_value': objective_value_nt,
                        'type': 'Non-Twins',  # Specifies the configuration type.
                        'objective_function': obj_func
                    }
                    results.append(result_nt)  # Append the result to the results list.
                    # Generate and save the intensity distribution plot for this configuration.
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
                    # Log a warning if Non-Twin Vortices optimization failed.
                    logging.warning(
                        f"Non-Twin Vortices Optimization failed for N = {N}, alpha = {alpha}, Objective = {obj_func}"
                    )

    # After completing all optimizations, generate a comprehensive report of the results.
    generate_report(results)

def plot_results(N, params_opt, alpha, r_ring_start, r_ring_end, r_peripheral_start, r_max, twin=True, objective_function='ratio'):
    """
    Generates and saves the intensity distribution plot for a given vortex configuration.

    This function reconstructs the electric field based on optimized vortex parameters, computes the total intensity, 
    and visualizes it using a logarithmic scale to accommodate a wide range of intensity values. Additionally, 
    it overlays concentric circles to denote specific regions and annotates them for clarity.

    Parameters:
    - N (int): Number of vortices in the configuration.
    - params_opt (dict): Dictionary containing optimized parameters:
        - 'A' (list of float): Amplitudes of each vortex.
        - 'phi' (list of float): Phases of each vortex.
        - 'l' (list of int): Topological charges of each vortex.
    - alpha (float): Beam width parameter, influencing the beam's spread.
    - r_ring_start (float): Starting radius of the inner ring where vortices are placed.
    - r_ring_end (float): Ending radius of the inner ring.
    - r_peripheral_start (float): Starting radius of the peripheral region beyond the inner ring.
    - r_max (float): Maximum radial distance considered for plotting.
    - twin (bool): Indicates whether the configuration is Twin (symmetric) or Non-Twin (asymmetric).
    - objective_function (str): Type of objective function used ('ratio', 'difference', or 'multi').

    Process:
    1. Reconstruct the total electric field by summing contributions from all vortices.
    2. Calculate the total intensity distribution.
    3. Plot the intensity distribution using a logarithmic color scale.
    4. Overlay concentric circles to denote specific regions.
    5. Annotate the regions with descriptive labels.
    6. Save the plot with a descriptive filename.

    Note:
    - The function ensures that annotations do not overlap by applying vertical offsets.
    - A semi-transparent black background is used for annotations to enhance readability.
    """
    # Define the resolution of the grid for plotting.
    num_r = 300  # Number of radial points.
    num_theta = 300  # Number of angular points.

    # Create linearly spaced arrays for radial and angular coordinates.
    r = np.linspace(0, r_max, num_r)  # Radial positions from 0 to r_max.
    theta = np.linspace(0, 2 * np.pi, num_theta)  # Angular positions from 0 to 2π radians.

    # Create a meshgrid for polar coordinates to facilitate vectorized computations.
    R, Theta = np.meshgrid(r, theta)  # R: radial coordinates, Theta: angular coordinates.

    # Initialize the total electric field as a complex array filled with zeros.
    E_tot = np.zeros_like(R, dtype=complex)

    # Iterate over each vortex to reconstruct its contribution to the total electric field.
    for n in range(N):
        A = params_opt['A'][n]  # Amplitude of the nth vortex.
        phi = params_opt['phi'][n]  # Phase of the nth vortex.
        l = params_opt['l'][n]  # Topological charge of the nth vortex.

        # Determine the radial component based on the topological charge.
        if l == 0:
            radial_component = np.ones_like(R)  # For l=0, the radial component is uniform.
        else:
            # For l ≠ 0, the radial component scales with r^|l|.
            # To avoid division by zero, set radial_component to 0 where R=0.
            radial_component = np.where((l != 0) & (R != 0), R ** abs(l), 0.0)

        # Compute the electric field of the nth vortex using the provided formula.
        E = A * radial_component * np.exp(-alpha * R ** 2) * np.exp(1j * (l * Theta + phi))

        # Add the contribution of the nth vortex to the total electric field.
        E_tot += E

    # Calculate the total intensity by taking the squared magnitude of the electric field.
    I_tot = np.abs(E_tot) ** 2

    # Initialize the plot with specified figure size.
    plt.figure(figsize=(8, 6))  # 8 inches wide by 6 inches tall.

    epsilon = 1e-12  # A small constant to prevent taking log(0).
    I_tot += epsilon  # Ensure all intensity values are positive and non-zero.

    # Create a filled contour plot of the intensity distribution using a logarithmic color scale.
    contour = plt.contourf(
        R * np.cos(Theta),  # Convert polar coordinates to Cartesian for x-axis.
        R * np.sin(Theta),  # Convert polar coordinates to Cartesian for y-axis.
        I_tot,  # Intensity values to plot.
        levels=100,  # Number of contour levels.
        cmap='inferno',  # Color map for intensity visualization.
        norm=LogNorm(vmin=I_tot.min(), vmax=I_tot.max())  # Logarithmic normalization for colors.
    )

    # Add a colorbar to the plot to indicate intensity levels.
    cbar = plt.colorbar(contour, label='Intensity (log scale)')

    # Define the configuration type for the plot title based on the 'twin' parameter.
    config_type = 'Twin Vortices' if twin else 'Non-Twin Vortices'

    # Capitalize the first letter of the objective function for display purposes.
    obj_func = objective_function.capitalize()

    # Set the plot title with relevant configuration details.
    plt.title(
        f'Intensity Distribution for N = {N}, α = {alpha}, {config_type}, Objective = {obj_func}', 
        color='white'  # Set title color to white for visibility against dark backgrounds.
    )

    # Label the x and y axes.
    plt.xlabel('x')  # x-axis label.
    plt.ylabel('y')  # y-axis label.

    # Ensure that the plot has equal scaling for both axes to maintain aspect ratio.
    plt.axis('equal')  # Prevents distortion by setting the same scaling on both axes.

    # Adjust the layout to fit all elements neatly within the figure area.
    plt.tight_layout()

    # Create and add concentric circles to denote specific regions (inner ring, peripheral start, etc.).
    circle1 = plt.Circle(
        (0, 0),  # Center of the circle at origin.
        r_ring_start,  # Radius of the inner ring start.
        color='white',  # Circle color.
        linestyle='--',  # Dashed line style.
        fill=False,  # Do not fill the circle.
        linewidth=1  # Thickness of the circle line.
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

    # Add the circles to the current axes of the plot.
    plt.gca().add_artist(circle1)
    plt.gca().add_artist(circle2)
    plt.gca().add_artist(circle3)

    # Define annotations with their respective positions and text labels.
    annotations = [
        {
            'text': 'Inner Ring Start',  # Label for the starting radius of the inner ring.
            'radius': r_ring_start + 0.1,  # Position slightly outside the inner ring start.
            'theta': 0,  # Angle in radians (0 radians corresponds to the positive x-axis).
            'offset': 0.1  # Vertical offset to stack annotations vertically and prevent overlap.
        },
        {
            'text': 'Inner Ring End',  # Label for the ending radius of the inner ring.
            'radius': r_ring_end + 0.1,  # Position slightly outside the inner ring end.
            'theta': 0,
            'offset': -0.1  # Negative offset to place the label below the previous one.
        },
        {
            'text': 'Peripheral Start',  # Label for the starting radius of the peripheral region.
            'radius': r_peripheral_start + 0.1,  # Position slightly outside the peripheral start.
            'theta': 0,
            'offset': -0.3  # Further negative offset to stack below the previous labels.
        }
    ]

    # Iterate over each annotation to place them on the plot with proper positioning.
    for anno in annotations:
        # Convert polar coordinates (radius and theta) to Cartesian coordinates (x, y).
        x = anno['radius'] * np.cos(anno['theta'])  # x-coordinate.
        y = anno['radius'] * np.sin(anno['theta']) + anno['offset']  # y-coordinate with vertical offset.

        # Add the text annotation to the plot.
        plt.text(
            x,  # x-position of the text.
            y,  # y-position of the text.
            anno['text'],  # Text label.
            color='white',  # Text color for visibility.
            fontsize=8,  # Font size.
            ha='left',  # Horizontal alignment of the text ('left' aligns text to the right of (x, y)).
            va='center',  # Vertical alignment of the text ('center' centers text vertically at (x, y)).
            bbox=dict(
                facecolor='black',  # Background color of the text box.
                alpha=0.5,  # Transparency level of the text box.
                edgecolor='none',  # No border around the text box.
                pad=1  # Padding around the text within the box.
            )
        )

    # Determine the type of configuration for the filename based on the 'twin' parameter.
    plot_type = 'twins' if twin else 'non_twins'

    # Create a descriptive filename for the plot, incorporating configuration details.
    plot_filename = f'intensity_{plot_type}_N{N}_alpha{alpha}_{objective_function}.png'

    # Save the generated plot to a file with high resolution and appropriate background color.
    plt.savefig(
        plot_filename,  # Filename determined above.
        dpi=300,  # Dots per inch for high-resolution output.
        bbox_inches='tight',  # Trims extra whitespace around the figure.
        facecolor='black'  # Sets the background color of the saved figure to black for consistency with annotations.
    )

    # Close the plot to free up memory and prevent display in non-interactive environments.
    plt.close()

def generate_report(results):
    """
    Compiles a comprehensive optimization report based on the collected results.

    This function writes detailed information about each optimization run to a text file, 
    including the configuration parameters and the optimized vortex parameters. It also 
    identifies and highlights the best results for each unique configuration based on 
    objective values.

    Parameters:
    - results (list of dict): A list containing dictionaries of optimization results.
      Each dictionary includes:
        - 'N' (int): Number of vortices.
        - 'alpha' (float): Beam width parameter.
        - 'params' (dict): Optimized parameters ('A', 'phi', 'l').
        - 'objective_value' (float): Value of the objective function post-optimization.
        - 'type' (str): Configuration type ('Twins' or 'Non-Twins').
        - 'objective_function' (str): Type of objective function used.
    """
    # Define the filename for the optimization report.
    report_filename = 'optimization_report.txt'

    # Open the report file in write mode to start fresh.
    with open(report_filename, 'w') as report_file:
        report_file.write('Optimization Report\n')  # Header for the report.
        report_file.write('===================\n\n')  # Underline for the header.

        # Iterate over each optimization result to document it.
        for result in results:
            N = result['N']  # Number of vortices.
            alpha = result['alpha']  # Beam width parameter.
            params = result['params']  # Optimized parameters.
            objective_value = result['objective_value']  # Objective function value.
            optimization_type = result['type']  # 'Twins' or 'Non-Twins'.
            objective_function = result['objective_function']  # Type of objective function.

            # Write a summary line for each optimization run.
            report_file.write(
                f"{optimization_type} Optimization - N = {N}, alpha = {alpha}, Objective Function = {objective_function}\n"
            )
            report_file.write(f"Objective Value: {objective_value:.6f}\n")  # Detailed objective value.

            # Iterate over each vortex to document its optimized parameters.
            for n in range(N):
                report_file.write(f"  Vortex {n+1}:\n")  # Vortex number (1-based indexing).
                report_file.write(f"    Amplitude (A): {params['A'][n]:.4f}\n")  # Amplitude with 4 decimal precision.
                report_file.write(f"    Phase (phi): {params['phi'][n]:.4f}\n")  # Phase with 4 decimal precision.
                report_file.write(f"    Topological charge (l): {params['l'][n]}\n")  # Topological charge as integer.
            report_file.write('\n')  # Blank line for readability between runs.

    # After documenting all runs, identify and highlight the best results for each unique configuration.
    best_results = {}  # Dictionary to store the best result for each (alpha, objective_function, type) key.

    for result in results:
        # Create a unique key based on alpha, objective function, and configuration type.
        key = (result['alpha'], result['objective_function'], result['type'])

        # If the key is not in best_results, add the current result as the best.
        if key not in best_results:
            best_results[key] = result
        else:
            # Compare objective values to determine if the current result is better.
            # Assuming more negative objective values are better for all objective functions.
            if result['objective_value'] < best_results[key]['objective_value']:
                best_results[key] = result

    # Append the best results section to the report file.
    with open(report_filename, 'a') as report_file:
        report_file.write('Best Results for Each Configuration:\n')  # Header for best results.
        report_file.write('===================================\n\n')  # Underline for the header.

        # Iterate over each best result and document it.
        for key, result in best_results.items():
            alpha, obj_func, opt_type = key  # Unpack the key tuple.
            N = result['N']  # Number of vortices.
            objective_value = result['objective_value']  # Objective function value.

            # Write the best configuration details.
            report_file.write(f"Alpha = {alpha}, Objective Function = {obj_func}, Configuration = {opt_type}\n")
            report_file.write(f"  Best Configuration: N = {N}\n")
            report_file.write(f"  Objective Value: {objective_value:.6f}\n")
            report_file.write(f"  Vortex Parameters:\n")

            # Iterate over each vortex in the best configuration to document parameters.
            for n in range(N):
                report_file.write(
                    f"    Vortex {n+1}: A = {result['params']['A'][n]:.4f}, phi = {result['params']['phi'][n]:.4f}, l = {result['params']['l'][n]}\n"
                )
            report_file.write('\n')  # Blank line for readability between best results.

    # Log the completion of the report generation.
    logging.info(f"Report generated: {report_filename}")

if __name__ == "__main__":
    """
    The main entry point of the script. When executed, it initiates the parameter sweep 
    to perform multiple optimizations across defined configurations and objective functions.
    """
    run_parameter_sweep()

