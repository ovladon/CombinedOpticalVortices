import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from datetime import datetime
import itertools
import os
import pandas as pd
import multiprocessing
import psutil
import logging
from tqdm import tqdm
import shutil
from functools import partial
import concurrent.futures
import random

def setup_logging(run_dir):
    """
    Sets up logging to record optimization progress and issues.
    
    Parameters:
    - run_dir (str): Directory where the log file will be saved.
    """
    log_filename = os.path.join(run_dir, 'optimization.log')
    logging.basicConfig(
        filename=log_filename,
        level=logging.DEBUG,  # Capture all levels; adjust as needed
        format='%(asctime)s %(levelname)s: %(message)s'
    )
    # Also log to console
    console = logging.StreamHandler()
    console.setLevel(logging.INFO)  # Change to DEBUG for more detailed console logs
    formatter = logging.Formatter('%(asctime)s %(levelname)s: %(message)s')
    console.setFormatter(formatter)
    logging.getLogger('').addHandler(console)

def generate_vortex_field(x, y, x0, y0, A=1.0, l=1, alpha=0.1, phi=0.0):
    """
    Generates the complex electric field of a single optical vortex.

    Parameters:
    - x, y: 2D coordinate grids.
    - x0, y0: Position of the vortex center.
    - A: Amplitude of the vortex (controls intensity).
    - l: Topological charge (integer) defining the number of 2π phase twists.
    - alpha: Beam width parameter controlling the spread of the vortex.
    - phi: Initial phase of the vortex in radians.

    Returns:
    - E: Complex electric field of the vortex.
    """
    # Shift coordinates to vortex center
    X = x - x0
    Y = y - y0
    rho = np.sqrt(X**2 + Y**2) + 1e-12  # Added epsilon to prevent division by zero
    theta = np.arctan2(Y, X)

    # Define the electric field for the vortex
    E = A * (rho**abs(l)) * np.exp(-alpha * rho**2) * np.exp(1j * (l * theta + phi))
    return E

def evaluate_beam_structure(I, zones):
    """
    Evaluates how closely the intensity distribution I meets the desired beam structure.

    Parameters:
    - I: 2D numpy array representing the intensity distribution.
    - zones: Dictionary defining the radii for different zones.

    Returns:
    - score: A numerical score indicating the quality of the configuration (higher is better).
    - metrics: Dictionary containing average intensities for each zone.
    """
    # Create coordinate grids
    size = zones['size']
    x = np.linspace(-size/2, size/2, I.shape[0])
    y = np.linspace(-size/2, size/2, I.shape[1])
    X, Y = np.meshgrid(x, y)
    R = np.sqrt(X**2 + Y**2)

    metrics = {}
    # Calculate average intensity in each zone
    metrics['central'] = I[R <= zones['r1']].mean()
    metrics['gap'] = I[(R > zones['r1']) & (R <= zones['r2'])].mean()
    metrics['inner_lit'] = I[(R > zones['r2']) & (R <= zones['r3'])].mean()
    metrics['second_gap'] = I[(R > zones['r3']) & (R <= zones['r4'])].mean()
    metrics['outer_lit'] = I[R > zones['r4']].mean()

    # Desired intensity profiles (can be adjusted as needed)
    desired = {
        'central': 1.0,       # Desired average intensity for central beam
        'gap': 0.0,            # Desired average intensity for first dark ring
        'inner_lit': 0.8,      # Desired average intensity for inner lit ring
        'second_gap': 0.0,     # Desired average intensity for second dark ring
        'outer_lit': 0.8       # Desired average intensity for outer lit ring
    }

    # Calculate deviation from desired intensities
    deviation = {
        'central': abs(metrics['central'] - desired['central']),
        'gap': abs(metrics['gap'] - desired['gap']),
        'inner_lit': abs(metrics['inner_lit'] - desired['inner_lit']),
        'second_gap': abs(metrics['second_gap'] - desired['second_gap']),
        'outer_lit': abs(metrics['outer_lit'] - desired['outer_lit'])
    }

    # Define weights for each zone based on importance
    weights = {
        'central': 2.0,
        'gap': 3.0,
        'inner_lit': 2.0,
        'second_gap': 3.0,
        'outer_lit': 2.0
    }

    # Compute score: lower deviation leads to higher score
    score = 0.0
    for zone in deviation:
        score += weights[zone] * (1 / (1 + deviation[zone] + 1e-6))  # Inverse relation with epsilon

    return score, metrics

def save_plot(I, zones, params, metrics, plot_dir, filename, generate=True):
    """
    Saves the intensity distribution plot with annotations.

    Parameters:
    - I: 2D numpy array representing the intensity distribution.
    - zones: Dictionary defining the radii for different zones.
    - params: Dictionary of beam parameters.
    - metrics: Dictionary of computed metrics for each zone.
    - plot_dir: Directory where the plot will be saved.
    - filename: Name of the plot file.
    - generate (bool): Flag to determine whether to generate the plot.
    """
    if not generate:
        return

    size = zones['size']
    x = np.linspace(-size/2, size/2, I.shape[0])
    y = np.linspace(-size/2, size/2, I.shape[1])
    X, Y = np.meshgrid(x, y)

    plt.figure(figsize=(8, 6))
    plt.imshow(
        I,
        extent=[-size/2, size/2, -size/2, size/2],
        origin='lower',
        cmap='inferno',
        norm=LogNorm(vmin=I.min()+1e-3, vmax=I.max())
    )
    plt.colorbar(label='Intensity')

    # Plot concentric circles for zones
    for key in ['r1', 'r2', 'r3', 'r4']:
        circle = plt.Circle((0, 0), zones[key], color='white', linestyle='--', fill=False, linewidth=1)
        plt.gca().add_artist(circle)

    # Annotate zones
    annotations = {
        'Central Beam': zones['r1']/2,
        'First Dark Ring': (zones['r1'] + zones['r2'])/2,
        'Inner Lit Ring': (zones['r2'] + zones['r3'])/2,
        'Second Dark Ring': (zones['r3'] + zones['r4'])/2,
        'Outer Lit Ring': zones['r4'] + 0.5
    }

    for label, radius in annotations.items():
        plt.text(radius, 0, label, color='white', fontsize=8, ha='center', va='bottom')

    # Title with parameters and metrics
    plt.title(
        f"Beam Configuration:\n"
        f"N={params['N']}, R={params['R']}, A={params['A']}, l={params['l']}, alpha={params['alpha']}\n"
        f"Central Avg I={metrics['central']:.2f}, Gap Avg I={metrics['gap']:.3f}, "
        f"Inner Lit Avg I={metrics['inner_lit']:.2f}, Second Gap Avg I={metrics['second_gap']:.3f}, "
        f"Outer Lit Avg I={metrics['outer_lit']:.2f}"
    )
    plt.xlabel('x (arbitrary units)')
    plt.ylabel('y (arbitrary units)')
    plt.axis('equal')
    plt.tight_layout()

    # Save the plot
    filepath = os.path.join(plot_dir, filename)
    plt.savefig(filepath, dpi=300, bbox_inches='tight', facecolor='black')
    plt.close()

def generate_html_report(run_dir, df_valid, top_10):
    """
    Generates a comprehensive HTML report summarizing the optimization run.

    Parameters:
    - run_dir (str): Directory where the report will be saved.
    - df_valid (pd.DataFrame): DataFrame containing all valid configurations and their metrics.
    - top_10 (pd.DataFrame): DataFrame containing the top 10 most efficient configurations.
    """
    report_filename = os.path.join(run_dir, 'optimization_report.html')

    # Start HTML
    html_content = f"""
    <!DOCTYPE html>
    <html>
    <head>
        <title>Beam Optimization Report</title>
        <style>
            body {{ font-family: Arial, sans-serif; margin: 40px; background-color: #f4f4f4; }}
            h1, h2, h3 {{ color: #333; }}
            table {{ border-collapse: collapse; width: 100%; margin-bottom: 40px; }}
            th, td {{ border: 1px solid #ddd; padding: 8px; text-align: center; }}
            th {{ background-color: #4CAF50; color: white; }}
            tr:nth-child(even){{background-color: #f2f2f2;}}
            tr:hover {{background-color: #ddd;}}
            .plot {{ width: 100%; height: auto; margin-bottom: 40px; }}
        </style>
    </head>
    <body>
        <h1>Beam Optimization Report</h1>
        <p><strong>Run Directory:</strong> {run_dir}</p>
        <p><strong>Run Timestamp:</strong> {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</p>
        
        <h2>Summary</h2>
        <p>Total Valid Configurations Found: {len(df_valid)}</p>
        <p>Top 10 Most Efficient Configurations Highlighted Below.</p>
        <p>Energy Efficiency: Higher values indicate better efficiency (central beam power relative to total power).</p>
        
        <h2>Top 10 Most Efficient Beam Configurations</h2>
        <table>
            <tr>
                <th>Rank</th>
                <th>N</th>
                <th>R</th>
                <th>A</th>
                <th>l</th>
                <th>alpha</th>
                <th>phi</th>
                <th>A_central</th>
                <th>alpha_central</th>
                <th>phi_central</th>
                <th>Energy Efficiency</th>
                <th>Central Avg I</th>
                <th>Gap Avg I</th>
                <th>Inner Lit Avg I</th>
                <th>Second Gap Avg I</th>
                <th>Outer Lit Avg I</th>
                <th>Intensity Plot</th>
            </tr>
    """

    # Directory for top 10 plots
    top10_plot_dir = os.path.join(run_dir, 'top10_plots')
    os.makedirs(top10_plot_dir, exist_ok=True)

    for idx, row in top_10.iterrows():
        plot_filename = f"beam_N{row['N']}_R{row['R']}_A{row['A']}_l{row['l']}_alpha{row['alpha']}_centralA{row['A_central']}_centralalpha{row['alpha_central']}.png"
        plot_path = os.path.join('top10_plots', plot_filename)  # Relative path for HTML
        full_plot_path = os.path.join(top10_plot_dir, plot_filename)

        # Ensure the plot file exists
        if os.path.exists(os.path.join(run_dir, 'plots', plot_filename)):
            # Copy the plot to top10_plots for easy access and separate storage
            shutil.copy(os.path.join(run_dir, 'plots', plot_filename), top10_plot_dir)
            img_tag = f'<img src="{plot_path}" alt="Intensity Plot" class="plot">'
        elif os.path.exists(full_plot_path):
            img_tag = f'<img src="{plot_path}" alt="Intensity Plot" class="plot">'
        else:
            img_tag = 'Plot not found'

        html_content += f"""
            <tr>
                <td>{idx + 1}</td>
                <td>{row['N']}</td>
                <td>{row['R']}</td>
                <td>{row['A']}</td>
                <td>{row['l']}</td>
                <td>{row['alpha']}</td>
                <td>{row['phi']}</td>
                <td>{row['A_central']}</td>
                <td>{row['alpha_central']}</td>
                <td>{row['phi_central']}</td>
                <td>{row['energy_efficiency']:.3f}</td>
                <td>{row['central']:.2f}</td>
                <td>{row['gap']:.3f}</td>
                <td>{row['inner_lit']:.2f}</td>
                <td>{row['second_gap']:.3f}</td>
                <td>{row['outer_lit']:.2f}</td>
                <td>{img_tag}</td>
            </tr>
        """

    # Close table
    html_content += """
        </table>
        
        <h2>All Valid Beam Configurations</h2>
        <p>Below is a comprehensive list of all valid configurations found during the optimization run.</p>
        <table>
            <tr>
                <th>N</th>
                <th>R</th>
                <th>A</th>
                <th>l</th>
                <th>alpha</th>
                <th>phi</th>
                <th>A_central</th>
                <th>alpha_central</th>
                <th>phi_central</th>
                <th>Energy Efficiency</th>
                <th>Central Avg I</th>
                <th>Gap Avg I</th>
                <th>Inner Lit Avg I</th>
                <th>Second Gap Avg I</th>
                <th>Outer Lit Avg I</th>
                <th>Intensity Plot</th>
            </tr>
    """

    for idx, row in df_valid.iterrows():
        plot_filename = f"beam_N{row['N']}_R{row['R']}_A{row['A']}_l{row['l']}_alpha{row['alpha']}_centralA{row['A_central']}_centralalpha{row['alpha_central']}.png"
        plot_path = os.path.join('plots', plot_filename)  # Relative path for HTML
        full_plot_path = os.path.join(run_dir, 'plots', plot_filename)

        # Ensure the plot file exists
        if os.path.exists(full_plot_path):
            img_tag = f'<img src="{plot_path}" alt="Intensity Plot" class="plot">'
        else:
            img_tag = 'Plot not found'
        html_content += f"""
            <tr>
                <td>{row['N']}</td>
                <td>{row['R']}</td>
                <td>{row['A']}</td>
                <td>{row['l']}</td>
                <td>{row['alpha']}</td>
                <td>{row['phi']}</td>
                <td>{row['A_central']}</td>
                <td>{row['alpha_central']}</td>
                <td>{row['phi_central']}</td>
                <td>{row['energy_efficiency']:.3f}</td>
                <td>{row['central']:.2f}</td>
                <td>{row['gap']:.3f}</td>
                <td>{row['inner_lit']:.2f}</td>
                <td>{row['second_gap']:.3f}</td>
                <td>{row['outer_lit']:.2f}</td>
                <td>{img_tag}</td>
            </tr>
        """

    # Close table and add explanations
    html_content += f"""
        </table>
        
        <h2>Selection Criteria</h2>
        <p>The optimization aimed to achieve the following intensity distribution across five zones:</p>
        <ul>
            <li><strong>Central Beam:</strong> Average intensity close to 1.0</li>
            <li><strong>First Dark Ring (Gap):</strong> Average intensity close to 0.0</li>
            <li><strong>Inner Lit Ring:</strong> Average intensity close to 0.8</li>
            <li><strong>Second Dark Ring:</strong> Average intensity close to 0.0</li>
            <li><strong>Outer Lit Ring:</strong> Average intensity close to 0.8</li>
        </ul>
        <p>A scoring system was used to evaluate how closely each configuration met these targets, with higher scores indicating better adherence.</p>
        
        <h2>Energy Efficiency Analysis</h2>
        <p>The energy efficiency metric was calculated as the ratio of central beam power to the total power:</p>
        <pre>
        Energy Efficiency = (A_central²) / (N * A² + A_central²)
        </pre>
        <p>Higher values indicate that a larger proportion of the total power is allocated to the central beam, enhancing energy efficiency.</p>
        
        <h2>Conclusion</h2>
        <p>This optimization run identified {len(df_valid)} valid beam configurations that meet the desired five-zone structure. The top 10 most efficient configurations are highlighted above with corresponding intensity distribution plots for visual verification.</p>
    </body>
    </html>
    """

    # Write HTML content to file
    with open(report_filename, 'w') as f:
        f.write(html_content)
    logging.info(f"Comprehensive report generated at '{report_filename}'")

def process_parameter_set(params, zones, size, resolution, run_dir, generate_plot=True):
    """
    Processes a single parameter set: generates beam, evaluates structure, and saves plot if valid.

    Parameters:
    - params (dict): Dictionary containing parameters for the beam.
    - zones (dict): Dictionary defining the radii for different zones.
    - size (float): Physical size of the simulation area.
    - resolution (int): Number of points in each dimension for the simulation grid.
    - run_dir (str): Directory to save plots and logs.
    - generate_plot (bool): Flag to determine whether to generate the plot.

    Returns:
    - result (dict or None): Dictionary containing parameters and metrics if valid, else None.
    """
    try:
        logging.debug(f"Processing configuration: {params}")
        
        # Ensure 'N' and 'l' are integers
        params['N'] = int(round(params['N']))
        params['l'] = int(round(params['l']))

        # Create coordinate grid
        x = np.linspace(-size/2, size/2, resolution)
        y = np.linspace(-size/2, size/2, resolution)
        X, Y = np.meshgrid(x, y)

        # Initialize total electric field
        E_total = np.zeros_like(X, dtype=complex)

        # Calculate vortex positions
        angles = np.linspace(0, 2 * np.pi, params['N'], endpoint=False)
        vortex_positions = [(params['R'] * np.cos(angle), params['R'] * np.sin(angle)) for angle in angles]

        # Generate and sum electric fields for vortices
        for x0, y0 in vortex_positions:
            E = generate_vortex_field(X, Y, x0, y0, A=params['A'], l=params['l'], alpha=params['alpha'], phi=params['phi'])
            E_total += E

        # Add central Gaussian beam
        E_central = generate_vortex_field(X, Y, 0, 0, A=params['A_central'], l=0, alpha=params['alpha_central'], phi=params['phi_central'])
        E_total += E_central

        # Calculate intensity distribution
        I = np.abs(E_total)**2

        # Evaluate beam structure
        score, metrics = evaluate_beam_structure(I, zones)

        # Calculate energy efficiency metric
        total_power = params['A']**2 * params['N'] + params['A_central']**2  # Simplistic energy calculation
        energy_efficiency = params['A_central']**2 / total_power  # Ratio of central beam power to total power

        # Update parameters with energy efficiency and metrics
        params['energy_efficiency'] = energy_efficiency
        params['central'] = metrics['central']
        params['gap'] = metrics['gap']
        params['inner_lit'] = metrics['inner_lit']
        params['second_gap'] = metrics['second_gap']
        params['outer_lit'] = metrics['outer_lit']
        params['score'] = score

        # Decide whether to generate plot based on flag
        if generate_plot:
            plots_dir = os.path.join(run_dir, 'plots')
            os.makedirs(plots_dir, exist_ok=True)
            filename = f"beam_N{params['N']}_R{params['R']}_A{params['A']}_l{params['l']}_alpha{params['alpha']}_centralA{params['A_central']}_centralalpha{params['alpha_central']}.png"
            save_plot(I, zones, params, metrics, plots_dir, filename, generate_plot)

        # Log the configuration
        logging.debug(f"Successfully processed configuration: N={params['N']}, l={params['l']}, Score={score:.3f}, Energy Efficiency={energy_efficiency:.3f}")

        return params  # Return the configuration with metrics
    except Exception as e:
        logging.error(f"Error processing parameters {params}: {e}", exc_info=True)
        return None

def worker_process(params_tuple, zones, size, resolution, run_dir):
    """
    Worker function to process a single parameter set.

    Parameters:
    - params_tuple (tuple): Tuple containing parameter values and plot flag.
    - zones (dict): Dictionary defining the radii for different zones.
    - size (float): Physical size of the simulation area.
    - resolution (int): Number of points in each dimension for the simulation grid.
    - run_dir (str): Directory to save plots and logs.

    Returns:
    - result (dict or None): Dictionary containing parameters and metrics if valid, else None.
    """
    try:
        # Unpack the tuple into individual parameters and plot flag
        N, R, A, l, alpha, phi, generate_plot = params_tuple
        params = {
            'N': N,
            'R': R,
            'A': A,
            'l': l,
            'alpha': alpha,
            'phi': phi,
            'A_central': 5.0,      # Fixed parameters
            'alpha_central': 3.0,
            'phi_central': 0.0
        }
        return process_parameter_set(params, zones, size, resolution, run_dir, generate_plot)
    except Exception as e:
        logging.error(f"Error in worker_process with parameters {params_tuple}: {e}", exc_info=True)
        return None

def get_max_workers():
    """
    Determines the optimal number of worker processes based on available CPU cores and memory.

    Returns:
    - max_workers (int): Number of worker processes to use.
    """
    # Get the number of physical cores
    physical_cores = psutil.cpu_count(logical=False)
    if physical_cores is None:
        physical_cores = 2  # Default to 2 if detection fails

    # Get available memory in GB
    available_memory = psutil.virtual_memory().available / (1024 ** 3)

    # Estimate memory usage per process (e.g., 100 MB per simulation)
    memory_per_process = 0.1  # in GB

    # Calculate maximum workers based on memory
    max_workers_memory = int(available_memory / memory_per_process)

    # Set a safe limit (e.g., max 2 workers for testing)
    max_workers = min(physical_cores, max_workers_memory, 2)
    return max_workers if max_workers > 0 else 1

def main():
    """
    Automates the discovery of valid beam configurations by exploring parameter combinations,
    validating beam structures, optimizing for energy efficiency, while respecting
    the laptop's computing resources. Implements a two-stage optimization:
    Stage 1 - Broad Exploration
    Stage 2 - Fine-Tuning on Top Configurations
    Generates progress updates and a comprehensive report.
    """
    # ---------------------- Adjustable Parameters ----------------------
    # Stage 1: Broad Exploration Parameter Ranges
    N_values_stage1 = [16, 20, 26, 30, 32]       # Number of vortices
    R_values_stage1 = [2, 2.5, 3]               # Radius of vortex arrangement
    A_values_stage1 = [3.0, 4.0, 5.0, 6.0]       # Amplitude of vortices
    l_values_stage1 = [1]                        # Topological charge
    alpha_values_stage1 = [2.5, 3.0, 3.5, 4.0]    # Beam width parameter
    phi_values_stage1 = [0.0]                    # Initial phase (can be expanded if needed)

    # Stage 2: Fine-Tuning Parameter Ranges (relative adjustments)
    delta = {
        'N': [-1, 0, 1],           # Adjustments for N
        'R': [-0.1, 0, 0.1],       # Adjustments for R
        'A': [-0.2, 0, 0.2],       # Adjustments for A
        'l': [0, 1],                # Adjustments for l
        'alpha': [-0.1, 0, 0.1],   # Adjustments for alpha
        # phi can remain fixed or be adjusted if necessary
    }

    # Central Gaussian Beam Parameters
    A_central = 5.0      # Amplitude of the central Gaussian beam
    alpha_central = 3.0  # Beam width parameter for the central Gaussian beam
    phi_central = 0.0    # Initial phase of the central Gaussian beam

    # Simulation Grid Parameters
    size = 15            # Physical size of the simulation area (from -size/2 to size/2)
    resolution = 500     # Reduced number of points for testing
    # -------------------------------------------------------------------

    # Define the zones based on desired beam structure
    zones = {
        'size': size,
        'r1': 1.0,  # Central beam radius
        'r2': 2.0,  # First dark ring radius
        'r3': 3.0,  # Inner lit ring radius
        'r4': 4.0   # Second dark ring radius
    }

    # Create directory to save results
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    run_dir = f"beam_optimizer_run_{timestamp}"
    os.makedirs(run_dir, exist_ok=True)

    # Create separate directories for plots and top10 plots
    plots_dir = os.path.join(run_dir, 'plots')
    top10_plot_dir = os.path.join(run_dir, 'top10_plots')
    os.makedirs(plots_dir, exist_ok=True)
    os.makedirs(top10_plot_dir, exist_ok=True)

    # Set up logging
    setup_logging(run_dir)
    logging.info(f"Starting beam optimization run at {timestamp}")
    logging.info(f"Results will be saved in '{run_dir}'")

    # ---------------------- Stage 1: Broad Exploration ----------------------
    logging.info("Stage 1: Broad Exploration - Evaluating all parameter combinations.")

    # Generate all parameter combinations for Stage 1
    all_combinations_stage1 = list(itertools.product(
        N_values_stage1,
        R_values_stage1,
        A_values_stage1,
        l_values_stage1,
        alpha_values_stage1,
        phi_values_stage1
    ))
    total_combinations_stage1 = len(all_combinations_stage1)
    logging.info(f"Stage 1: Total parameter combinations to evaluate: {total_combinations_stage1}")

    # Determine the number of worker processes based on system resources
    max_workers = get_max_workers()
    logging.info(f"Utilizing {max_workers} worker processes based on system resources.")

    # Start multiprocessing pool with tqdm progress bar for Stage 1
    results_stage1 = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=max_workers) as executor:
        # Submit all tasks with generate_plot=True
        future_to_params = {
            executor.submit(worker_process, params + (True,), zones, size, resolution, run_dir): params
            for params in all_combinations_stage1
        }
        
        for future in tqdm(concurrent.futures.as_completed(future_to_params), total=len(all_combinations_stage1), desc="Stage 1: Processing Configurations"):
            params = future_to_params[future]
            try:
                result = future.result(timeout=60)  # Timeout after 60 seconds
                if result is not None:
                    results_stage1.append(result)
            except concurrent.futures.TimeoutError:
                logging.error(f"Timeout processing parameters: {params}")
            except Exception as e:
                logging.error(f"Error processing parameters {params}: {e}", exc_info=True)

    # Convert Stage 1 results to DataFrame
    if results_stage1:
        df_stage1 = pd.DataFrame(list(results_stage1))
        # Reorder columns for clarity
        columns_order_stage1 = [
            'N', 'R', 'A', 'l', 'alpha', 'phi', 
            'A_central', 'alpha_central', 'phi_central', 
            'energy_efficiency', 'score',
            'central', 'gap', 'inner_lit', 
            'second_gap', 'outer_lit'
        ]
        df_stage1 = df_stage1[columns_order_stage1]
        # Save Stage 1 results to CSV
        csv_filename_stage1 = 'stage1_valid_beam_configurations.csv'
        csv_path_stage1 = os.path.join(run_dir, csv_filename_stage1)
        df_stage1.to_csv(csv_path_stage1, index=False)
        logging.info(f"Stage 1: Found {len(df_stage1)} valid configurations. Results saved in '{csv_path_stage1}'.")
    else:
        logging.info("Stage 1: No valid configurations found with the initial broad exploration criteria.")
        df_stage1 = pd.DataFrame()

    # ---------------------- Stage 2: Fine-Tuning ----------------------
    if not df_stage1.empty:
        logging.info("Stage 2: Fine-Tuning - Refining top configurations from Stage 1.")

        # Select top 10% configurations based on score (higher is better)
        percentage = 10
        top_count = max(1, len(df_stage1) * percentage // 100)
        df_stage1_sorted = df_stage1.sort_values(by='score', ascending=False).reset_index(drop=True)
        df_top_half = df_stage1_sorted.head(top_count)
        logging.info(f"Stage 2: Selecting top {top_count} configurations for fine-tuning.")

        # Generate fine-tuned parameter combinations around each top configuration
        fine_tuned_combinations_stage2 = []
        max_fine_tuned_per_config = 5  # Limit per configuration

        for idx, row in df_top_half.iterrows():
            # Generate all possible delta combinations
            possible_adjustments = list(itertools.product(delta['N'], delta['R'], delta['A'], delta['l'], delta['alpha']))
            random.shuffle(possible_adjustments)  # Shuffle to introduce randomness
            adjustments = possible_adjustments[:max_fine_tuned_per_config]  # Limit to max per config

            for dN, dR, dA, dl, dalpha in adjustments:
                new_N = row['N'] + dN
                new_R = row['R'] + dR
                new_A = row['A'] + dA
                new_l = row['l'] + dl
                new_alpha = row['alpha'] + dalpha

                # Validate parameters
                if new_N < 1 or new_R <= 0 or new_A <= 0 or new_l < 0 or new_alpha <= 0:
                    continue  # Skip invalid configurations

                # Ensure 'N' and 'l' remain integers
                new_N_int = int(round(new_N))
                new_l_int = int(round(new_l))

                # Append with generate_plot=False to avoid generating plots for Stage 2
                fine_tuned_combinations_stage2.append((new_N_int, new_R, new_A, new_l_int, new_alpha, row['phi'], False))

        total_combinations_stage2 = len(fine_tuned_combinations_stage2)
        logging.info(f"Stage 2: Total fine-tuned parameter combinations to evaluate: {total_combinations_stage2}")

        if total_combinations_stage2 == 0:
            logging.warning("Stage 2: No valid fine-tuned parameter combinations generated.")
        else:
            # Remove duplicate combinations
            fine_tuned_combinations_stage2 = list(set(fine_tuned_combinations_stage2))
            logging.info(f"Stage 2: Unique fine-tuned parameter combinations after removing duplicates: {len(fine_tuned_combinations_stage2)}")

            # Start multiprocessing pool with tqdm progress bar for Stage 2
            results_stage2 = []
            with concurrent.futures.ProcessPoolExecutor(max_workers=max_workers) as executor:
                # Submit all tasks
                future_to_params_stage2 = {
                    executor.submit(worker_process, params, zones, size, resolution, run_dir): params 
                    for params in fine_tuned_combinations_stage2
                }
                
                for future in tqdm(concurrent.futures.as_completed(future_to_params_stage2), total=len(fine_tuned_combinations_stage2), desc="Stage 2: Processing Fine-Tuned Configurations"):
                    params = future_to_params_stage2[future]
                    try:
                        result = future.result(timeout=60)  # Timeout after 60 seconds
                        if result is not None:
                            results_stage2.append(result)
                    except concurrent.futures.TimeoutError:
                        logging.error(f"Timeout processing parameters: {params}")
                    except Exception as e:
                        logging.error(f"Error processing parameters {params}: {e}", exc_info=True)

            # Convert Stage 2 results to DataFrame
            if results_stage2:
                df_stage2 = pd.DataFrame(list(results_stage2))
                # Reorder columns for clarity
                columns_order_stage2 = [
                    'N', 'R', 'A', 'l', 'alpha', 'phi', 
                    'A_central', 'alpha_central', 'phi_central', 
                    'energy_efficiency', 'score',
                    'central', 'gap', 'inner_lit', 
                    'second_gap', 'outer_lit'
                ]
                df_stage2 = df_stage2[columns_order_stage2]
                # Save Stage 2 results to CSV
                csv_filename_stage2 = 'stage2_fine_tuned_beam_configurations.csv'
                csv_path_stage2 = os.path.join(run_dir, csv_filename_stage2)
                df_stage2.to_csv(csv_path_stage2, index=False)
                logging.info(f"Stage 2: Found {len(df_stage2)} fine-tuned valid configurations. Results saved in '{csv_path_stage2}'.")
            else:
                logging.info("Stage 2: No valid fine-tuned configurations found.")
                df_stage2 = pd.DataFrame()
    else:
        logging.info("Stage 2: Skipped due to no valid configurations in Stage 1.")
        df_stage2 = pd.DataFrame()

    # ---------------------- Final Selection: Top 10 ----------------------
    if not df_stage2.empty:
        # Sort Stage 2 results based on score
        df_stage2_sorted = df_stage2.sort_values(by='score', ascending=False).reset_index(drop=True)
        top_10 = df_stage2_sorted.head(10)
        logging.info("Final Selection: Identified Top 10 Most Efficient Beam Configurations.")

        # Generate plots for top 10 configurations
        for idx, row in top_10.iterrows():
            params = {
                'N': row['N'],
                'R': row['R'],
                'A': row['A'],
                'l': row['l'],
                'alpha': row['alpha'],
                'phi': row['phi'],
                'A_central': row['A_central'],
                'alpha_central': row['alpha_central'],
                'phi_central': row['phi_central']
            }
            try:
                 # Ensure 'N' and 'l' are integers
                 params['N'] = int(round(params['N']))
                 params['l'] = int(round(params['l']))

                 # Re-generate the beam intensity for plotting
                 x = np.linspace(-size/2, size/2, resolution)
                 y = np.linspace(-size/2, size/2, resolution)
                 X, Y = np.meshgrid(x, y)
                 E_total = np.zeros_like(X, dtype=complex)

                 # Calculate vortex positions
                 angles = np.linspace(0, 2 * np.pi, params['N'], endpoint=False)
                 vortex_positions = [(params['R'] * np.cos(angle), params['R'] * np.sin(angle)) for angle in angles]

                 # Generate and sum electric fields for vortices
                 for x0, y0 in vortex_positions:
                    E = generate_vortex_field(X, Y, x0, y0, A=params['A'], l=params['l'], alpha=params['alpha'], phi=params['phi'])
                    E_total += E

                 # Add central Gaussian beam
                 E_central = generate_vortex_field(X, Y, 0, 0, A=params['A_central'], l=0, alpha=params['alpha_central'], phi=params['phi_central'])
                 E_total += E_central

                 # Calculate intensity distribution
                 I = np.abs(E_total)**2

                 # Evaluate beam structure
                 score, metrics = evaluate_beam_structure(I, zones)

                 # Save plot in top10_plots directory
                 plot_filename = f"beam_N{params['N']}_R{params['R']}_A{params['A']}_l{params['l']}_alpha{params['alpha']}_centralA{params['A_central']}_centralalpha{params['alpha_central']}.png"
                 save_plot(I, zones, params, metrics, top10_plot_dir, plot_filename, generate=True)
            except Exception as e:
                 logging.error(f"Error generating plot for Top 10 configuration {params}: {e}", exc_info=True)

        # Generate HTML report with all valid configurations and top 10
        generate_html_report(run_dir, df_stage2_sorted, top_10)

        # Save Top 10 configurations to a separate CSV
        csv_filename_top10 = 'top10_beam_configurations.csv'
        csv_path_top10 = os.path.join(run_dir, csv_filename_top10)
        top_10.to_csv(csv_path_top10, index=False)
        logging.info(f"Final Selection: Top 10 configurations saved in '{csv_path_top10}'.")
    else:
        logging.info("Final Selection: No configurations available from Stage 2 for final selection.")

    # ---------------------- Optional: Compress the Run Directory ----------------------
    # Uncomment the following lines if you wish to compress the run directory after completion
    # shutil.make_archive(run_dir, 'zip', run_dir)
    # logging.info(f"Run directory '{run_dir}' compressed into '{run_dir}.zip'.")

if __name__ == "__main__":
    main()

