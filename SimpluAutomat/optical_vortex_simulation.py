import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from datetime import datetime
from deap import base, creator, tools, algorithms
import random
import multiprocessing

# ---------------------- Define the Vortex Simulation Function ----------------------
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
    X = x - x0
    Y = y - y0
    rho = np.sqrt(X**2 + Y**2) + 1e-12  # Prevent division by zero
    theta = np.arctan2(Y, X)
    E = A * (rho**abs(l)) * np.exp(-alpha * rho**2) * np.exp(1j * (l * theta + phi))
    return E

# ---------------------- Define the Evaluation Function ----------------------
def evaluate_intensity(params, grid_x, grid_y):
    """
    Evaluates the intensity distribution based on given parameters.

    Parameters:
    - params: List of parameters [N, R, A, alpha, A_central, alpha_central, phase_offset].
    - grid_x, grid_y: 2D coordinate grids.

    Returns:
    - Tuple containing the objective function value.
    """
    N, R, A, alpha, A_central, alpha_central, phase_offset = params

    # Calculate vortex positions
    angles = np.linspace(0, 2 * np.pi, N, endpoint=False)
    vortex_positions = [(R * np.cos(angle), R * np.sin(angle)) for angle in angles]

    # Assign alternating topological charges
    topological_charges = [1 if i % 2 == 0 else -1 for i in range(N)]

    # Initialize total electric field
    E_total = np.zeros_like(grid_x, dtype=complex)

    # Generate and sum electric fields of vortices
    for (x0, y0), l in zip(vortex_positions, topological_charges):
        E = generate_vortex_field(grid_x, grid_y, x0, y0, A=A, l=l, alpha=alpha, phi=phase_offset)
        E_total += E

    # Add central Gaussian beam
    E_central = generate_vortex_field(grid_x, grid_y, 0, 0, A=A_central, l=0, alpha=alpha_central, phi=0.0)
    E_total += E_central

    # Calculate intensity
    I = np.abs(E_total)**2

    # Define regions for evaluation
    # Central region
    center_radius = R * 0.3  # Adjust based on desired central area size
    center_mask = (grid_x**2 + grid_y**2) <= center_radius**2
    I_center = I[center_mask].mean()
    U_center = I[center_mask].std()

    # Dark ring region
    ring_inner = R * 0.8
    ring_outer = R * 1.2
    ring_mask = (grid_x**2 + grid_y**2) >= ring_inner**2
    ring_mask &= (grid_x**2 + grid_y**2) <= ring_outer**2
    I_ring = I[ring_mask].mean()

    # Overall smoothness (optional)
    # Compute the gradient magnitude
    grad_x, grad_y = np.gradient(I)
    grad_magnitude = np.sqrt(grad_x**2 + grad_y**2)
    S_overall = grad_magnitude.mean()

    # Define weights for the objective function
    w1 = -1.0  # Maximize central intensity
    w2 = 1.0   # Minimize central area uniformity (std)
    w3 = 1.0   # Minimize ring intensity
    w4 = 0.1   # Minimize overall smoothness (optional)

    # Composite objective function
    objective = (w1 * I_center) + (w2 * U_center) + (w3 * I_ring) + (w4 * S_overall)

    return (objective,)

# ---------------------- Setup the Optimization Framework ----------------------
def setup_optimization(grid_x, grid_y):
    """
    Sets up the optimization environment using DEAP.

    Parameters:
    - grid_x, grid_y: 2D coordinate grids.

    Returns:
    - toolbox: DEAP toolbox configured with genetic operators.
    """
    # Create DEAP types
    creator.create("FitnessMax", base.Fitness, weights=(1.0,))  # Maximize objective
    creator.create("Individual", list, fitness=creator.FitnessMax)

    toolbox = base.Toolbox()

    # Define parameter ranges
    # N: Number of vortices (integer)
    toolbox.register("attr_N", random.randint, 8, 32)

    # R: Radius (float)
    toolbox.register("attr_R", random.uniform, 4.0, 8.0)

    # A: Vortex amplitude (float)
    toolbox.register("attr_A", random.uniform, 0.5, 2.0)

    # alpha: Vortex beam width (float)
    toolbox.register("attr_alpha", random.uniform, 0.02, 0.1)

    # A_central: Central beam amplitude (float)
    toolbox.register("attr_A_central", random.uniform, 1.0, 5.0)

    # alpha_central: Central beam width (float)
    toolbox.register("attr_alpha_central", random.uniform, 0.01, 0.05)

    # phase_offset: Phase offset (float)
    toolbox.register("attr_phase_offset", random.uniform, 0.0, 2 * np.pi)

    # Define individual as a list of parameters
    toolbox.register("individual", tools.initCycle, creator.Individual,
                     (toolbox.attr_N,
                      toolbox.attr_R,
                      toolbox.attr_A,
                      toolbox.attr_alpha,
                      toolbox.attr_A_central,
                      toolbox.attr_alpha_central,
                      toolbox.attr_phase_offset),
                     n=1)

    # Define population
    toolbox.register("population", tools.initRepeat, list, toolbox.individual)

    # Register the evaluation function
    toolbox.register("evaluate", evaluate_intensity, grid_x=grid_x, grid_y=grid_y)

    # Register genetic operators
    toolbox.register("mate", tools.cxBlend, alpha=0.5)
    toolbox.register("mutate", tools.mutGaussian, mu=0, sigma=0.1, indpb=0.2)
    toolbox.register("select", tools.selTournament, tournsize=3)

    return toolbox

# ---------------------- Main Optimization Function ----------------------
def optimize_configuration():
    """
    Runs the optimization process to find the ideal optical vortex configuration.
    """
    # ---------------------- Create Coordinate Grid ----------------------
    size = 20
    resolution = 500  # Reduced resolution for faster computation; adjust as needed
    x = np.linspace(-size/2, size/2, resolution)
    y = np.linspace(-size/2, size/2, resolution)
    X, Y = np.meshgrid(x, y)
    # -------------------------------------------------------------------

    # ---------------------- Setup Optimization ----------------------
    toolbox = setup_optimization(X, Y)

    # ---------------------- Initialize Population ----------------------
    population_size = 50
    pop = toolbox.population(n=population_size)
    # -------------------------------------------------------------------

    # ---------------------- Parallelize Evaluation ----------------------
    pool = multiprocessing.Pool()
    toolbox.register("map", pool.map)
    # -------------------------------------------------------------------

    # ---------------------- Define Evolution Parameters ----------------------
    number_of_generations = 30
    cxpb = 0.7  # Crossover probability
    mutpb = 0.2 # Mutation probability
    # -------------------------------------------------------------------

    # ---------------------- Run the Evolution ----------------------
    stats = tools.Statistics(lambda ind: ind.fitness.values)
    stats.register("avg", np.mean)
    stats.register("std", np.std)
    stats.register("min", np.min)
    stats.register("max", np.max)

    pop, log = algorithms.eaSimple(pop, toolbox, cxpb, mutpb, number_of_generations, 
                                   stats=stats, halloffame=tools.HallOfFame(1), verbose=True)
    pool.close()
    pool.join()
    # -------------------------------------------------------------------

    # ---------------------- Extract the Best Individual ----------------------
    best_ind = tools.selBest(pop, 1)[0]
    print("\nBest Individual:")
    print(f"N (Number of Vortices): {best_ind[0]}")
    print(f"R (Radius): {best_ind[1]:.2f}")
    print(f"A (Vortex Amplitude): {best_ind[2]:.2f}")
    print(f"alpha (Vortex Beam Width): {best_ind[3]:.3f}")
    print(f"A_central (Central Beam Amplitude): {best_ind[4]:.2f}")
    print(f"alpha_central (Central Beam Width): {best_ind[5]:.3f}")
    print(f"phase_offset: {best_ind[6]:.2f} radians")

    # ---------------------- Visualize the Best Configuration ----------------------
    # Calculate vortex positions
    N, R, A, alpha, A_central, alpha_central, phase_offset = best_ind
    angles = np.linspace(0, 2 * np.pi, N, endpoint=False)
    vortex_positions = [(R * np.cos(angle), R * np.sin(angle)) for angle in angles]
    topological_charges = [1 if i % 2 == 0 else -1 for i in range(N)]

    # Initialize total electric field
    E_total = np.zeros_like(X, dtype=complex)

    # Generate and sum electric fields of vortices
    for (x0, y0), l in zip(vortex_positions, topological_charges):
        E = generate_vortex_field(X, Y, x0, y0, A=A, l=l, alpha=alpha, phi=phase_offset)
        E_total += E

    # Add central Gaussian beam
    E_central = generate_vortex_field(X, Y, 0, 0, A=A_central, l=0, alpha=alpha_central, phi=0.0)
    E_total += E_central

    # Calculate intensity
    I = np.abs(E_total)**2

    # ---------------------- Plot the Best Configuration ----------------------
    plt.figure(figsize=(8, 6))

    plt.imshow(
        I,
        extent=[-size/2, size/2, -size/2, size/2],
        origin='lower',
        cmap='inferno',
        norm=LogNorm(vmin=I.min()+1e-3, vmax=I.max())
    )
    plt.colorbar(label='Intensity')

    plt.title(
        f'Best Intensity Distribution after Optimization\n'
        f'N={N}, R={R:.2f}, A={A:.2f}, alpha={alpha:.3f}\n'
        f'A_central={A_central:.2f}, alpha_central={alpha_central:.3f}'
    )
    plt.xlabel('x (arbitrary units)')
    plt.ylabel('y (arbitrary units)')
    plt.axis('equal')
    plt.tight_layout()

    # Overlay vortex positions
    for (x0, y0) in vortex_positions:
        plt.plot(x0, y0, 'wo', markersize=4)

    # Overlay central beam position
    plt.plot(0, 0, 'w*', markersize=8, label='Central Gaussian Beam')
    plt.legend(loc='upper right')

    # Save the plot
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    filename = f'best_intensity_N{N}_R{R}_A{A}_alpha{alpha}_Acentral{A_central}_alphacentral{alpha_central}_{timestamp}.png'
    plt.savefig(
        filename,
        dpi=300,
        bbox_inches='tight',
        facecolor='black'
    )
    print(f"\nBest plot saved as {filename}")

    # Display the plot
    plt.show()

# ---------------------- Run the Optimization ----------------------
if __name__ == "__main__":
    optimize_configuration()

