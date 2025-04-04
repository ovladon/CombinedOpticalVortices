import numpy as np
from scipy.optimize import minimize

# Constants and parameters
alpha = 1.0  # Beam width parameter
r_max = 5.0  # Maximum radial distance for calculations
num_r = 100  # Number of radial points
num_theta = 100  # Number of angular points
r = np.linspace(0, r_max, num_r)
theta = np.linspace(0, 2 * np.pi, num_theta)
R, Theta = np.meshgrid(r, theta)

# Define the electric field of a single vortex beam
def E_single_vortex(r, theta, l, A, phi):
    return A * (r ** abs(l)) * np.exp(-alpha * r ** 2) * np.exp(1j * (l * theta + phi))

# Define the total electric field from N vortices
def E_total(params, N):
    E_tot = np.zeros_like(R, dtype=complex)
    for n in range(N):
        l = params['l'][n]
        A = params['A'][n]
        phi = params['phi'][n]
        E = E_single_vortex(R, Theta, l, A, phi)
        E_tot += E
    return E_tot

# Objective function to maximize central intensity and minimize ring intensity
def objective(x, N, r_ring_start, r_ring_end):
    # x contains [A1, A2, ..., AN, phi1, phi2, ..., phiN]
    A_values = x[:N]
    phi_values = x[N:2*N]
    l_values = x[2*N:3*N]  # Assuming l values are included in x
    params = {'A': A_values, 'phi': phi_values, 'l': l_values}
    E_tot = E_total(params, N)
    I_tot = np.abs(E_tot) ** 2

    # Central intensity (at r = 0)
    I_center = I_tot[:, 0].mean()  # Average over theta

    # Ring intensity
    ring_indices = np.where((R[0] >= r_ring_start) & (R[0] <= r_ring_end))[0]
    I_ring = I_tot[:, ring_indices].mean()

    # We want to maximize I_center and minimize I_ring
    # We can define the objective function as the negative of their ratio
    objective_value = -I_center / (I_ring + 1e-6)  # Add small value to avoid division by zero
    return objective_value

# Constraints and bounds
def constraint_total_power(x, N, P_total):
    A_values = x[:N]
    total_power = np.sum(A_values ** 2)
    return P_total - total_power

# Main function to perform the optimization
def optimize_vortices(N, r_ring_start, r_ring_end, P_total):
    # Initial guesses
    A_init = np.ones(N) * np.sqrt(P_total / N)
    phi_init = np.random.uniform(0, 2 * np.pi, N)
    l_init = np.zeros(N)  # Start with all l = 0

    x0 = np.concatenate([A_init, phi_init, l_init])

    # Bounds for A (positive), phi (0 to 2*pi), l (integers between l_min and l_max)
    A_bounds = [(0, None)] * N
    phi_bounds = [(0, 2 * np.pi)] * N
    l_bounds = [(-5, 5)] * N  # Example range for l
    bounds = A_bounds + phi_bounds + l_bounds

    # Constraints
    constraints = ({'type': 'eq', 'fun': constraint_total_power, 'args': (N, P_total)})

    # Optimize
    result = minimize(
        objective,
        x0,
        args=(N, r_ring_start, r_ring_end),
        method='SLSQP',
        bounds=bounds,
        constraints=constraints
    )

    if result.success:
        x_opt = result.x
        A_opt = x_opt[:N]
        phi_opt = x_opt[N:2*N]
        l_opt = x_opt[2*N:3*N]
        params_opt = {'A': A_opt, 'phi': phi_opt, 'l': l_opt}
        return params_opt, result.fun
    else:
        print("Optimization failed:", result.message)
        return None, None

# Example usage
if __name__ == "__main__":
    N_vortices = 3  # Start with 3 vortices
    r_ring_start = 1.0
    r_ring_end = 3.0
    P_total = 1.0  # Total power constraint

    params_opt, objective_value = optimize_vortices(N_vortices, r_ring_start, r_ring_end, P_total)
    if params_opt:
        print("Optimized Parameters:")
        for n in range(N_vortices):
            print(f"Vortex {n+1}:")
            print(f"  Amplitude (A): {params_opt['A'][n]}")
            print(f"  Phase (phi): {params_opt['phi'][n]}")
            print(f"  Topological charge (l): {params_opt['l'][n]}")
        print(f"Objective Function Value: {objective_value}")

