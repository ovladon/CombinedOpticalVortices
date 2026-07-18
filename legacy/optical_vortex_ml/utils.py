# utils.py

'''
Author: Vlad Belciug
Date: 2024-04-27
'''

import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import numpy as np
import logging
import os

def plot_intensity_distribution(run_dir, N, params_opt, beam_metrics, alpha,
                                r_ring_start, r_ring_end, r_peripheral_start,
                                r_max, twin, objective_type):
    """
    Generates and saves the intensity distribution plot for a given vortex configuration.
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
    plt.savefig(
        os.path.join(run_dir, plot_filename),
        dpi=300,
        bbox_inches='tight',
        facecolor='black'
    )
    plt.close()
    logging.info(f"Saved intensity distribution plot to '{os.path.join(run_dir, plot_filename)}'.")

