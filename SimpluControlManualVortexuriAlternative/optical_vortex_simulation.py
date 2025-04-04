import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from datetime import datetime  # Import datetime for timestamping filenames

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

def main():
    """
    Main function to set up parameters, generate multiple optical vortices with alternating
    topological charges, compute the combined electric field, visualize the intensity distribution,
    and save the resulting plot with a unique filename.
    """
    # ---------------------- Adjustable Parameters ----------------------
    # Vortex Parameters
    N = 15               # Number of vortices arranged in a circle
    R = 7.0              # Radius of the circular arrangement (distance from center to each vortex)
    A = 1.0              # Amplitude of each vortex (controls intensity)
    alpha = 0.05         # Beam width parameter (controls spread of the vortex)
    phi = 0.0            # Initial phase of each vortex in radians

    # Central Gaussian Beam Parameters
    A_central = 2.0      # Amplitude of the central Gaussian beam
    alpha_central = 0.02 # Beam width parameter for the central Gaussian beam
    phi_central = 0.0    # Initial phase of the central Gaussian beam

    # Simulation Grid Parameters
    size = 20            # Physical size of the simulation area (from -size/2 to size/2)
    resolution = 1000    # Number of points in each dimension for the simulation grid
    # -------------------------------------------------------------------

    # ---------------------- Create Coordinate Grid ----------------------
    # Generate a grid of points where the electric field will be calculated
    x = np.linspace(-size/2, size/2, resolution)  # X-axis points
    y = np.linspace(-size/2, size/2, resolution)  # Y-axis points
    X, Y = np.meshgrid(x, y)                     # Create a 2D grid
    # -------------------------------------------------------------------

    # ---------------------- Initialize Total Electric Field ----------------------
    # Start with a zero field and accumulate the contribution from each vortex and the central beam
    E_total = np.zeros_like(X, dtype=complex)
    # -------------------------------------------------------------------------------

    # ---------------------- Calculate Vortex Positions ----------------------
    # Arrange vortices evenly spaced around a circle of radius R
    angles = np.linspace(0, 2 * np.pi, N, endpoint=False)  # Angles for vortex placement
    vortex_positions = [(R * np.cos(angle), R * np.sin(angle)) for angle in angles]  # (x0, y0) for each vortex
    # ------------------------------------------------------------------------------
    
    # ---------------------- Assign Alternating Topological Charges ----------------------
    # Alternate the topological charge (l) between +1 and -1 for each vortex
    topological_charges = [1 if i % 2 == 0 else -1 for i in range(N)]
    # ------------------------------------------------------------------------------
    
    # ---------------------- Generate and Sum Electric Fields ----------------------
    for idx, ((x0, y0), l) in enumerate(zip(vortex_positions, topological_charges)):
        # Generate the electric field for the current vortex with alternating topological charge
        E = generate_vortex_field(X, Y, x0, y0, A=A, l=l, alpha=alpha, phi=phi)
        E_total += E  # Accumulate the field from each vortex

        # Optional: Print vortex information for debugging (uncomment if needed)
        # print(f"Vortex {idx+1}: Position=({x0:.2f}, {y0:.2f}), Amplitude={A}, Charge={l}, Phase={phi}")
    # ------------------------------------------------------------------------------
    
    # ---------------------- Add Central Gaussian Beam ----------------------
    # Generate the electric field for the central Gaussian beam (no vortex)
    E_central = generate_vortex_field(X, Y, 0, 0, A=A_central, l=0, alpha=alpha_central, phi=phi_central)
    E_total += E_central  # Superimpose the central beam on the total electric field
    # ------------------------------------------------------------------------------
    
    # ---------------------- Calculate Intensity Distribution ----------------------
    # Intensity is the squared magnitude of the electric field
    I = np.abs(E_total)**2
    # -----------------------------------------------------------------------------
    
    # ---------------------- Plot Intensity Distribution ----------------------
    plt.figure(figsize=(8, 6))  # Set the figure size

    # Display the intensity distribution using imshow
    # 'inferno' colormap is chosen for better contrast, can be changed as desired
    # LogNorm is used for logarithmic scaling to better visualize both low and high intensities
    plt.imshow(
        I,
        extent=[-size/2, size/2, -size/2, size/2],  # Define the extent of the axes
        origin='lower',                            # Set the origin to the lower left
        cmap='inferno',                            # Choose colormap
        norm=LogNorm(vmin=I.min()+1e-3, vmax=I.max())  # Apply logarithmic normalization with vmin to prevent log(0)
    )
    plt.colorbar(label='Intensity')  # Add a colorbar with label

    # Define title with current parameters for reference
    plt.title(
        f'Intensity Distribution of {N} Optical Vortices with Alternating Charges and Central Gaussian Beam\n'
        f'Vortices: A={A}, l alternates, alpha={alpha}, R={R}\n'
        f'Central Beam: A={A_central}, alpha={alpha_central}'
    )
    plt.xlabel('x (arbitrary units)')  # X-axis label
    plt.ylabel('y (arbitrary units)')  # Y-axis label
    plt.axis('equal')                   # Ensure equal scaling for both axes
    plt.tight_layout()                  # Adjust layout to prevent clipping
    # -------------------------------------------------------------------------------

    # ---------------------- Overlay Vortex and Central Beam Positions ----------------------
    # Plot white circles at the positions of each vortex for reference
    for (x0, y0) in vortex_positions:
        plt.plot(x0, y0, 'wo', markersize=4)  # 'wo' stands for white circle marker, markersize=4 for visibility

    # Plot a white star marker at the center to indicate the central Gaussian beam
    plt.plot(0, 0, 'w*', markersize=8, label='Central Gaussian Beam')
    plt.legend(loc='upper right')  # Add a legend to identify the central beam
    # -----------------------------------------------------------------------------------

    # ---------------------- Save the Plot ----------------------
    # Generate a unique timestamp for the filename
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')  # Format: YYYYMMDD_HHMMSS

    # Create a descriptive and unique filename using simulation parameters and timestamp
    filename = f'intensity_{N}_vortices_A{A}_lAlternating_alpha{alpha}_R{R}_centralA{A_central}_centralalpha{alpha_central}_{timestamp}.png'

    # Save the plot as a PNG file in the current directory
    plt.savefig(
        filename,
        dpi=300,               # High resolution
        bbox_inches='tight',   # Tight layout to include all elements
        facecolor='black'      # Set background color to black for better contrast
    )
    print(f"Plot saved as {filename}")  # Inform the user about the saved file
    # --------------------------------------------------------------------------

    # ---------------------- Display the Plot ----------------------
    plt.show()  # Render the plot window
    # -----------------------------------------------------------------------

if __name__ == "__main__":
    main()

