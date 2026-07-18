"""Construction of the vortex-cladded composite beam and reference beams.

All fields are scalar complex amplitudes E(x, y) sampled on a covort.grid.Grid,
with intensity I = |E|^2 in W/m^2 when the field is power-normalized.

The composite ("vortex-cladded") beam is

    E(x,y) = A_c * exp(-rho^2 / w_c^2)
           + sum_n A_v * (rho_n / w_v)^{|l_n|} * exp(-rho_n^2 / w_v^2)
                 * exp(i l_n theta_n + i phi_n)

where (rho_n, theta_n) are polar coordinates about the n-th vortex center,
placed uniformly on a circle of radius R_ring. Alternating charges
l_n = (-1)^n * l give zero net topological charge, so destructive overlap
between neighboring vortex skirts deepens the inter-core dark moat.
"""

import numpy as np

from covort.grid import Grid


def normalize_power(field: np.ndarray, grid: Grid, power: float = 1.0) -> np.ndarray:
    """Scale a complex field so that its total power equals `power` [W]."""
    p = grid.power(np.abs(field) ** 2)
    if p == 0:
        raise ValueError("Cannot normalize a zero field.")
    return field * np.sqrt(power / p)


def gaussian(grid: Grid, w0: float, x0: float = 0.0, y0: float = 0.0,
             amplitude: float = 1.0, phase: float = 0.0) -> np.ndarray:
    """Fundamental Gaussian beam at its waist, 1/e^2 intensity radius w0 [m]."""
    rho2 = (grid.xx - x0) ** 2 + (grid.yy - y0) ** 2
    return amplitude * np.exp(-rho2 / w0**2) * np.exp(1j * phase)


def off_axis_vortex(grid: Grid, w0: float, l: int, x0: float, y0: float,
                    amplitude: float = 1.0, phase: float = 0.0) -> np.ndarray:
    """Single-ring vortex (LG_{0,l}-like) centered at (x0, y0).

    Radial profile (rho/w0)^{|l|} exp(-rho^2/w0^2) with helical phase l*theta.
    For l=0 this reduces to a fundamental Gaussian.
    """
    x = grid.xx - x0
    y = grid.yy - y0
    rho = np.hypot(x, y)
    theta = np.arctan2(y, x)
    radial = (rho / w0) ** abs(l) * np.exp(-(rho / w0) ** 2)
    return amplitude * radial * np.exp(1j * (l * theta + phase))


def vortex_cladded_beam(grid: Grid, w_core: float, n_vortices: int,
                        r_ring: float, w_vortex: float, l: int = 1,
                        cladding_fraction: float = 0.5,
                        alternating: bool = True,
                        total_power: float = 1.0,
                        phase_offset: float = 0.0):
    """Gaussian core surrounded by a ring of off-axis vortices.

    Parameters
    ----------
    w_core : 1/e^2 radius of the central Gaussian [m].
    n_vortices : number of vortices on the cladding ring.
    r_ring : radius of the circle on which vortex centers sit [m].
    w_vortex : waist of each cladding vortex [m].
    l : magnitude of the topological charge of each vortex.
    cladding_fraction : fraction of total power carried by the cladding.
    alternating : alternate charge signs (+l, -l, ...) around the ring.
    total_power : total beam power [W].
    phase_offset : common phase of the cladding relative to the core [rad].

    Returns
    -------
    field : complex ndarray, power-normalized composite field.
    parts : dict with separately normalized 'core' and 'cladding' fields
            (each carrying its share of the power) for diagnostics.
    """
    if not 0.0 <= cladding_fraction < 1.0:
        raise ValueError("cladding_fraction must be in [0, 1).")

    core = gaussian(grid, w_core)
    core = normalize_power(core, grid, total_power * (1.0 - cladding_fraction))

    cladding = np.zeros((grid.n, grid.n), dtype=complex)
    if n_vortices > 0 and cladding_fraction > 0:
        angles = 2 * np.pi * np.arange(n_vortices) / n_vortices
        for i, ang in enumerate(angles):
            li = l * (-1) ** i if alternating else l
            cladding += off_axis_vortex(
                grid, w_vortex, li,
                x0=r_ring * np.cos(ang), y0=r_ring * np.sin(ang),
                phase=phase_offset,
            )
        cladding = normalize_power(cladding, grid,
                                   total_power * cladding_fraction)

    field = core + cladding
    # Cross terms between core and cladding change total power slightly;
    # renormalize so comparisons across beams are at strictly equal power.
    # The parts are scaled by the same factor so field == core + cladding
    # holds exactly (needed to track the two components through a linear
    # propagation channel by superposition).
    scale = np.sqrt(total_power / grid.power(np.abs(field) ** 2))
    field = field * scale
    return field, {"core": core * scale, "cladding": cladding * scale}
