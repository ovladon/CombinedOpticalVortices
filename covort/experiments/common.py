"""Frozen configuration and helpers shared by all experiments.

Every experiment imports its physical parameters from here so that the
manuscript numbers are traceable to a single place.
"""

import os
import numpy as np

from covort.grid import Grid

# ---------------------------------------------------------------- physical
WAVELENGTH = 1550e-9          # m, telecom C-band
GRID_N = 1024                 # samples per side
GRID_L = 0.35                 # m, window side
LINK_LENGTH = 1000.0          # m
N_SCREENS = 10                # phase screens over the link
W_CORE = 0.025                # m, 1/e^2 radius of the data core
INNER_SCALE = 0.005           # m, turbulence inner scale l0
OUTER_SCALE = 50.0            # m, turbulence outer scale L0

# Receiver / evaluation geometry (identical for every beam).
# The guard band (moat) lies between the core and the cladding ring.
RX_RADIUS = 0.030             # m, receiver aperture radius
MOAT_R_IN = 0.033             # m, moat annulus inner radius
MOAT_R_OUT = 0.048            # m, moat annulus outer radius
CORE_EVAL_RADIUS = 0.025      # m, disc for "core" mean intensity

# Turbulence strengths studied (uniform-Cn2 horizontal path)
CN2_LEVELS = [1e-15, 1e-14, 5e-14, 1e-13]   # m^(-2/3)

# Monte Carlo
N_REALIZATIONS = 100
MASTER_SEED = 20260718

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "results")

# Okabe-Ito colorblind-safe palette, fixed assignment across all figures.
COLORS = {
    "cladded": "#0072B2",     # blue
    "gauss_total": "#D55E00", # vermillion
    "core_only": "#009E73",   # green
    "extra": "#E69F00",       # orange
}
BEAM_LABELS = {
    "cladded": "Vortex-cladded",
    "gauss_total": "Gaussian (equal total power)",
    "core_only": "Core only (equal core power)",
}


def make_grid() -> Grid:
    return Grid(GRID_N, GRID_L)


def results_path(name: str) -> str:
    os.makedirs(RESULTS_DIR, exist_ok=True)
    return os.path.join(RESULTS_DIR, name)


def radial_profile(intensity: np.ndarray, grid: Grid, n_bins: int = 200):
    """Azimuthally averaged radial intensity profile (r, <I>(r))."""
    r = grid.rr.ravel()
    i = intensity.ravel()
    r_max = grid.length / 2
    bins = np.linspace(0, r_max, n_bins + 1)
    idx = np.digitize(r, bins) - 1
    valid = (idx >= 0) & (idx < n_bins)
    sums = np.bincount(idx[valid], weights=i[valid], minlength=n_bins)
    counts = np.bincount(idx[valid], minlength=n_bins)
    prof = np.where(counts > 0, sums / np.maximum(counts, 1), 0.0)
    centers = 0.5 * (bins[:-1] + bins[1:])
    return centers, prof
