"""Channel and beam-structure metrics.

All metrics operate on intensity distributions I = |E|^2 [W/m^2] sampled on a
covort.grid.Grid, and are defined so that they can be computed identically for
any beam, enabling fair comparisons.
"""

import numpy as np

from covort.grid import Grid


def power_in_bucket(intensity: np.ndarray, grid: Grid, radius: float,
                    x0: float = 0.0, y0: float = 0.0) -> float:
    """Power [W] through a circular aperture of given radius at (x0, y0)."""
    mask = (grid.xx - x0) ** 2 + (grid.yy - y0) ** 2 <= radius**2
    return float(np.sum(intensity[mask]) * grid.dx**2)


def annulus_mean_intensity(intensity: np.ndarray, grid: Grid,
                           r_in: float, r_out: float) -> float:
    """Mean intensity [W/m^2] in the annulus r_in <= rho <= r_out."""
    mask = (grid.rr >= r_in) & (grid.rr <= r_out)
    return float(np.mean(intensity[mask]))


def disc_mean_intensity(intensity: np.ndarray, grid: Grid, radius: float) -> float:
    mask = grid.rr <= radius
    return float(np.mean(intensity[mask]))


def moat_contrast_db(intensity: np.ndarray, grid: Grid, r_core: float,
                     r_moat_in: float, r_moat_out: float) -> float:
    """Isolation of the dark moat: 10 log10(<I>_core / <I>_moat) [dB].

    Higher is better (deeper moat relative to the core).
    """
    i_core = disc_mean_intensity(intensity, grid, r_core)
    i_moat = annulus_mean_intensity(intensity, grid, r_moat_in, r_moat_out)
    if i_moat <= 0:
        return np.inf
    return 10.0 * np.log10(i_core / i_moat)


def centroid(intensity: np.ndarray, grid: Grid, within_radius: float = None):
    """Intensity centroid (x, y) [m], optionally restricted to a central disc."""
    I = intensity
    if within_radius is not None:
        I = np.where(grid.rr <= within_radius, intensity, 0.0)
    p = np.sum(I)
    if p == 0:
        return 0.0, 0.0
    return (float(np.sum(I * grid.xx) / p), float(np.sum(I * grid.yy) / p))


def aperture_scintillation_index(powers: np.ndarray) -> float:
    """Aperture-averaged scintillation index of a set of received powers.

    sigma_P^2 = <P^2>/<P>^2 - 1 over turbulence realizations.
    """
    powers = np.asarray(powers, dtype=float)
    m = powers.mean()
    if m == 0:
        return np.nan
    return float(powers.var() / m**2)


def interception_fraction(intensity: np.ndarray, grid: Grid,
                          radius: float, offset: float,
                          n_angles: int = 16) -> float:
    """Worst-case fraction of total power captured by an off-axis circular
    aperture of given radius whose center sits at distance `offset` from the
    beam axis (max over n_angles azimuthal positions).

    A proxy for how much power a probe placed beside the data channel could
    collect: a spatial-confinement metric, not a cryptographic security claim.
    """
    total = grid.power(intensity)
    if total == 0:
        return np.nan
    best = 0.0
    for ang in 2 * np.pi * np.arange(n_angles) / n_angles:
        p = power_in_bucket(intensity, grid, radius,
                            x0=offset * np.cos(ang), y0=offset * np.sin(ang))
        best = max(best, p)
    return best / total
