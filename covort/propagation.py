"""Scalar beam propagation.

Band-limited angular-spectrum method (exact scalar diffraction on the grid,
Matsushima & Shimobaba band limit to suppress aliasing of the transfer
function), and split-step propagation through a stack of thin turbulence
phase screens.
"""

import numpy as np

from covort.grid import Grid


def _transfer_function(grid: Grid, wavelength: float, dz: float) -> np.ndarray:
    """Angular-spectrum transfer function H(fx, fy) for a step dz, band-limited."""
    fx = grid.fx
    fx2 = fx[np.newaxis, :] ** 2 + fx[:, np.newaxis] ** 2
    arg = 1.0 - (wavelength**2) * fx2
    # Evanescent components are suppressed.
    kz = 2 * np.pi / wavelength * np.sqrt(np.maximum(arg, 0.0))
    h = np.where(arg > 0, np.exp(1j * kz * np.abs(dz)), 0.0)
    if dz < 0:
        h = np.conj(h)
    # Band limit (Matsushima & Shimobaba, Opt. Express 17, 19662 (2009)).
    f_limit = 1.0 / (wavelength * np.sqrt((2 * np.abs(dz) / grid.length) ** 2 + 1.0))
    mask = (np.abs(fx[np.newaxis, :]) <= f_limit) & (np.abs(fx[:, np.newaxis]) <= f_limit)
    return h * mask


def angular_spectrum_propagate(field: np.ndarray, grid: Grid,
                               wavelength: float, dz: float) -> np.ndarray:
    """Propagate a sampled scalar field by distance dz [m] in free space."""
    if dz == 0:
        return field.copy()
    H = _transfer_function(grid, wavelength, dz)
    return np.fft.ifft2(np.fft.fft2(field) * H)


def split_step_turbulent(field: np.ndarray, grid: Grid, wavelength: float,
                         distance: float, phase_screens) -> np.ndarray:
    """Propagate through `distance` with thin phase screens at step midpoints.

    phase_screens : sequence of real ndarrays (radians), one per step.
        The number of screens sets the number of equal steps. Each step
        applies half-step vacuum propagation, the screen, and another
        half step (symmetric split-step).
    """
    n_steps = len(phase_screens)
    if n_steps == 0:
        return angular_spectrum_propagate(field, grid, wavelength, distance)
    dz = distance / n_steps
    Hhalf = _transfer_function(grid, wavelength, dz / 2.0)
    out = field
    for screen in phase_screens:
        out = np.fft.ifft2(np.fft.fft2(out) * Hhalf)
        out = out * np.exp(1j * screen)
        out = np.fft.ifft2(np.fft.fft2(out) * Hhalf)
    return out
