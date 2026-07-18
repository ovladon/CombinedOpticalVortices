"""Kolmogorov/von Karman atmospheric turbulence phase screens.

FFT-based screen synthesis with subharmonic low-frequency compensation
(Lane et al., Waves Random Media 2, 209 (1992); Schmidt, "Numerical
Simulation of Optical Wave Propagation", SPIE Press 2010, ch. 9).
"""

import numpy as np

from covort.grid import Grid


def fried_r0(cn2: float, wavelength: float, distance: float) -> float:
    """Plane-wave Fried parameter r0 [m] for a uniform path.

    r0 = (0.423 k^2 Cn2 L)^(-3/5)
    """
    k = 2 * np.pi / wavelength
    return (0.423 * k**2 * cn2 * distance) ** (-3.0 / 5.0)


def rytov_variance(cn2: float, wavelength: float, distance: float) -> float:
    """Plane-wave Rytov (log-intensity) variance for a uniform path.

    sigma_R^2 = 1.23 Cn2 k^(7/6) L^(11/6)
    """
    k = 2 * np.pi / wavelength
    return 1.23 * cn2 * k ** (7.0 / 6.0) * distance ** (11.0 / 6.0)


class PhaseScreenGenerator:
    """Generates von Karman phase screens for split-step propagation.

    Parameters
    ----------
    grid : computational grid (screen sampled on the same grid as the field).
    r0 : Fried parameter of ONE screen [m] (i.e. of the path slab that the
        screen represents).
    l0 : inner scale [m].
    L0 : outer scale [m].
    rng : numpy Generator (seed it for reproducibility).
    n_subharmonics : number of subharmonic levels for low-frequency content.
    """

    def __init__(self, grid: Grid, r0: float, l0: float = 0.01,
                 L0: float = 50.0, rng=None, n_subharmonics: int = 3):
        self.grid = grid
        self.r0 = r0
        self.l0 = l0
        self.L0 = L0
        self.rng = rng if rng is not None else np.random.default_rng()
        self.n_subharmonics = n_subharmonics

    def _psd_phi(self, kappa2: np.ndarray) -> np.ndarray:
        """Von Karman phase PSD [rad^2 m^2] at squared angular frequency kappa2."""
        km = 5.92 / self.l0
        k0 = 2 * np.pi / self.L0
        # 0.49 r0^(-5/3) is the phase-PSD coefficient 0.033 Cn2 k^2 dz expressed
        # through the slab r0 (Schmidt 2010, eq. 9.42).
        return (0.49 * self.r0 ** (-5.0 / 3.0)
                * np.exp(-kappa2 / km**2)
                / (kappa2 + k0**2) ** (11.0 / 6.0))

    def screen(self) -> np.ndarray:
        """One random phase screen [radians] on the grid."""
        n, L = self.grid.n, self.grid.length
        dk = 2 * np.pi / L
        k = np.fft.fftfreq(n, d=1.0 / (n * dk))
        kx = k[np.newaxis, :]
        ky = k[:, np.newaxis]
        kappa2 = kx**2 + ky**2
        psd = self._psd_phi(kappa2)
        psd.flat[0] = 0.0  # remove piston
        # Coefficient variance 2*PSD*dk^2 so that the *real part* of the
        # synthesized complex screen has the correct spectrum (Schmidt 2010).
        cn = ((self.rng.standard_normal((n, n))
               + 1j * self.rng.standard_normal((n, n)))
              * np.sqrt(psd) * dk)
        screen = np.real(np.fft.ifft2(cn)) * n**2

        # Subharmonic compensation for frequencies below dk.
        x = self.grid.xx
        y = self.grid.yy
        for p in range(1, self.n_subharmonics + 1):
            dkp = dk / 3.0**p
            for i in (-1.0, 0.0, 1.0):
                for j in (-1.0, 0.0, 1.0):
                    if i == 0.0 and j == 0.0:
                        continue
                    kxp = i * dkp
                    kyp = j * dkp
                    psd_p = self._psd_phi(np.array(kxp**2 + kyp**2))
                    amp = (self.rng.standard_normal()
                           + 1j * self.rng.standard_normal()) * np.sqrt(psd_p)
                    screen = screen + np.real(
                        amp * dkp * np.exp(1j * (kxp * x + kyp * y)))
        return screen - np.mean(screen)

    def screens(self, count: int):
        return [self.screen() for _ in range(count)]


def screens_for_path(grid: Grid, cn2: float, wavelength: float,
                     distance: float, n_screens: int, rng=None,
                     l0: float = 0.01, L0: float = 50.0):
    """Phase screens for a uniform-Cn2 path split into n_screens slabs."""
    if n_screens == 0 or cn2 == 0:
        return []
    dz = distance / n_screens
    r0_slab = fried_r0(cn2, wavelength, dz)
    gen = PhaseScreenGenerator(grid, r0_slab, l0=l0, L0=L0, rng=rng)
    return gen.screens(n_screens)
