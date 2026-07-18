"""Cartesian computational grid for scalar-field beam propagation."""

from dataclasses import dataclass, field
import numpy as np


@dataclass(frozen=True)
class Grid:
    """Square N x N grid of physical side length L (meters), centered at 0.

    Attributes
    ----------
    n : int
        Number of samples per side.
    length : float
        Physical side length of the window [m].
    """

    n: int
    length: float

    @property
    def dx(self) -> float:
        return self.length / self.n

    @property
    def x(self) -> np.ndarray:
        return (np.arange(self.n) - self.n // 2) * self.dx

    @property
    def xx(self) -> np.ndarray:
        return np.broadcast_to(self.x[np.newaxis, :], (self.n, self.n))

    @property
    def yy(self) -> np.ndarray:
        return np.broadcast_to(self.x[:, np.newaxis], (self.n, self.n))

    @property
    def rr(self) -> np.ndarray:
        return np.hypot(self.xx, self.yy)

    @property
    def theta(self) -> np.ndarray:
        return np.arctan2(self.yy, self.xx)

    @property
    def fx(self) -> np.ndarray:
        """Spatial frequency samples [1/m] (FFT ordering not applied)."""
        return np.fft.fftfreq(self.n, d=self.dx)

    def power(self, intensity: np.ndarray) -> float:
        """Total power of an intensity distribution [W] = sum(I) dA."""
        return float(np.sum(intensity) * self.dx**2)
