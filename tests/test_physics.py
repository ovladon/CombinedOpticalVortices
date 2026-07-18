"""Validation of the numerical physics against analytic results."""

import numpy as np
import pytest

from covort.grid import Grid
from covort.beams import gaussian, off_axis_vortex, vortex_cladded_beam, normalize_power
from covort.propagation import angular_spectrum_propagate
from covort.turbulence import PhaseScreenGenerator, fried_r0, rytov_variance

WL = 1550e-9


def gaussian_width_analytic(w0, z, wl):
    zr = np.pi * w0**2 / wl
    return w0 * np.sqrt(1 + (z / zr) ** 2)


def measured_1e2_radius(intensity, grid):
    """1/e^2 radius from second moment of a Gaussian: w = 2*sigma."""
    p = np.sum(intensity)
    r2 = np.sum(intensity * grid.rr**2) / p
    return np.sqrt(2 * r2)  # for Gaussian I ~ exp(-2 rho^2/w^2): <r^2> = w^2/2


class TestPropagation:
    def test_energy_conservation(self):
        grid = Grid(512, 0.2)
        f = gaussian(grid, 0.02)
        f = normalize_power(f, grid, 1.0)
        out = angular_spectrum_propagate(f, grid, WL, 500.0)
        assert grid.power(np.abs(out) ** 2) == pytest.approx(1.0, rel=1e-3)

    def test_gaussian_spreading_matches_analytic(self):
        grid = Grid(1024, 0.3)
        w0 = 0.02
        f = normalize_power(gaussian(grid, w0), grid, 1.0)
        for z in (200.0, 810.0, 1500.0):
            out = angular_spectrum_propagate(f, grid, WL, z)
            w_num = measured_1e2_radius(np.abs(out) ** 2, grid)
            w_th = gaussian_width_analytic(w0, z, WL)
            assert w_num == pytest.approx(w_th, rel=0.01), f"z={z}"

    def test_gaussian_on_axis_intensity(self):
        grid = Grid(1024, 0.3)
        w0 = 0.02
        f = normalize_power(gaussian(grid, w0), grid, 1.0)
        z = 1000.0
        out = angular_spectrum_propagate(f, grid, WL, z)
        i0_num = np.abs(out[grid.n // 2, grid.n // 2]) ** 2
        w_z = gaussian_width_analytic(w0, z, WL)
        i0_th = 2.0 / (np.pi * w_z**2)  # P=1 W Gaussian peak intensity
        assert i0_num == pytest.approx(i0_th, rel=0.02)

    def test_vortex_null_preserved_in_free_space(self):
        grid = Grid(1024, 0.3)
        f = off_axis_vortex(grid, 0.02, l=1, x0=0.0, y0=0.0)
        f = normalize_power(f, grid, 1.0)
        out = angular_spectrum_propagate(f, grid, WL, 800.0)
        i = np.abs(out) ** 2
        assert i[grid.n // 2, grid.n // 2] < 1e-6 * i.max()

    def test_backward_propagation_inverts(self):
        grid = Grid(512, 0.2)
        f = normalize_power(gaussian(grid, 0.02), grid, 1.0)
        out = angular_spectrum_propagate(f, grid, WL, 300.0)
        back = angular_spectrum_propagate(out, grid, WL, -300.0)
        assert np.max(np.abs(back - f)) < 1e-6 * np.max(np.abs(f))


class TestBeams:
    def test_power_normalization(self):
        grid = Grid(512, 0.3)
        field, _ = vortex_cladded_beam(grid, 0.02, 6, 0.045, 0.015)
        assert grid.power(np.abs(field) ** 2) == pytest.approx(1.0, rel=1e-6)

    def test_alternating_charges_cancel_net_oam(self):
        grid = Grid(512, 0.3)
        _, parts = vortex_cladded_beam(grid, 0.02, 6, 0.045, 0.015,
                                       alternating=True)
        # Net OAM of the cladding: <L_z> ~ Im{ E* (x dE/dy - y dE/dx) }
        E = parts["cladding"]
        dEy, dEx = np.gradient(E, grid.dx)
        lz = np.imag(np.conj(E) * (grid.xx * dEy - grid.yy * dEx))
        norm = np.sum(np.abs(E) ** 2)
        assert abs(np.sum(lz) / norm) < 0.05


class TestTurbulence:
    def test_phase_structure_function(self):
        """D_phi(r) must follow 6.88 (r/r0)^(5/3) in the inertial range."""
        grid = Grid(512, 0.4)
        r0 = 0.05
        gen = PhaseScreenGenerator(grid, r0, l0=0.001, L0=1e3,
                                   rng=np.random.default_rng(7))
        n_screens = 40
        seps = np.array([4, 8, 16, 32])  # pixels, all above the inner scale
        d_num = np.zeros(len(seps))
        for _ in range(n_screens):
            s = gen.screen()
            for i, px in enumerate(seps):
                d = (s[:, px:] - s[:, :-px]) ** 2
                d_num[i] += d.mean() / n_screens
        r = seps * grid.dx
        d_th = 6.88 * (r / r0) ** (5.0 / 3.0)
        # Statistical + finite-outer-scale tolerance: 25 %
        assert np.all(np.abs(d_num - d_th) / d_th < 0.25), (d_num, d_th)

    def test_fried_and_rytov_formulas(self):
        # Spot checks against hand-computed values.
        r0 = fried_r0(1e-14, WL, 1000.0)
        assert r0 == pytest.approx(0.0785, rel=0.02)
        s2 = rytov_variance(1e-14, WL, 1000.0)
        assert 0.1 < s2 < 0.3
