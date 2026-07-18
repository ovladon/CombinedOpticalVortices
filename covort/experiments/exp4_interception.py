"""Experiment 4 — leakage and masking versus probe position.

Scans a 10-mm-radius probe aperture across radial offsets at the receiver
plane and records, for the vortex-cladded beam (components tracked
separately) and the equal-total-power Gaussian:

  * leaked DATA power fraction (core component for the cladded beam,
    the full beam for the Gaussian) — azimuthal worst case;
  * eavesdropper SIR (data / mask) for the cladded beam at that position.

In vacuum and at Cn2 = 1e-14 (mean over N_REAL realizations).
Writes results/exp4_interception.npz.
"""

import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from covort.propagation import angular_spectrum_propagate, split_step_turbulent
from covort.turbulence import screens_for_path
from covort.metrics import power_in_bucket
from covort.experiments import common as C
from covort.experiments.exp3_turbulence_montecarlo import _get_setup

OFFSETS = np.linspace(0.02, 0.10, 17)   # m
PROBE_RADIUS = 0.010                    # m
CN2_TURB = 1e-14
N_REAL = 50
N_ANGLES = 16


def _scan(i_core, i_clad, i_gauss, grid):
    """Worst-case leak + SIR at each offset."""
    n_off = len(OFFSETS)
    leak_c = np.zeros(n_off)
    sir_c = np.zeros(n_off)
    leak_g = np.zeros(n_off)
    for oi, off in enumerate(OFFSETS):
        best_leak, best_sir, best_g = 0.0, np.inf, 0.0
        for ang in 2 * np.pi * np.arange(N_ANGLES) / N_ANGLES:
            x0, y0 = off * np.cos(ang), off * np.sin(ang)
            leak = power_in_bucket(i_core, grid, PROBE_RADIUS, x0, y0)
            if leak > best_leak:
                best_leak = leak
                mask = power_in_bucket(i_clad, grid, PROBE_RADIUS, x0, y0)
                best_sir = 10 * np.log10(leak / max(mask, 1e-30))
            best_g = max(best_g, power_in_bucket(i_gauss, grid,
                                                 PROBE_RADIUS, x0, y0))
        leak_c[oi], sir_c[oi], leak_g[oi] = best_leak, best_sir, best_g
    return leak_c, sir_c, leak_g


def _vacuum():
    grid, beams, parts, _ = _get_setup()
    core = angular_spectrum_propagate(parts["core"], grid, C.WAVELENGTH,
                                      C.LINK_LENGTH)
    clad = angular_spectrum_propagate(parts["cladding"], grid, C.WAVELENGTH,
                                      C.LINK_LENGTH)
    gauss = angular_spectrum_propagate(beams["gauss_total"], grid,
                                       C.WAVELENGTH, C.LINK_LENGTH)
    return _scan(np.abs(core) ** 2, np.abs(clad) ** 2, np.abs(gauss) ** 2,
                 grid)


def _turb_one(ri):
    grid, beams, parts, _ = _get_setup()
    rng = np.random.default_rng([C.MASTER_SEED, 99, ri])
    screens = screens_for_path(grid, CN2_TURB, C.WAVELENGTH, C.LINK_LENGTH,
                               C.N_SCREENS, rng=rng,
                               l0=C.INNER_SCALE, L0=C.OUTER_SCALE)
    core = split_step_turbulent(parts["core"], grid, C.WAVELENGTH,
                                C.LINK_LENGTH, screens)
    clad = split_step_turbulent(parts["cladding"], grid, C.WAVELENGTH,
                                C.LINK_LENGTH, screens)
    gauss = split_step_turbulent(beams["gauss_total"], grid, C.WAVELENGTH,
                                 C.LINK_LENGTH, screens)
    return _scan(np.abs(core) ** 2, np.abs(clad) ** 2, np.abs(gauss) ** 2,
                 grid)


def run():
    t0 = time.time()
    vac_leak_c, vac_sir_c, vac_leak_g = _vacuum()
    print(f"vacuum done, {time.time()-t0:.0f}s", flush=True)

    n_off = len(OFFSETS)
    t_leak_c = np.zeros((N_REAL, n_off))
    t_sir_c = np.zeros((N_REAL, n_off))
    t_leak_g = np.zeros((N_REAL, n_off))
    with ProcessPoolExecutor(max_workers=8) as ex:
        for ri, (lc, sc, lg) in enumerate(ex.map(_turb_one, range(N_REAL))):
            t_leak_c[ri], t_sir_c[ri], t_leak_g[ri] = lc, sc, lg
            if (ri + 1) % 10 == 0:
                print(f"  {ri+1}/{N_REAL}, {time.time()-t0:.0f}s", flush=True)

    np.savez_compressed(
        C.results_path("exp4_interception.npz"),
        offsets=OFFSETS, probe_radius=PROBE_RADIUS, cn2=CN2_TURB,
        vac_leak_cladded=vac_leak_c, vac_sir_cladded=vac_sir_c,
        vac_leak_gauss=vac_leak_g,
        turb_leak_cladded=t_leak_c, turb_sir_cladded=t_sir_c,
        turb_leak_gauss=t_leak_g,
    )
    print("vacuum leak cladded:", np.round(vac_leak_c, 6))
    print("vacuum leak gauss:  ", np.round(vac_leak_g, 6))
    print("vacuum SIR cladded: ", np.round(vac_sir_c, 2))


if __name__ == "__main__":
    run()
