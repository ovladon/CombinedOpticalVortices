"""Experiment 3 — Monte Carlo turbulence comparison.

For each turbulence strength Cn2 and each of N_REALIZATIONS independent
screen stacks, propagates through the SAME screens:

  * the core (data) component of the vortex-cladded beam,
  * its cladding (mask) component,
  * the equal-total-power Gaussian reference.

Because propagation (vacuum steps + phase screens) is linear, the received
cladded beam is exactly the sum of the two propagated components, which
lets us separate data power from mask power in any aperture.

Recorded per realization at the receiver plane (z = L):

  * PIB of the total cladded beam and of the Gaussian [W]
  * receiver SIR = P_core / P_cladding in the RX aperture [dB]
  * eavesdropper leak: max over azimuth of core power collected by an
    off-axis probe aperture at the cladding-ring radius, and the SIR
    (core/cladding) at that position [dB]
  * centroid wander of the core region [m]
  * moat (guard-band) contrast of the total beam [dB]

Seeded per (cn2_index, realization) for reproducibility.
Writes results/exp3_turbulence.npz.
"""

import json
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from covort.propagation import split_step_turbulent
from covort.turbulence import screens_for_path
from covort.metrics import (power_in_bucket, moat_contrast_db, centroid)
from covort.experiments import common as C
from covort.experiments.exp2_propagation import build_beams

PROBE_RADIUS = 0.010   # m, eavesdropper probe aperture radius
N_ANGLES = 16

SCALAR_KEYS = [
    "pib_cladded", "pib_gauss", "pib_core_only",
    "rx_sir_db", "eve_leak_cladded", "eve_sir_db", "eve_leak_gauss",
    "wander_cladded", "wander_gauss",
    "contrast_cladded", "contrast_gauss",
]

_cache = None


def _get_setup():
    global _cache
    if _cache is None:
        grid = C.make_grid()
        with open(C.results_path("exp1_best.json")) as f:
            best = json.load(f)
        beams, parts = build_beams(grid, best, return_parts=True)
        _cache = (grid, beams, parts, best)
    return _cache


def _one_realization(args):
    cn2_idx, real_idx = args
    grid, beams, parts, best = _get_setup()
    cn2 = C.CN2_LEVELS[cn2_idx]
    rng = np.random.default_rng([C.MASTER_SEED, cn2_idx, real_idx])
    screens = screens_for_path(grid, cn2, C.WAVELENGTH, C.LINK_LENGTH,
                               C.N_SCREENS, rng=rng,
                               l0=C.INNER_SCALE, L0=C.OUTER_SCALE)

    core = split_step_turbulent(parts["core"], grid, C.WAVELENGTH,
                                C.LINK_LENGTH, screens)
    clad = split_step_turbulent(parts["cladding"], grid, C.WAVELENGTH,
                                C.LINK_LENGTH, screens)
    gauss = split_step_turbulent(beams["gauss_total"], grid, C.WAVELENGTH,
                                 C.LINK_LENGTH, screens)

    i_core = np.abs(core) ** 2
    i_clad = np.abs(clad) ** 2
    i_tot = np.abs(core + clad) ** 2
    i_gauss = np.abs(gauss) ** 2

    out = {}
    out["pib_cladded"] = power_in_bucket(i_tot, grid, C.RX_RADIUS)
    out["pib_gauss"] = power_in_bucket(i_gauss, grid, C.RX_RADIUS)
    out["pib_core_only"] = power_in_bucket(i_core, grid, C.RX_RADIUS)

    p_core_rx = power_in_bucket(i_core, grid, C.RX_RADIUS)
    p_clad_rx = power_in_bucket(i_clad, grid, C.RX_RADIUS)
    out["rx_sir_db"] = 10 * np.log10(p_core_rx / max(p_clad_rx, 1e-30))

    # Eavesdropper probe on the cladding ring: position of maximum leaked
    # data power; SIR there.
    best_leak, best_sir = 0.0, np.inf
    for ang in 2 * np.pi * np.arange(N_ANGLES) / N_ANGLES:
        x0 = best["r_ring"] * np.cos(ang)
        y0 = best["r_ring"] * np.sin(ang)
        leak = power_in_bucket(i_core, grid, PROBE_RADIUS, x0, y0)
        if leak > best_leak:
            best_leak = leak
            mask = power_in_bucket(i_clad, grid, PROBE_RADIUS, x0, y0)
            best_sir = 10 * np.log10(leak / max(mask, 1e-30))
        # Gaussian leak computed once below at the same radius (azimuthal max).
    out["eve_leak_cladded"] = best_leak
    out["eve_sir_db"] = best_sir
    out["eve_leak_gauss"] = max(
        power_in_bucket(i_gauss, grid, PROBE_RADIUS,
                        best["r_ring"] * np.cos(a),
                        best["r_ring"] * np.sin(a))
        for a in 2 * np.pi * np.arange(N_ANGLES) / N_ANGLES)

    cx, cy = centroid(i_tot, grid, within_radius=C.RX_RADIUS * 2)
    out["wander_cladded"] = float(np.hypot(cx, cy))
    cx, cy = centroid(i_gauss, grid, within_radius=C.RX_RADIUS * 2)
    out["wander_gauss"] = float(np.hypot(cx, cy))

    out["contrast_cladded"] = moat_contrast_db(
        i_tot, grid, C.CORE_EVAL_RADIUS, C.MOAT_R_IN, C.MOAT_R_OUT)
    out["contrast_gauss"] = moat_contrast_db(
        i_gauss, grid, C.CORE_EVAL_RADIUS, C.MOAT_R_IN, C.MOAT_R_OUT)
    return cn2_idx, real_idx, out


def run():
    n_cn2 = len(C.CN2_LEVELS)
    n_real = C.N_REALIZATIONS
    data = {k: np.zeros((n_cn2, n_real)) for k in SCALAR_KEYS}

    jobs = [(ci, ri) for ci in range(n_cn2) for ri in range(n_real)]
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=8) as ex:
        for k, (ci, ri, out) in enumerate(
                ex.map(_one_realization, jobs, chunksize=2)):
            for key in SCALAR_KEYS:
                data[key][ci, ri] = out[key]
            if (k + 1) % 40 == 0:
                print(f"  {k+1}/{len(jobs)} realizations, "
                      f"{time.time()-t0:.0f}s", flush=True)

    np.savez_compressed(C.results_path("exp3_turbulence.npz"),
                        cn2_levels=np.array(C.CN2_LEVELS), **data)
    for ci, cn2 in enumerate(C.CN2_LEVELS):
        print(f"\nCn2 = {cn2:.0e}")
        for k in SCALAR_KEYS:
            v = data[k][ci]
            print(f"  {k:18s}: mean={v.mean():.4g}  std={v.std():.3g}")
        for k in ("pib_cladded", "pib_gauss"):
            v = data[k][ci]
            print(f"  scint[{k}]: {v.var()/v.mean()**2:.4f}")


if __name__ == "__main__":
    run()
