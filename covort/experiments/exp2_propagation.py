"""Experiment 2 — vacuum propagation dynamics of the selected design.

Propagates the selected vortex-cladded beam (from exp1) and the two reference
beams to a set of distances, recording 2D intensity maps, radial profiles,
moat contrast, and receiver PIB versus z.

Writes results/exp2_propagation.npz.
"""

import json

import numpy as np

from covort.beams import vortex_cladded_beam, gaussian, normalize_power
from covort.propagation import angular_spectrum_propagate
from covort.metrics import moat_contrast_db, power_in_bucket
from covort.experiments import common as C

DISTANCES = [0.0, 250.0, 500.0, 750.0, 1000.0, 1500.0, 2000.0]


def build_beams(grid, best, return_parts=False):
    """The three beams compared throughout the study, all built consistently.

    cladded : 1 W composite (core + vortex cladding), exp1-selected design.
    gauss_total : 1 W Gaussian with the same core waist (all power in data).
    core_only : the cladded beam's core alone (its share of the power).
    """
    cladded, parts = vortex_cladded_beam(
        grid, C.W_CORE, int(best["n_vortices"]), best["r_ring"],
        best["w_vortex"], l=int(best["charge"]),
        cladding_fraction=best["clad_fraction"],
        phase_offset=best["phase_offset"])
    gauss_total = normalize_power(gaussian(grid, C.W_CORE), grid, 1.0)
    beams = {"cladded": cladded, "gauss_total": gauss_total,
             "core_only": parts["core"]}
    if return_parts:
        return beams, parts
    return beams


def run():
    grid = C.make_grid()
    with open(C.results_path("exp1_best.json")) as f:
        best = json.load(f)
    beams = build_beams(grid, best)

    maps = {}
    contrast = {k: [] for k in beams}
    pib = {k: [] for k in beams}
    profiles = {}
    for name, field in beams.items():
        for z in DISTANCES:
            out = angular_spectrum_propagate(field, grid, C.WAVELENGTH, z)
            i = np.abs(out) ** 2
            contrast[name].append(
                moat_contrast_db(i, grid, C.CORE_EVAL_RADIUS,
                                 C.MOAT_R_IN, C.MOAT_R_OUT))
            pib[name].append(power_in_bucket(i, grid, C.RX_RADIUS))
            if z in (0.0, C.LINK_LENGTH):
                # Store a cropped map (central 1/2 of the window) to keep files small.
                n4 = grid.n // 4
                maps[f"{name}_z{int(z)}"] = i[n4:-n4, n4:-n4].astype(np.float32)
                r, p = C.radial_profile(i, grid)
                profiles[f"{name}_z{int(z)}"] = p.astype(np.float32)
                profiles["r"] = r.astype(np.float32)

    np.savez_compressed(
        C.results_path("exp2_propagation.npz"),
        distances=np.array(DISTANCES),
        **{f"contrast_{k}": np.array(v) for k, v in contrast.items()},
        **{f"pib_{k}": np.array(v) for k, v in pib.items()},
        **{f"map_{k}": v for k, v in maps.items()},
        **{f"prof_{k}": v for k, v in profiles.items()},
        crop_length=grid.length / 2,
    )
    for k in beams:
        print(f"{k}: contrast(z) dB = {np.round(contrast[k], 2)}")
        print(f"{k}: PIB(z) = {np.round(pib[k], 3)}")


if __name__ == "__main__":
    run()
