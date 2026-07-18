"""Experiment 1 — design sweep of the vortex cladding.

Sweeps the cladding geometry (number of vortices, ring radius, charge
magnitude, cladding power fraction, relative phase) and evaluates, at the
receiver plane z = L after vacuum propagation:

  * moat contrast [dB] (core mean intensity / moat-annulus mean intensity)
  * receiver power-in-bucket (fraction of total power in RX aperture)

The selected design maximizes moat contrast subject to PIB >= PIB_MIN.
Writes results/exp1_design_sweep.csv and results/exp1_best.json.
"""

import csv
import itertools
import json
import time

import numpy as np

from covort.beams import vortex_cladded_beam
from covort.propagation import angular_spectrum_propagate
from covort.metrics import moat_contrast_db, power_in_bucket
from covort.experiments import common as C

N_VORTICES = [6, 8, 10, 12, 16]
R_RING = [0.055, 0.060, 0.065, 0.070, 0.075]      # m
CHARGE = [1, 2, 3]
CLAD_FRACTION = [0.3, 0.5, 0.7]
PHASE_OFFSET = [0.0, np.pi]
W_VORTEX = 0.012                                   # m
PIB_MIN = 0.5                                      # min fraction of power in RX

def _evaluate(combo):
    nv, rr, l, cf, ph = combo
    grid = C.make_grid()
    field, _ = vortex_cladded_beam(
        grid, C.W_CORE, nv, rr, W_VORTEX, l=l,
        cladding_fraction=cf, phase_offset=ph)
    far = angular_spectrum_propagate(field, grid, C.WAVELENGTH,
                                     C.LINK_LENGTH)
    i_far = np.abs(far) ** 2
    return {"n_vortices": nv, "r_ring": rr, "charge": l,
            "clad_fraction": cf, "phase_offset": ph,
            "moat_contrast_db": moat_contrast_db(
                i_far, grid, C.CORE_EVAL_RADIUS, C.MOAT_R_IN, C.MOAT_R_OUT),
            "pib": power_in_bucket(i_far, grid, C.RX_RADIUS)}


def run():
    from concurrent.futures import ProcessPoolExecutor
    t0 = time.time()
    combos = list(itertools.product(N_VORTICES, R_RING, CHARGE,
                                    CLAD_FRACTION, PHASE_OFFSET))
    rows = []
    with ProcessPoolExecutor(max_workers=8) as ex:
        for idx, row in enumerate(ex.map(_evaluate, combos, chunksize=4)):
            rows.append(row)
            if (idx + 1) % 50 == 0:
                print(f"  {idx+1}/{len(combos)} configs, {time.time()-t0:.0f}s",
                      flush=True)

    out_csv = C.results_path("exp1_design_sweep.csv")
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    feasible = [r for r in rows if r["pib"] >= PIB_MIN]
    best = max(feasible, key=lambda r: r["moat_contrast_db"])
    best["w_vortex"] = W_VORTEX
    with open(C.results_path("exp1_best.json"), "w") as f:
        json.dump(best, f, indent=2)
    print("BEST:", json.dumps(best, indent=2))
    return best


if __name__ == "__main__":
    run()
