# CombinedOpticalVortices — vortex-cladded optical beams

**A Gaussian data channel surrounded by a ring of alternating-charge optical
vortices ("vortex cladding") that forms a dark guard band and an unmodulated
masking layer around a free-space optical link.**

The `covort` package designs the composite beam, propagates it with the
band-limited angular-spectrum method, drives it through von Kármán
atmospheric turbulence (split-step phase screens with subharmonic
compensation), and evaluates channel metrics — receiver power-in-bucket,
aperture scintillation, guard-band contrast, beam wander, and the
signal-to-interference ratio seen by an off-axis probe (spatial-confinement
/ masking analysis).

All physics is validated against analytic results in `tests/test_physics.py`
(Gaussian diffraction, energy conservation, vortex null preservation,
Kolmogorov phase structure function).

## Concept

```
        outer region
      ~ vortex cladding ~      N off-axis vortices, alternating charges ±l,
     /  dark guard band  \     on a ring of radius R — unmodulated "mask"
    |    Gaussian core    |    data-carrying channel (all modulation here)
     \                   /
      ~ ~ ~ ~ ~ ~ ~ ~ ~ ~
```

Only the core carries data. The cladding (a) keeps a quantified dark guard
band between the data channel and its surroundings, and (b) buries the weak
data power that leaks sideways under unmodulated light, degrading the
signal-to-interference ratio of a simple intensity-detecting probe while the
on-axis receiver stays signal-dominated. This is a *spatial confinement and
masking* property measured under turbulence — not a cryptographic security
guarantee (see the manuscript for the threat-model discussion).

## Install & run

```bash
pip install -r requirements.txt
python -m pytest tests/ -q                       # physics validation
python -m covort.experiments.exp1_design_sweep   # cladding design sweep
python -m covort.experiments.exp2_propagation    # vacuum propagation study
python -m covort.experiments.exp3_turbulence_montecarlo   # Monte Carlo
python -m covort.experiments.exp4_interception   # leakage/masking scan
python -m covort.experiments.make_figures        # manuscript figures
```

Experiments are seeded and write `.npz`/`.csv` data plus figures to
`results/`. All physical parameters are frozen in
`covort/experiments/common.py` (1550 nm, 1 km horizontal path, Cn² from
1e-15 to 1e-13 m^-2/3).

## Repository layout

| Path | Content |
|---|---|
| `covort/` | simulation package (grid, beams, propagation, turbulence, metrics) |
| `covort/experiments/` | the four numbered experiments + figure generation |
| `tests/` | analytic validation suite |
| `paper/` | LaTeX manuscript |
| `results/` | generated data and figures |
| `docs/ASSESSMENT.md` | why the 2024 legacy code was rebuilt |
| `legacy/` | original exploratory scripts (2024, unmodified, provenance only) |

## License

**PolyForm Noncommercial 1.0.0** — free for research, teaching, and other
noncommercial use. **Commercial use requires a separate license**; see
[COMMERCIAL-LICENSE.md](COMMERCIAL-LICENSE.md). Please cite via
[CITATION.cff](CITATION.cff).
