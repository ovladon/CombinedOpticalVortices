# Scientific assessment of the legacy code (pre-2026 versions)

This document records why the project was rebuilt (`covort/` package) rather
than extended, so that the history in `legacy/` is interpretable.

## What the legacy code did well

- The core physical intuition — surrounding a central beam with a ring of
  off-axis vortices of alternating topological charge to carve a dark
  annulus — is sound and is exactly the configuration the new package
  studies. The alternating-charge idea (net zero orbital angular momentum,
  destructive overlap between neighboring vortex skirts) appears in
  `SimpluAutomat/optical_vortex_simulation.py` and is retained.
- Systematic parameter sweeps with logged outputs.

## Why it could not support a journal submission

1. **No propagation.** All fields were evaluated in a single transverse
   plane with arbitrary units. Claims about beam behavior over distance
   (stability, insulation "during transmission") require solving the wave
   equation; the new package uses the band-limited angular-spectrum method,
   validated against analytic Gaussian diffraction.
2. **Model fields were not modes.** `A * r^|l| * exp(-alpha r^2)` is an
   un-normalized single-ring approximation; power was not defined, so
   "maximize central intensity subject to total power" mixed incompatible
   units.
3. **Bugs in the objective function** (`optical_vortex_ml/optimize_vortices.py`):
   - "Central intensity" was read at index `[150, 150]` of a `(theta, r)`
     meshgrid — i.e., at radius `r_max/2`, not at the beam center.
   - The ring average `I[:, r_indices, :]` indexed the *theta* axis with
     radial indices.
   Optimization results driven by this objective are not meaningful.
4. **Unphysical link budget.** The 10,000 km propagation estimate applied an
   atmospheric attenuation coefficient of 0.1 km^-1 over the whole path,
   i.e. a transmission factor of e^-1000; horizontal atmospheric paths of
   that length do not exist. The new study uses a 1 km horizontal link with
   standard von Karman turbulence (validated phase-screen statistics).
5. **Unsupported security claims.** "Secure communication" was asserted
   without an interception model. The new study replaces this with a
   defined, measurable quantity (worst-case power fraction collected by an
   off-axis probe aperture) and explicitly does not make cryptographic
   claims.
6. **Coaxial superposition variant** (the October 2024 draft): with a common
   axis, only l = 0 components contribute on-axis intensity, and co-axial
   same-charge "twins" reduce to a single vortex with scaled amplitude; the
   off-axis ring geometry is the version with actual design freedom.

## Consequences

- All quantitative results in the manuscript come from the `covort/`
  package (validated by `tests/test_physics.py`), not from legacy scripts.
- Legacy folders are preserved unmodified under `legacy/` for provenance.
