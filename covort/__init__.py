"""covort — physically consistent simulation of vortex-cladded optical beams.

A Gaussian data channel surrounded by a ring of off-axis optical vortices
("vortex cladding") that carves an annular dark moat around the core.
Includes band-limited angular-spectrum propagation, von Karman split-step
turbulence, and channel metrics for free-space optical links.
"""

from covort.grid import Grid
from covort.beams import gaussian, off_axis_vortex, vortex_cladded_beam, normalize_power
from covort.propagation import angular_spectrum_propagate, split_step_turbulent
from covort.turbulence import PhaseScreenGenerator, fried_r0, rytov_variance
from covort import metrics

__version__ = "1.0.0"
