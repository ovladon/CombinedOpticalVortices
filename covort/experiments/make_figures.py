"""Generate all manuscript figures from the experiment result files.

Reads results/exp*.npz|csv|json, writes paper/figures/fig*.pdf (vector, for
LaTeX) and results/fig*.png (for quick viewing).
"""

import json
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from covort.experiments import common as C

FIGDIR = os.path.join(os.path.dirname(__file__), "..", "..", "paper", "figures")

# Okabe-Ito, fixed assignment (see common.COLORS)
CB = C.COLORS["cladded"]
CG = C.COLORS["gauss_total"]
CO = C.COLORS["core_only"]
CE = C.COLORS["extra"]

plt.rcParams.update({
    "font.size": 8.5,
    "axes.labelsize": 8.5,
    "legend.fontsize": 7.5,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "lines.linewidth": 1.6,
    "figure.dpi": 300,
    "savefig.bbox": "tight",
})


def _save(fig, name):
    os.makedirs(FIGDIR, exist_ok=True)
    fig.savefig(os.path.join(FIGDIR, f"{name}.pdf"))
    fig.savefig(C.results_path(f"{name}.png"))
    plt.close(fig)
    print(f"wrote {name}")


def fig1_beam_structure():
    """Intensity maps at z=0 and z=L, and radial profiles."""
    d = np.load(C.results_path("exp2_propagation.npz"))
    crop = float(d["crop_length"])  # physical side of stored maps
    ext = [-crop / 2 * 100, crop / 2 * 100] * 2  # cm

    fig = plt.figure(figsize=(4.7, 4.6))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.15, 1],
                          hspace=0.45, wspace=0.35)
    panels = [("map_cladded_z0", "(a) cladded, z = 0"),
              ("map_cladded_z1000", "(b) cladded, z = 1 km"),
              ("map_gauss_total_z1000", "(c) Gaussian, z = 1 km")]
    for col, (key, title) in enumerate(panels):
        ax = fig.add_subplot(gs[0, col])
        m = d[key]
        im = ax.imshow(m / m.max(), extent=ext, origin="lower",
                       cmap="viridis", vmin=0, vmax=1)
        ax.set_title(title, fontsize=7.5)
        ax.set_xlabel("x [cm]", fontsize=7)
        if col == 0:
            ax.set_ylabel("y [cm]", fontsize=7)
        else:
            ax.set_yticklabels([])
        ax.tick_params(labelsize=6.5)
    cb = fig.colorbar(im, ax=fig.axes, location="top", shrink=0.6,
                      pad=0.22, aspect=35)
    cb.set_label("normalized intensity", fontsize=7)
    cb.ax.tick_params(labelsize=6.5)

    ax = fig.add_subplot(gs[1, :])
    r = d["prof_r"] * 100
    for key, color, label in [("prof_cladded_z1000", CB, "vortex-cladded"),
                              ("prof_gauss_total_z1000", CG, "Gaussian")]:
        p = d[key]
        ax.semilogy(r, p / p.max(), color=color, label=label)
    ax.axvspan(C.MOAT_R_IN * 100, C.MOAT_R_OUT * 100, alpha=0.15,
               color="gray", label="guard band")
    ax.set_xlim(0, 12)
    ax.set_ylim(1e-6, 2)
    ax.set_xlabel("radius [cm]")
    ax.set_ylabel("normalized intensity")
    ax.set_title("(d) radial profile, z = 1 km", fontsize=8)
    ax.legend(frameon=False)
    _save(fig, "fig1_structure")


def fig2_vacuum_evolution():
    d = np.load(C.results_path("exp2_propagation.npz"))
    z = d["distances"] / 1000.0
    fig, axes = plt.subplots(1, 2, figsize=(4.7, 2.1))
    series = [("cladded", CB), ("gauss_total", CG), ("core_only", CO)]
    for name, color in series:
        axes[0].plot(z, d[f"contrast_{name}"], color=color,
                     label=C.BEAM_LABELS[name])
        axes[1].plot(z, d[f"pib_{name}"], color=color)
    axes[0].set_xlabel("z [km]")
    axes[0].set_ylabel("guard-band contrast [dB]")
    axes[0].legend(frameon=False, fontsize=6.5)
    axes[1].set_xlabel("z [km]")
    axes[1].set_ylabel("power in RX aperture [frac.]")
    axes[1].set_ylim(0, 1)
    for ax, lab in zip(axes, "ab"):
        ax.set_title(f"({lab})", fontsize=8, loc="left")
    _save(fig, "fig2_vacuum")


def fig3_turbulence():
    d = np.load(C.results_path("exp3_turbulence.npz"))
    cn2 = d["cn2_levels"]
    fig, axes = plt.subplots(2, 2, figsize=(4.7, 4.2))

    ax = axes[0, 0]
    for key, color, label in [("pib_cladded", CB, "vortex-cladded"),
                              ("pib_gauss", CG, "Gaussian")]:
        v = d[key]
        ax.errorbar(cn2, v.mean(1), yerr=v.std(1), color=color, marker="o",
                    ms=3.5, capsize=2, label=label)
    ax.set_xscale("log")
    ax.set_ylabel("power in RX aperture [frac.]")
    ax.set_ylim(0, 1)
    ax.legend(frameon=False)

    ax = axes[0, 1]
    for key, color in [("pib_cladded", CB), ("pib_gauss", CG)]:
        v = d[key]
        si = v.var(1) / v.mean(1) ** 2
        ax.loglog(cn2, si, color=color, marker="o", ms=3.5)
    ax.set_ylabel(r"aperture scintillation $\sigma_P^2$")

    ax = axes[1, 0]
    for key, color in [("wander_cladded", CB), ("wander_gauss", CG)]:
        v = d[key] * 1000
        ax.errorbar(cn2, v.mean(1), yerr=v.std(1), color=color, marker="o",
                    ms=3.5, capsize=2)
    ax.set_xscale("log")
    ax.set_ylabel("centroid wander [mm]")

    ax = axes[1, 1]
    v = d["rx_sir_db"]
    ax.errorbar(cn2, v.mean(1), yerr=v.std(1), color=CB, marker="o", ms=3.5,
                capsize=2, label="receiver SIR")
    v = d["eve_sir_db"]
    ax.errorbar(cn2, v.mean(1), yerr=v.std(1), color=CE, marker="s", ms=3.5,
                capsize=2, label="probe SIR (ring)")
    ax.set_xscale("log")
    ax.axhline(0, color="gray", lw=0.8, ls=":")
    ax.set_ylabel("signal-to-interference [dB]")
    ax.legend(frameon=False)

    for ax, lab in zip(axes.flat, "abcd"):
        ax.set_xlabel(r"$C_n^2$ [m$^{-2/3}$]")
        ax.set_title(f"({lab})", fontsize=8, loc="left")
    fig.tight_layout()
    _save(fig, "fig3_turbulence")


def fig4_interception():
    d = np.load(C.results_path("exp4_interception.npz"))
    off = d["offsets"] * 100
    fig, axes = plt.subplots(1, 2, figsize=(4.7, 2.2))

    ax = axes[0]
    ax.semilogy(off, d["vac_leak_cladded"], color=CB,
                label="cladded: data leak (vacuum)")
    ax.semilogy(off, d["turb_leak_cladded"].mean(0), color=CB, ls="--",
                label="cladded: data leak (turb.)")
    ax.semilogy(off, d["vac_leak_gauss"], color=CG,
                label="Gaussian (vacuum)")
    ax.semilogy(off, d["turb_leak_gauss"].mean(0), color=CG, ls="--",
                label="Gaussian (turb.)")
    ax.set_xlabel("probe offset [cm]")
    ax.set_ylabel("intercepted data power [frac.]")
    ax.legend(frameon=False, fontsize=6)

    ax = axes[1]
    ax.plot(off, d["vac_sir_cladded"], color=CE, label="vacuum")
    m = d["turb_sir_cladded"]
    ax.plot(off, m.mean(0), color=CE, ls="--", label="turbulence (mean)")
    ax.fill_between(off, m.mean(0) - m.std(0), m.mean(0) + m.std(0),
                    color=CE, alpha=0.2)
    ax.axhline(0, color="gray", lw=0.8, ls=":")
    ax.set_xlabel("probe offset [cm]")
    ax.set_ylabel("probe SIR [dB]")
    ax.legend(frameon=False, fontsize=6.5)
    for ax, lab in zip(axes, "ab"):
        ax.set_title(f"({lab})", fontsize=8, loc="left")
    fig.tight_layout()
    _save(fig, "fig4_interception")


def fig5_design_sweep():
    import csv
    rows = []
    with open(C.results_path("exp1_design_sweep.csv")) as f:
        for row in csv.DictReader(f):
            rows.append({k: float(v) for k, v in row.items()})
    with open(C.results_path("exp1_best.json")) as f:
        best = json.load(f)

    fig, axes = plt.subplots(1, 2, figsize=(4.7, 2.2))
    ax = axes[0]
    sel = [r for r in rows
           if r["charge"] == best["charge"]
           and r["phase_offset"] == best["phase_offset"]
           and r["clad_fraction"] == best["clad_fraction"]]
    for nv, marker in zip(sorted({r["n_vortices"] for r in sel}),
                          ["o", "s", "^", "D", "v"]):
        pts = sorted((r["r_ring"], r["moat_contrast_db"]) for r in sel
                     if r["n_vortices"] == nv)
        ax.plot([p[0] * 100 for p in pts], [p[1] for p in pts],
                marker=marker, ms=3.5, label=f"N = {int(nv)}")
    ax.set_xlabel("ring radius [cm]")
    ax.set_ylabel("guard-band contrast [dB]")
    ax.legend(frameon=False, fontsize=6.5, ncol=2)

    ax = axes[1]
    ax.scatter([r["pib"] for r in rows], [r["moat_contrast_db"] for r in rows],
               s=8, alpha=0.4, color=CB, edgecolors="none")
    ax.scatter([best["pib"]], [best["moat_contrast_db"]], s=40, marker="*",
               color=CE, zorder=5, label="selected design")
    ax.set_xlabel("power in RX aperture [frac.]")
    ax.set_ylabel("guard-band contrast [dB]")
    ax.legend(frameon=False, fontsize=6.5)
    for ax, lab in zip(axes, "ab"):
        ax.set_title(f"({lab})", fontsize=8, loc="left")
    fig.tight_layout()
    _save(fig, "fig5_design")


if __name__ == "__main__":
    fig1_beam_structure()
    fig2_vacuum_evolution()
    fig3_turbulence()
    fig4_interception()
    fig5_design_sweep()
