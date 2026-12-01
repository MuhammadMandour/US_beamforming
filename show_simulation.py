"""Look at what SIMUS produced: phantom -> raw RF channel data -> DAS B-mode.

Usage:  python show_simulation.py [--seed 1]
Writes figures/simulation_overview.png
"""

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import config as cfg
from beamformers import das_rect_from_matrix
from channels import das_matrix, pixel_grid, to_iq
from phantoms import make_p1, make_p2
from run_experiments import load_rf


def bmode(rf, n, x, z):
    iq = to_iq(rf)
    xp, zp = pixel_grid(x, z)
    env = np.abs(das_rect_from_matrix(das_matrix(iq, xp, zp, n), iq)).reshape(x.size, z.size)
    return 20 * np.log10(env / env.max() + 1e-12)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=cfg.SEEDS[0])
    s = ap.parse_args().seed

    fig, ax = plt.subplots(2, 4, figsize=(17, 8.5))
    xb = np.arange(-10e-3, 10e-3 + 1e-9, 0.1e-3)
    zb = np.arange(15e-3, 45e-3 + 1e-9, 0.05e-3)
    ext = [xb[0] * 1e3, xb[-1] * 1e3, zb[-1] * 1e3, zb[0] * 1e3]

    for row, ph in enumerate(("p1", "p2")):
        # 1. Phantom
        x, z, rc = make_p1() if ph == "p1" else make_p2(s)
        a = ax[row, 0]
        if ph == "p1":
            a.scatter(x * 1e3, z * 1e3, s=40, c="k")
        else:
            a.scatter(x * 1e3, z * 1e3, s=0.05, c=np.abs(rc), cmap="gray_r", vmin=0, vmax=2)
            bp = np.array(cfg.P2_BRIGHT_POINTS_MM)
            a.scatter(bp[:, 0], bp[:, 1], s=40, c="r", label="bright points")
            a.legend(loc="lower right", fontsize=8)
        a.set_xlim(-12, 12); a.set_ylim(45, 15); a.set_aspect("equal")
        n_txt = f"{len(x):,} scatterers"
        a.set_title(f"{ph.upper()} phantom ({n_txt})", fontsize=10)
        a.set_xlabel("x [mm]"); a.set_ylabel("z [mm]")
        # array footprint at z = 0 is above the plot; mark aperture widths
        for n, col in zip(cfg.N_ELEMENTS, ("tab:blue", "tab:orange")):
            half = n * 0.3 / 2
            a.plot([-half, half], [15.4, 15.4], color=col, lw=4, label=f"{n}-el aperture")

        # 2. Raw RF channel data (128 elements)
        rf = load_rf(ph, 128, None if ph == "p1" else s)
        t_us = np.arange(rf.shape[0]) / cfg.FS * 1e6
        a = ax[row, 1]
        lim = np.percentile(np.abs(rf), 99.5)
        a.imshow(rf, aspect="auto", cmap="gray", vmin=-lim, vmax=lim,
                 extent=[0.5, rf.shape[1] + 0.5, t_us[-1], t_us[0]])
        a.set_title(f"{ph.upper()} raw RF, 128 channels (fs = 20 MHz)", fontsize=10)
        a.set_xlabel("element"); a.set_ylabel("time [µs]")

        # 3-4. DAS B-mode, 128 and 64 elements
        for k, n in enumerate(cfg.N_ELEMENTS):
            rf_n = load_rf(ph, n, None if ph == "p1" else s)
            a = ax[row, 2 + k]
            a.imshow(bmode(rf_n, n, xb, zb).T, cmap="gray", vmin=-60, vmax=0, extent=ext)
            a.set_title(f"{ph.upper()} DAS B-mode, N = {n}, 0° plane wave", fontsize=10)
            a.set_xlabel("x [mm]"); a.set_ylabel("z [mm]")

    fig.suptitle(f"SIMUS simulation (P2 realisation {s}): phantom → RF channel data → beamformed image (−60 dB)")
    fig.tight_layout()
    cfg.FIG_DIR.mkdir(exist_ok=True)
    out = cfg.FIG_DIR / "simulation_overview.png"
    fig.savefig(out, dpi=130)
    print("wrote", out.relative_to(cfg.ROOT))


if __name__ == "__main__":
    main()
