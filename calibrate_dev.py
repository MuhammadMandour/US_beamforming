"""Checks on the development realisation only (proposal Section 3.2).

1. Bright-point level: peak of each P2 bright point vs mean speckle intensity (target ~20 dB).
   The point RC scales linearly with amplitude, so the script prints the amplitude
   that would give exactly 20 dB; put it in config.P2_BRIGHT_AMPLITUDE and re-simulate.
2. Background uniformity: mean speckle intensity in the four quadrants of the CR
   background annulus, for the 64-element array (DAS-rect).

Usage:  python calibrate_dev.py
"""

import numpy as np

import config as cfg
import metrics as mt
from beamformers import das_rect_from_matrix
from channels import das_matrix, pixel_grid, to_iq
from run_experiments import load_rf


def das_image(n):
    iq = to_iq(load_rf("p2", n, cfg.DEV_SEED))
    x, z = cfg.P2_SCAN_X, cfg.P2_SCAN_Z
    xp, zp = pixel_grid(x, z)
    env = np.abs(das_rect_from_matrix(das_matrix(iq, xp, zp, n), iq)).reshape(x.size, z.size)
    return env, x, z


def main():
    for n in cfg.N_ELEMENTS:
        env, x, z = das_image(n)
        X, Z = np.meshgrid(x, z, indexing="ij")
        speckle = np.ones_like(env, bool)
        xc, zc = (v * 1e-3 for v in cfg.CYST_CENTER_MM)
        speckle &= np.hypot(X - xc, Z - zc) > (cfg.CYST_RADIUS_MM + 1) * 1e-3
        for bx, bz in cfg.P2_BRIGHT_POINTS_MM:
            speckle &= np.hypot(X - bx * 1e-3, Z - bz * 1e-3) > 2e-3
        mean_int = np.mean(env[speckle] ** 2)

        print(f"\nN = {n}")
        levels = []
        for bx, bz in cfg.P2_BRIGHT_POINTS_MM:
            near = np.hypot(X - bx * 1e-3, Z - bz * 1e-3) < 0.5e-3
            level = 10 * np.log10(env[near].max() ** 2 / mean_int)
            levels.append(level)
            print(f"  bright point ({bx},{bz}) mm: {level:5.1f} dB above mean speckle")
        # Point echo ~ A, speckle intensity independent of A -> level shifts by 20 log10(A_new/A)
        a20 = cfg.P2_BRIGHT_AMPLITUDE * 10 ** ((20 - np.mean(levels)) / 20)
        print(f"  amplitude for 20 dB: {a20:.1f} (current {cfg.P2_BRIGHT_AMPLITUDE})")

        inside, bg = mt.cyst_masks(x, z)
        quads = {"left": X < xc, "right": X >= xc, "top": Z < zc, "bottom": Z >= zc}
        q = {k: 10 * np.log10(np.mean(env[bg & m] ** 2) / np.mean(env[bg] ** 2)) for k, m in quads.items()}
        print("  annulus uniformity (dB vs annulus mean): " +
              ", ".join(f"{k} {v:+.2f}" for k, v in q.items()))


if __name__ == "__main__":
    main()
