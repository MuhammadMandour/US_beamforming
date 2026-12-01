"""Figures from results/images (proposal Section 7, planned outputs).

Usage:  python make_figures.py
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import config as cfg

BF = ("DAS_rect", "DAS_Hamming", "MV")
LABEL = {"DAS_rect": "DAS rectangular", "DAS_Hamming": "DAS Hamming", "MV": "MV (Capon)"}
IMG = cfg.RESULTS_DIR / "images"


def db(env):
    return 20 * np.log10(env / env.max() + 1e-12)


def cyst_grid(noise):
    """3 beamformers x 2 arrays, -60 dB, first result realisation."""
    s = cfg.SEEDS[0]
    files = [IMG / f"p2_N{n}_{noise}_s{s}.npz" for n in cfg.N_ELEMENTS]
    if not all(f.exists() for f in files):
        print(f"skip cyst figure ({noise}): run run_experiments.py --phantom p2 first")
        return
    fig, axes = plt.subplots(len(files), 3, figsize=(10, 3.6 * len(files)), sharex=True, sharey=True)
    for row, (n, f) in enumerate(zip(cfg.N_ELEMENTS, files)):
        d = np.load(f)
        ext = [d["x"][0] * 1e3, d["x"][-1] * 1e3, d["z"][-1] * 1e3, d["z"][0] * 1e3]
        for col, bf in enumerate(BF):
            ax = axes[row, col]
            ax.imshow(db(d[bf]).T, cmap="gray", vmin=-cfg.DYNAMIC_RANGE_DB, vmax=0, extent=ext, aspect="equal")
            ax.set_title(f"{LABEL[bf]}, N = {n}", fontsize=10)
            if row == len(files) - 1:
                ax.set_xlabel("x [mm]")
            if col == 0:
                ax.set_ylabel("z [mm]")
    fig.suptitle(f"P2 cyst, {noise}, {cfg.DYNAMIC_RANGE_DB} dB range")
    fig.tight_layout()
    out = cfg.FIG_DIR / f"cyst_{noise}.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print("wrote", out.relative_to(cfg.ROOT))


def point_profiles(noise):
    """Lateral profiles through each P1 point, all beamformers, both arrays."""
    pts = cfg.P1_POINTS_MM
    fig, axes = plt.subplots(len(cfg.N_ELEMENTS), len(pts), figsize=(3.2 * len(pts), 3.2 * len(cfg.N_ELEMENTS)),
                             sharey=True, squeeze=False)
    found = False
    for row, n in enumerate(cfg.N_ELEMENTS):
        for col, (px, pz) in enumerate(pts):
            f = IMG / f"p1_N{n}_{noise}_{px}_{pz}.npz"
            ax = axes[row, col]
            if not f.exists():
                ax.set_visible(False)
                continue
            found = True
            d = np.load(f)
            for bf in BF:
                env = d[bf]
                iz = np.unravel_index(np.argmax(env), env.shape)[1]
                ax.plot(d["x"] * 1e3, db(env[:, iz]), label=LABEL[bf])
            ax.axhline(-6, color="k", lw=0.5, ls=":")
            ax.set_ylim(-60, 2)
            ax.set_title(f"N = {n}, point ({px}, {pz}) mm", fontsize=9)
            ax.set_xlabel("x [mm]")
            if col == 0:
                ax.set_ylabel("dB")
    if not found:
        plt.close(fig)
        print(f"skip profiles ({noise}): run run_experiments.py --phantom p1 first")
        return
    axes[0, 0].legend(fontsize=8)
    fig.tight_layout()
    out = cfg.FIG_DIR / f"p1_profiles_{noise}.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print("wrote", out.relative_to(cfg.ROOT))


def main():
    cfg.FIG_DIR.mkdir(exist_ok=True)
    for noise in ("clean", "noisy"):
        cyst_grid(noise)
        point_profiles(noise)


if __name__ == "__main__":
    main()
