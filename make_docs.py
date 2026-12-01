"""Illustrations for the README (docs/): result charts and app screenshots.

Usage:
    python make_docs.py charts        # needs results/*_summary.csv and figures/
    python make_docs.py screenshots   # needs the simulator running on localhost:8501
"""

import csv
import shutil
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import config as cfg

DOCS = cfg.ROOT / "docs"
BF = ["DAS-rect", "DAS-Hamming", "MV"]
LABEL = {"DAS-rect": "DAS rectangular", "DAS-Hamming": "DAS Hamming", "MV": "MV (Capon)"}
# validated categorical palette (light): blue, orange, aqua
COLOR = {"DAS-rect": "#2a78d6", "DAS-Hamming": "#eb6834", "MV": "#1baf7a"}
MARK = {"DAS-rect": "o", "DAS-Hamming": "s", "MV": "D"}
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"

plt.rcParams.update({
    "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF,
    "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.titlecolor": INK, "axes.titleweight": "semibold", "axes.titlesize": 11.5,
    "font.size": 10, "font.family": "sans-serif",
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.7, "axes.axisbelow": True,
})


def load(name):
    with open(cfg.RESULTS_DIR / f"{name}_summary.csv") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["N"] = int(r["N"])
        r["noise"] = r["noise"] == "True"
    return rows


def val(row, key):
    v = row.get(key, "")
    return float(v) if v not in ("", None) else np.nan


def pick(rows, **kw):
    return [r for r in rows if all(r[k] == v for k, v in kw.items())]


def suptitle(fig, title, sub):
    fig.text(0.012, 0.975, title, ha="left", va="top", fontsize=14, fontweight="bold", color=INK)
    fig.text(0.012, 0.925, sub, ha="left", va="top", fontsize=10, color=INK2)


# ---------------------------------------------------------------- charts
def fwhm_chart():
    rows = load("p1")
    depths = [20, 30, 40]
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.2), sharex=True, sharey=True)
    for i, noisy in enumerate((False, True)):
        for j, n in enumerate(cfg.N_ELEMENTS):
            ax = axes[i, j]
            th = [val(pick(rows, N=n, noise=noisy, target=f"(0,{d})", beamformer="DAS-rect")[0],
                      "theory_FWHM_mm_mean") for d in depths]
            ax.plot(depths, th, color=INK2, lw=1.5, ls=(0, (4, 3)))
            ends = [("theory", th[-1], INK2)]
            for bf in BF:
                rs = [pick(rows, N=n, noise=noisy, target=f"(0,{d})", beamformer=bf)[0] for d in depths]
                m = [val(r, "FWHM_mm_mean") for r in rs]
                s = [val(r, "FWHM_mm_std") for r in rs]
                ax.errorbar(depths, m, yerr=s if noisy else None, color=COLOR[bf], lw=2, marker=MARK[bf],
                            ms=7, mec=SURF, mew=1.5, capsize=3, elinewidth=1.2)
                ends.append((LABEL[bf], m[-1], INK))
            # direct end labels, pushed apart so they never overlap
            ends.sort(key=lambda e: e[1])
            gap, ys = 0.075, []
            for _, yv, _ in ends:
                ys.append(max(yv, ys[-1] + gap) if ys else yv)
            for (txt, yv, col), yl in zip(ends, ys):
                ax.annotate(txt, (depths[-1], yv), xytext=(44, yl), textcoords=("offset points", "data"),
                            va="center", fontsize=9, color=col,
                            arrowprops=dict(arrowstyle="-", color=GRID, lw=0.8, shrinkA=0, shrinkB=4))
            ax.set_title(f"N = {n}  ·  {'20 dB SNR (mean ± std, 5 seeds)' if noisy else 'noiseless'}",
                         loc="left")
            ax.set_xticks(depths)
            ax.set_xlim(17, 50)
            if i == 1:
                ax.set_xlabel("depth z [mm]")
            if j == 0:
                ax.set_ylabel("lateral FWHM [mm]")
    fig.legend([plt.Line2D([], [], color=COLOR[b], marker=MARK[b], lw=2) for b in BF] +
               [plt.Line2D([], [], color=INK2, ls=(0, (4, 3)))], [LABEL[b] for b in BF] + ["theory"],
               loc="upper right", ncol=4, frameon=False, bbox_to_anchor=(0.99, 0.985))
    suptitle(fig, "Lateral resolution on isolated points (P1)", "lower is better · points at x = 0")
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(DOCS / "fwhm_vs_depth.png", dpi=160)
    plt.close(fig)


def contrast_chart():
    rows = pick(load("p2"), target="cyst")
    groups = [(128, False), (128, True), (64, False), (64, True)]
    names = [f"N={n}\n{'20 dB SNR' if nz else 'noiseless'}" for n, nz in groups]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    w = 0.26
    x = np.arange(len(groups))
    for ax, key, title in ((axes[0], "gCNR", "gCNR  (higher is better, max 1)"),
                           (axes[1], "CR_dB", "Contrast ratio CR [dB]  (more negative = darker cyst)")):
        for k, bf in enumerate(BF):
            m = [val(pick(rows, N=n, noise=nz, beamformer=bf)[0], f"{key}_mean") for n, nz in groups]
            s = [val(pick(rows, N=n, noise=nz, beamformer=bf)[0], f"{key}_std") for n, nz in groups]
            xs = x + (k - 1) * w
            if key == "gCNR":  # zoomed axis -> dots, not bars (bars must start at zero)
                ax.errorbar(xs, m, yerr=s, fmt=MARK[bf], color=COLOR[bf], ms=9, mec=SURF, mew=1.5,
                            capsize=3, elinewidth=1.2, label=LABEL[bf])
            else:
                ax.bar(xs, m, width=w - 0.02, color=COLOR[bf], edgecolor=SURF, linewidth=1.5, label=LABEL[bf],
                       yerr=s, error_kw=dict(ecolor=INK2, elinewidth=1, capsize=2.5))
        ax.set_xticks(x, names)
        ax.set_title(title, loc="left")
        ax.grid(axis="x", visible=False)
    axes[0].set_ylim(0.89, 1.005)
    for xb in x[:-1] + 0.5:
        axes[0].axvline(xb, color=GRID, lw=0.8)
    axes[0].grid(axis="x", visible=False)
    axes[1].set_ylim(-50, 0)
    axes[1].axhline(0, color=INK2, lw=0.8)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper right", ncol=3, frameon=False,
               bbox_to_anchor=(0.99, 0.985))
    suptitle(fig, "Cyst contrast (P2)", "mean ± std over 5 speckle realisations")
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    fig.savefig(DOCS / "contrast.png", dpi=160)
    plt.close(fig)


def runtime_chart():
    rows = pick(load("p2"), target="cyst")
    fig, ax = plt.subplots(figsize=(11, 3.6))
    labels, vals, cols = [], [], []
    for n in cfg.N_ELEMENTS:
        for bf in BF:
            labels.append(f"{LABEL[bf]}, N={n}")
            vals.append(val(pick(rows, N=n, noise=False, beamformer=bf)[0], "time_s_mean"))
            cols.append(COLOR[bf])
    y = np.arange(len(labels))[::-1]
    ax.barh(y, vals, color=cols, height=0.62, edgecolor=SURF, linewidth=1.5)
    ax.set_xscale("log")
    ax.set_yticks(y, labels)
    for yi, v in zip(y, vals):
        ax.annotate(f"{v * 1e3:.1f} ms" if v < 1 else f"{v:.1f} s", (v, yi), xytext=(5, 0),
                    textcoords="offset points", va="center", fontsize=9, color=INK)
    ax.set_xlim(5e-4, 60)
    ax.set_xlabel("beamforming time per cyst image [s], log scale")
    ax.grid(axis="y", visible=False)
    suptitle(fig, "Run time", "≈21k pixels, mean of 5 realisations. DAS-rect = sparse dasmtx product; "
             "Hamming = weighted sum of the already-delayed channels (matrix build not counted)")
    fig.tight_layout(rect=(0, 0, 1, 0.84))
    fig.savefig(DOCS / "runtime.png", dpi=160)
    plt.close(fig)


def charts():
    DOCS.mkdir(exist_ok=True)
    fwhm_chart()
    contrast_chart()
    runtime_chart()
    for name in ("cyst_clean.png", "simulation_overview.png"):
        src = cfg.FIG_DIR / name
        if src.exists():
            shutil.copy(src, DOCS / name)
    print("charts written to docs/")


# ---------------------------------------------------------------- screenshots
def screenshots(url="http://localhost:8501"):
    from playwright.sync_api import sync_playwright

    DOCS.mkdir(exist_ok=True)
    with sync_playwright() as p:
        browser = p.chromium.launch(channel="msedge")
        page = browser.new_page(viewport={"width": 1500, "height": 950}, device_scale_factor=1.5)

        page.goto(url)
        page.get_by_role("button", name="Run simulation").wait_for(timeout=60000)
        page.wait_for_timeout(1500)
        page.screenshot(path=str(DOCS / "app_start.png"))

        def run_preset(name, timeout_s):
            page.get_by_role("combobox", name="Preset").click()
            page.get_by_role("option", name=name).click()
            page.wait_for_timeout(1500)
            page.get_by_role("button", name="Run simulation").click()
            page.wait_for_timeout(2500)
            page.locator('[data-testid="stProgress"]').wait_for(state="detached", timeout=timeout_s * 1000)
            page.get_by_role("tab", name="B-mode images").click()
            page.wait_for_timeout(4000)

        def tab(name, file):
            page.get_by_role("tab", name=name).click()
            page.wait_for_timeout(2500)
            page.screenshot(path=str(DOCS / file))

        run_preset("E1 · cyst, 128 elements", 300)
        page.screenshot(path=str(DOCS / "app_cyst_images.png"))
        tab("Metrics", "app_cyst_metrics.png")
        tab("Phantom & RF", "app_phantom_rf.png")

        run_preset("E1 · points, 128 elements", 300)
        tab("Point profiles", "app_point_profiles.png")
        tab("Run history", "app_history.png")
        browser.close()
    print("screenshots written to docs/")


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "charts"
    charts() if what == "charts" else screenshots()

