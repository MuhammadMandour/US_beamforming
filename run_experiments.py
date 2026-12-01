"""Beamform the simulated data and compute metrics (proposal steps 3.6.3-3.6.5).

Usage:
    python run_experiments.py --phantom p1
    python run_experiments.py --phantom p2
    python run_experiments.py --phantom p1 --elements 128 --quick   # fast smoke test

Writes results/<phantom>_metrics.csv (one row per run) and
results/<phantom>_summary.csv (mean +- std over realisations), plus envelope
images in results/images/ for make_figures.py.
"""

import argparse
import csv
import time

import numpy as np

import config as cfg
import metrics as mt
from beamformers import das_rect_from_matrix, das_weighted, mv_ustb
from channels import add_noise, das_matrix, delayed_channels, noise_sigma, pixel_grid, to_iq
from simulate import rf_path

BEAMFORMERS = ("DAS-rect", "DAS-Hamming", "MV")


def warm_up_numba():
    """First MV call compiles the numba kernel; do it once so run times are fair."""
    x = np.linspace(-1e-3, 1e-3, 4)
    z = np.linspace(20e-3, 21e-3, 21)
    rng = np.random.default_rng(0)
    d = rng.standard_normal((x.size * z.size, 8)) + 1j * rng.standard_normal((x.size * z.size, 8))
    mv_ustb(d, x, z, 8)


def beamform(iq, n_elements, x_axis, z_axis):
    """All three beamformers on one grid. Returns envelopes [n_x, n_z] and run times [s]."""
    xp, zp = pixel_grid(x_axis, z_axis)
    shape = (x_axis.size, z_axis.size)
    times = {}

    t = time.perf_counter()
    M = das_matrix(iq, xp, zp, n_elements)
    times["dasmtx"] = time.perf_counter() - t

    t = time.perf_counter()
    y_rect_mtx = das_rect_from_matrix(M, iq)
    times["DAS-rect"] = time.perf_counter() - t

    delayed = delayed_channels(M, iq)
    y_rect = das_weighted(delayed, "rect")
    err = np.max(np.abs(y_rect - y_rect_mtx)) / np.max(np.abs(y_rect_mtx))
    if err > 1e-6:
        raise RuntimeError(f"Channel sum differs from dasmtx image (rel. err {err:.2e})")

    t = time.perf_counter()
    y_ham = das_weighted(delayed, "hamming")
    times["DAS-Hamming"] = time.perf_counter() - t

    t = time.perf_counter()
    y_mv = mv_ustb(delayed, x_axis, z_axis, n_elements)
    times["MV"] = time.perf_counter() - t

    env = {name: np.abs(y).reshape(shape)
           for name, y in zip(BEAMFORMERS, (y_rect_mtx, y_ham, y_mv))}
    return env, times


def load_rf(phantom, n, seed=None):
    path = rf_path(phantom, n, seed)
    if not path.exists():
        raise FileNotFoundError(f"{path.name} missing: run simulate.py first")
    return np.load(path)["rf"].astype(np.float64)


def coarse(x, z):
    return x[::3], z[::2]


def point_rows(env, x_axis, z_axis, xt, zt):
    ix, iz = np.unravel_index(np.argmax(env), env.shape)
    return {
        "FWHM_mm": mt.fwhm(env, x_axis) * 1e3,
        "PSL_dB": mt.psl(env, x_axis),
        "peak_dx_mm": (x_axis[ix] - xt) * 1e3,
        "peak_dz_mm": (z_axis[iz] - zt) * 1e3,
    }


def run_p1(n, noisy, quick, rows):
    rf0 = load_rf("p1", n)
    noise_seeds = cfg.SEEDS if noisy else (None,)
    sigma = noise_sigma() if noisy else 0.0
    for ns in noise_seeds:
        rf = add_noise(rf0, sigma, ns + cfg.NOISE_SEED_OFFSET) if noisy else rf0
        iq = to_iq(rf)
        for xt_mm, zt_mm in cfg.P1_POINTS_MM:
            xt, zt = xt_mm * 1e-3, zt_mm * 1e-3
            x_axis, z_axis = cfg.point_scan(xt, zt)
            if quick:
                x_axis, z_axis = coarse(x_axis, z_axis)
            env, times = beamform(iq, n, x_axis, z_axis)
            for bf in BEAMFORMERS:
                rows.append({"phantom": "p1", "N": n, "noise": noisy, "seed": ns,
                             "target": f"({xt_mm},{zt_mm})", "beamformer": bf,
                             "theory_FWHM_mm": mt.theory_fwhm(zt, n) * 1e3,
                             "time_s": times[bf], "dasmtx_s": times["dasmtx"],
                             **point_rows(env[bf], x_axis, z_axis, xt, zt)})
            print(f"p1 N={n} noise={noisy} seed={ns} point=({xt_mm},{zt_mm})  " +
                  "  ".join(f"{bf}: {rows[-3 + i]['FWHM_mm']:.3f} mm" for i, bf in enumerate(BEAMFORMERS)),
                  flush=True)
            if not quick and ns in (None, cfg.SEEDS[0]):
                save_images(f"p1_N{n}_{'noisy' if noisy else 'clean'}_{xt_mm}_{zt_mm}", env, x_axis, z_axis)


def run_p2(n, noisy, quick, rows, seeds):
    sigma = noise_sigma() if noisy else 0.0
    for s in seeds:
        rf = load_rf("p2", n, s)
        if noisy:
            rf = add_noise(rf, sigma, s + cfg.NOISE_SEED_OFFSET)
        iq = to_iq(rf)

        x_axis, z_axis = cfg.P2_SCAN_X, cfg.P2_SCAN_Z
        if quick:
            x_axis, z_axis = coarse(x_axis, z_axis)
        env, times = beamform(iq, n, x_axis, z_axis)
        inside, bg = mt.cyst_masks(x_axis, z_axis)
        for bf in BEAMFORMERS:
            rows.append({"phantom": "p2", "N": n, "noise": noisy, "seed": s, "target": "cyst",
                         "beamformer": bf, "CR_dB": mt.contrast_ratio(env[bf], inside, bg),
                         "gCNR": mt.gcnr(env[bf], inside, bg),
                         "time_s": times[bf], "dasmtx_s": times["dasmtx"]})
        print(f"p2 N={n} noise={noisy} seed={s} cyst  " +
              "  ".join(f"{r['beamformer']}: CR {r['CR_dB']:.1f} dB gCNR {r['gCNR']:.3f}" for r in rows[-3:]),
              flush=True)
        if not quick and s in (cfg.SEEDS[0], cfg.DEV_SEED):
            save_images(f"p2_N{n}_{'noisy' if noisy else 'clean'}_s{s}", env, x_axis, z_axis)

        for xt_mm, zt_mm in cfg.P2_BRIGHT_POINTS_MM:
            xt, zt = xt_mm * 1e-3, zt_mm * 1e-3
            px, pz = cfg.point_scan(xt, zt)
            if quick:
                px, pz = coarse(px, pz)
            penv, ptimes = beamform(iq, n, px, pz)
            for bf in BEAMFORMERS:
                rows.append({"phantom": "p2", "N": n, "noise": noisy, "seed": s,
                             "target": f"({xt_mm},{zt_mm})", "beamformer": bf,
                             "theory_FWHM_mm": mt.theory_fwhm(zt, n) * 1e3,
                             "time_s": ptimes[bf], "dasmtx_s": ptimes["dasmtx"],
                             **point_rows(penv[bf], px, pz, xt, zt)})


def save_images(name, env, x_axis, z_axis):
    out = cfg.RESULTS_DIR / "images"
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / f"{name}.npz", x=x_axis, z=z_axis,
                        **{bf.replace("-", "_"): e.astype(np.float32) for bf, e in env.items()})


def write_csv(rows, path):
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def summarise(rows, path):
    """Mean +- std over realisations / noise seeds for each (N, noise, target, beamformer)."""
    metrics = ["FWHM_mm", "PSL_dB", "CR_dB", "gCNR", "time_s", "theory_FWHM_mm"]
    groups = {}
    for r in rows:
        groups.setdefault((r["phantom"], r["N"], r["noise"], r["target"], r["beamformer"]), []).append(r)
    out = []
    for (ph, n, noise, target, bf), rs in groups.items():
        row = {"phantom": ph, "N": n, "noise": noise, "target": target, "beamformer": bf, "runs": len(rs)}
        for m in metrics:
            v = np.array([r[m] for r in rs if m in r and r[m] is not None], dtype=float)
            if v.size:
                row[f"{m}_mean"] = round(float(np.nanmean(v)), 4)
                row[f"{m}_std"] = round(float(np.nanstd(v)), 4)
        out.append(row)
    write_csv(out, path)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phantom", choices=["p1", "p2"], required=True)
    ap.add_argument("--elements", type=int, nargs="+", default=list(cfg.N_ELEMENTS))
    ap.add_argument("--noise", choices=["clean", "noisy", "both"], default="both")
    ap.add_argument("--seeds", type=int, nargs="+", default=list(cfg.SEEDS), help="P2 realisations")
    ap.add_argument("--quick", action="store_true", help="coarser grids, for testing only")
    args = ap.parse_args()

    cfg.RESULTS_DIR.mkdir(exist_ok=True)
    warm_up_numba()
    noise_opts = {"clean": [False], "noisy": [True], "both": [False, True]}[args.noise]

    rows = []
    for n in args.elements:
        for noisy in noise_opts:
            if args.phantom == "p1":
                run_p1(n, noisy, args.quick, rows)
            else:
                run_p2(n, noisy, args.quick, rows, args.seeds)

    tag = args.phantom + ("_quick" if args.quick else "")
    write_csv(rows, cfg.RESULTS_DIR / f"{tag}_metrics.csv")
    summarise(rows, cfg.RESULTS_DIR / f"{tag}_summary.csv")
    print(f"wrote results/{tag}_metrics.csv and results/{tag}_summary.csv")


if __name__ == "__main__":
    main()
