"""Simulate RF channel data with PyMUST SIMUS (proposal step 3.6.2).

Usage examples:
    python simulate.py --phantom p1
    python simulate.py --phantom p2 --seeds 0            # development realisation
    python simulate.py --phantom p2                      # dev + 5 realisations, both arrays
    python simulate.py --phantom p2 --elements 128 --workers 8

Existing files are skipped, so a long P2 run can be stopped and restarted.
"""

import argparse
import time

import numpy as np
import pymust

import config as cfg
from params import make_param, plane_wave_delays
from phantoms import make_p1, make_p2


def rf_path(phantom, n_elements, seed=None):
    name = f"rf_{phantom}_N{n_elements}" + ("" if seed is None else f"_s{seed}")
    return cfg.DATA_DIR / f"{name}.npz"


def run_simus(x, z, rc, n_elements, workers=0):
    param = make_param(n_elements)
    delays = plane_wave_delays(param)
    if workers > 0:
        opt = pymust.utils.Options()
        opt.ParPool = True
        opt.setParPool(workers, "thread")
        # the parallel path splits along axis 1, so pass row vectors
        out = pymust.simus(x.reshape(1, -1), z.reshape(1, -1), rc.reshape(1, -1), delays, param, opt)
    else:
        out = pymust.simus(x, z, rc, delays, param)
    return out[0] if isinstance(out, tuple) else out


def simulate(phantom, n_elements, seed=None, workers=0, force=False):
    path = rf_path(phantom, n_elements, seed)
    if path.exists() and not force:
        print(f"skip   {path.name} (exists)")
        return path
    x, z, rc = make_p1() if phantom == "p1" else make_p2(seed)
    print(f"simus  {path.name}: {len(x)} scatterers, {n_elements} elements ...", flush=True)
    t0 = time.perf_counter()
    rf = run_simus(x, z, rc, n_elements, workers)
    dt = time.perf_counter() - t0
    cfg.DATA_DIR.mkdir(exist_ok=True)
    np.savez_compressed(path, rf=rf.astype(np.float32), fs=cfg.FS, n_elements=n_elements,
                        seed=-1 if seed is None else seed, sim_time=dt)
    print(f"saved  {path.name}  RF {rf.shape}  in {dt:.1f} s", flush=True)
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phantom", choices=["p1", "p2"], required=True)
    ap.add_argument("--elements", type=int, nargs="+", default=list(cfg.N_ELEMENTS))
    ap.add_argument("--seeds", type=int, nargs="+", default=None,
                    help="P2 seeds (default: dev seed + the five result seeds)")
    ap.add_argument("--workers", type=int, default=8, help="thread workers for simus (0 = off)")
    ap.add_argument("--force", action="store_true", help="re-simulate existing files")
    args = ap.parse_args()

    for n in args.elements:
        if args.phantom == "p1":
            simulate("p1", n, None, args.workers, args.force)
        else:
            seeds = args.seeds if args.seeds is not None else (cfg.DEV_SEED, *cfg.SEEDS)
            for s in seeds:
                simulate("p2", n, s, args.workers, args.force)


if __name__ == "__main__":
    main()
