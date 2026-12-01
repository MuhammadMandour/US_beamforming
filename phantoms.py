"""Numerical phantoms P1 (points) and P2 (cyst in speckle). Positions in metres."""

import numpy as np

import config as cfg


def make_p1():
    """Five isolated point scatterers, no background."""
    pts = np.array(cfg.P1_POINTS_MM, dtype=float) * 1e-3
    return pts[:, 0], pts[:, 1], np.ones(len(pts))


def make_p2(seed, bright_amplitude=cfg.P2_BRIGHT_AMPLITUDE, density=cfg.P2_DENSITY_PER_MM2):
    """Speckle with Gaussian reflectivities, an anechoic cyst, and two bright points."""
    rng = np.random.default_rng(seed)
    (x0, x1), (z0, z1) = cfg.P2_X_MM, cfg.P2_Z_MM
    n = int(round(density * (x1 - x0) * (z1 - z0)))
    x = rng.uniform(x0, x1, n)
    z = rng.uniform(z0, z1, n)
    rc = rng.standard_normal(n)

    xc, zc = cfg.CYST_CENTER_MM
    outside = (x - xc) ** 2 + (z - zc) ** 2 > cfg.CYST_RADIUS_MM ** 2
    x, z, rc = x[outside], z[outside], rc[outside]

    bp = np.array(cfg.P2_BRIGHT_POINTS_MM, dtype=float)
    x = np.concatenate([x, bp[:, 0]])
    z = np.concatenate([z, bp[:, 1]])
    rc = np.concatenate([rc, np.full(len(bp), bright_amplitude)])
    return x * 1e-3, z * 1e-3, rc
