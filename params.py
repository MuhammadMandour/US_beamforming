"""PyMUST parameter structures for the 64- and 128-element arrays."""

import numpy as np
import pymust

import config as cfg


def make_param(n_elements, f0=cfg.F0):
    """Fresh L11-5v structure at f0 (default 5 MHz) with n_elements at the same pitch.

    PyMUST functions modify `param` in place, so always build a new one.
    """
    param = pymust.getparam(cfg.PROBE)
    param.fc = f0
    param.fs = 4 * f0
    param.c = cfg.C
    param.Nelements = int(n_elements)
    param.fnumber = 0  # full receive aperture, rectangular
    return param


def plane_wave_delays(param, angle_deg=0.0):
    """Plane wave steered by angle_deg (0 = all elements fire together)."""
    return np.asarray(pymust.txdelay(param, np.deg2rad(angle_deg))).reshape(1, -1)
