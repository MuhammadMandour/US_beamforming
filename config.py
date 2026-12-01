"""All fixed settings of the study (proposal Section 4). Change values here only."""

from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"          # simulated RF (.npz) and noise sigma
RESULTS_DIR = ROOT / "results"    # metric tables
FIG_DIR = ROOT / "figures"

# ---- Physics / array ------------------------------------------------------
C = 1540.0                # sound speed [m/s], same in simulation and beamformer
F0 = 5e6                  # centre frequency [Hz]
FS = 4 * F0               # sampling frequency [Hz]
WAVELENGTH = C / F0       # 0.308 mm
PROBE = "L11-5v"          # pitch 0.30 mm, width 0.27 mm, kerf 0.03 mm
N_ELEMENTS = (128, 64)    # E1 uses 128, E2 compares 64 vs 128

# ---- Phantoms -------------------------------------------------------------
P1_POINTS_MM = [(0, 20), (0, 30), (0, 40), (-6, 30), (6, 30)]

P2_X_MM = (-10.0, 10.0)
P2_Z_MM = (18.5, 41.5)
# Proposal had 250/mm^2 (~10 per resolution cell). Lowered for speed: 100/mm^2
# still gives ~4 per cell, enough for fully developed speckle; simus is 2.5x faster.
P2_DENSITY_PER_MM2 = 100
CYST_CENTER_MM = (0.0, 30.0)
CYST_RADIUS_MM = 4.0
P2_BRIGHT_POINTS_MM = [(-6, 22), (6, 38)]
# Amplitude of the two bright points relative to speckle RC (std 1).
# Calibrate on the development realisation so the points sit ~20 dB above mean
# speckle (see calibrate_bright_points.py), then fix it here.
# Dev realisation (DAS-rect): 30 gave 16-18 dB (N=128) and 14-16 dB (N=64);
# 40 gave ~20 dB for N=128 at 250 scatterers/mm^2. Speckle intensity scales with
# density, so at 100/mm^2 the same level needs 40 * sqrt(100/250) ~ 25.
P2_BRIGHT_AMPLITUDE = 25.0

DEV_SEED = 0              # development realisation (ROI / amplitude checks only)
SEEDS = (1, 2, 3, 4, 5)   # five realisations used for results

# ---- Noise ----------------------------------------------------------------
SNR_DB = 20.0             # sigma = rms / 10
NOISE_SEED_OFFSET = 1000  # noise seed = realisation seed + offset

# ---- Scan grids [m] -------------------------------------------------------
# Proposal had 0.1 x 0.05 mm (~64k pixels). Coarsened for MV speed to
# 0.15 x 0.1 mm (~21k pixels): still finer than the speckle grain (~0.3 mm).
P2_SCAN_X = np.arange(-8e-3, 8e-3 + 1e-9, 0.15e-3)
P2_SCAN_Z = np.arange(20e-3, 40e-3 + 1e-9, 0.1e-3)
POINT_HALF_X = 4e-3
POINT_DX = 0.03e-3        # kept fine: MV point widths are already near this step
# Proposal had z +-3 mm; +-1 mm still covers the MV axial window (~1.15 mm total)
# and FWHM/PSL use only the peak row. 3x fewer pixels.
POINT_HALF_Z = 1e-3
POINT_DZ = 0.05e-3

# ---- Beamformers ----------------------------------------------------------
MV_L_FRACTION = 0.5       # L = N/2
MV_K_IN_LAMBDA = 1.5
MV_REG_COEF = 1 / 100

# ---- Metric ROIs (relative to cyst centre) --------------------------------
CR_INSIDE_R_MM = 3.0
CR_BG_R_MM = (5.5, 7.5)
DYNAMIC_RANGE_DB = 60


def point_scan(xc, zc):
    """Zoomed scan axes [m] around one point target."""
    x = np.arange(xc - POINT_HALF_X, xc + POINT_HALF_X + 1e-9, POINT_DX)
    z = np.arange(zc - POINT_HALF_Z, zc + POINT_HALF_Z + 1e-9, POINT_DZ)
    return x, z
