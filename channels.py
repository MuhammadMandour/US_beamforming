"""Noise, I/Q demodulation and delayed channel data (proposal Sections 3.2-3.3)."""

import json

import numpy as np
import pymust
import scipy.sparse as sp

import config as cfg
from params import make_param, plane_wave_delays

SIGMA_FILE = cfg.DATA_DIR / "noise_sigma.json"


def imaged_window_rms(rf):
    """RMS of RF samples whose two-way time falls inside the imaged depth 20-40 mm."""
    t = np.arange(rf.shape[0]) / cfg.FS
    z0, z1 = cfg.P2_SCAN_Z[0], cfg.P2_SCAN_Z[-1]
    mask = (t >= 2 * z0 / cfg.C) & (t <= 2 * z1 / cfg.C)
    return float(np.sqrt(np.mean(rf[mask].astype(np.float64) ** 2)))


def noise_sigma():
    """sigma = rms/10 (20 dB), from the noiseless 128-element P2 development realisation."""
    if SIGMA_FILE.exists():
        return json.loads(SIGMA_FILE.read_text())["sigma"]
    from simulate import rf_path  # local import avoids a cycle

    ref = rf_path("p2", 128, cfg.DEV_SEED)
    if not ref.exists():
        raise FileNotFoundError(f"{ref.name} is needed to set the noise level: "
                                "run  python simulate.py --phantom p2 --elements 128 --seeds 0")
    rms = imaged_window_rms(np.load(ref)["rf"])
    sigma = rms / 10 ** (cfg.SNR_DB / 20)
    SIGMA_FILE.write_text(json.dumps({"rms": rms, "sigma": sigma, "source": ref.name}, indent=2))
    return sigma


def add_noise(rf, sigma, seed):
    rng = np.random.default_rng(seed)
    return rf + rng.normal(0.0, sigma, rf.shape)


def to_iq(rf, f0=cfg.F0):
    return pymust.rf2iq(rf.astype(np.float64), 4 * f0, f0)


def pixel_grid(x_axis, z_axis):
    """Flattened pixels with x outer and z fastest (same order as pyuff_ustb LinearScan)."""
    X, Z = np.meshgrid(x_axis, z_axis, indexing="ij")
    return X.ravel(), Z.ravel()


def das_matrix(iq, x_pix, z_pix, n_elements, f0=cfg.F0, angle_deg=0.0):
    """Sparse DAS matrix from PyMUST dasmtx (plane wave, linear interp, full aperture)."""
    param = make_param(n_elements, f0)
    param.TXdelay = plane_wave_delays(param, angle_deg)
    return pymust.dasmtx(iq, x_pix, z_pix, param)


def delayed_channels(M, iq):
    """Delayed, phase-rotated signal of every element at every pixel: [pixels, N].

    dasmtx columns are ordered sample-fastest, channel-slowest (Fortran flatten of
    the [samples, channels] I/Q array), so grouping columns by channel and summing
    within each group splits the DAS sum into per-channel terms.
    """
    n_samples, n_ch = iq.shape
    sig = iq.flatten(order="F")
    weighted = M.multiply(sig[np.newaxis, :]).tocsr()          # each nonzero * its sample
    group = sp.csr_matrix((np.ones(n_samples * n_ch),
                           (np.arange(n_samples * n_ch), np.repeat(np.arange(n_ch), n_samples))),
                          shape=(n_samples * n_ch, n_ch))
    return np.asarray((weighted @ group).todense())
