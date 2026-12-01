"""DAS (rectangular, Hamming) and Capon MV beamformers on delayed channel data."""

import warnings
from types import SimpleNamespace

import numpy as np
from pyuff_ustb import LinearScan
from ustb.beamformed_data import BeamformedData
from ustb.enums import Dimension
from ustb.postprocess import CaponMinimumVariance

import config as cfg


def das_rect_from_matrix(M, iq):
    """Rectangular DAS straight from the PyMUST sparse matrix."""
    return M @ iq.flatten(order="F")


def das_weighted(delayed, window="rect"):
    """Fixed-weight sum over channels. delayed: [pixels, N]."""
    n = delayed.shape[1]
    w = np.ones(n) if window == "rect" else np.hamming(n)
    return delayed @ w


def mv_ustb(delayed, x_axis, z_axis, n_elements, f0=cfg.F0, L_fraction=cfg.MV_L_FRACTION,
            reg_coef=cfg.MV_REG_COEF, K_in_lambda=cfg.MV_K_IN_LAMBDA):
    """USTB CaponMinimumVariance on delayed data (pixels ordered x outer, z fastest)."""
    scan = LinearScan(x_axis=np.asarray(x_axis), z_axis=np.asarray(z_axis))
    channel_data = SimpleNamespace(
        sound_speed=cfg.C,
        pulse=SimpleNamespace(center_frequency=f0),
        probe=None,  # no apodization object: rectangular, full aperture
    )
    mv = CaponMinimumVariance()
    mv.dimension = Dimension.receive
    mv.L_elements = max(1, int(round(L_fraction * n_elements)))
    mv.regCoef = reg_coef
    mv.doForwardBackward = False
    mv.scan = scan
    mv.channel_data = channel_data      # scan and channel_data before K_in_lambda
    mv.K_in_lambda = K_in_lambda
    mv.input = BeamformedData(scan=scan, data=delayed[:, :, None, None].astype(np.complex128))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out = mv.go()
    # USTB keeps MATLAB's conjugate convention; the envelope is unchanged.
    return np.conj(np.asarray(out.data)[:, 0, 0, 0])


def mv_numpy(delayed, n_x, n_z, n_elements, K):
    """Fallback MV from the proposal's equations (slow; for checking USTB only).

    delayed: [pixels, N] with pixels ordered x outer, z fastest. K: half-window in samples.
    """
    N = n_elements
    L = int(round(cfg.MV_L_FRACTION * N))
    cube = delayed.reshape(n_x, n_z, N)
    out = np.zeros((n_x, n_z), dtype=complex)
    a = np.ones(L)
    for ix in range(n_x):
        for iz in range(n_z):
            k0, k1 = max(0, iz - K), min(n_z, iz + K + 1)
            X = cube[ix, k0:k1, :]
            R = np.zeros((L, L), dtype=complex)
            for l in range(N - L + 1):
                S = X[:, l:l + L]
                R += S.T @ S.conj()
            R /= (N - L + 1) * (2 * K + 1)
            R += cfg.MV_REG_COEF / L * np.trace(R) * np.eye(L)
            Ria = np.linalg.solve(R, a)
            w = Ria / (a @ Ria)
            x = cube[ix, iz, :]
            out[ix, iz] = np.mean([w.conj() @ x[l:l + L] for l in range(N - L + 1)]) * N
    return out.ravel()
