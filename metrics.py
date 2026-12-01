"""Image-quality metrics (proposal Section 3.4). Images are envelopes shaped [n_x, n_z]."""

import numpy as np

import config as cfg


def lateral_profile(env, x_axis):
    """Lateral envelope profile on the row (depth) of the peak, normalised to 1."""
    ix, iz = np.unravel_index(np.argmax(env), env.shape)
    prof = env[:, iz] / env[ix, iz]
    return prof, ix, iz


def fwhm(env, x_axis):
    """-6 dB (half-amplitude) lateral width [m], linear interpolation at both edges."""
    prof, ip, _ = lateral_profile(env, x_axis)
    half = 0.5

    i = ip
    while i > 0 and prof[i] >= half:
        i -= 1
    if prof[i] >= half:
        return np.nan
    x_left = np.interp(half, [prof[i], prof[i + 1]], [x_axis[i], x_axis[i + 1]])

    j = ip
    while j < len(prof) - 1 and prof[j] >= half:
        j += 1
    if prof[j] >= half:
        return np.nan
    x_right = np.interp(half, [prof[j], prof[j - 1]], [x_axis[j], x_axis[j - 1]])
    return x_right - x_left


def psl(env, x_axis):
    """Peak sidelobe level [dB]: highest local maximum outside the first nulls."""
    prof, ip, _ = lateral_profile(env, x_axis)
    i = ip
    while i > 0 and prof[i - 1] < prof[i]:
        i -= 1
    j = ip
    while j < len(prof) - 1 and prof[j + 1] < prof[j]:
        j += 1
    side = np.concatenate([prof[:i], prof[j + 1:]])
    if side.size == 0:
        return np.nan
    return 20 * np.log10(side.max())


def cyst_masks(x_axis, z_axis):
    X, Z = np.meshgrid(x_axis, z_axis, indexing="ij")
    xc, zc = (v * 1e-3 for v in cfg.CYST_CENTER_MM)
    r = np.hypot(X - xc, Z - zc) * 1e3  # mm
    inside = r < cfg.CR_INSIDE_R_MM
    bg = (r >= cfg.CR_BG_R_MM[0]) & (r <= cfg.CR_BG_R_MM[1])
    return inside, bg


def contrast_ratio(env, inside, bg):
    """CR = 10 log10(mean |y|^2 in / mean |y|^2 bg) [dB]."""
    return 10 * np.log10(np.mean(env[inside] ** 2) / np.mean(env[bg] ** 2))


def gcnr(env, inside, bg, bins=256):
    """Generalised CNR = 1 - overlap of the two envelope histograms."""
    a, b = env[inside], env[bg]
    edges = np.linspace(min(a.min(), b.min()), max(a.max(), b.max()), bins + 1)
    pa, _ = np.histogram(a, edges)
    pb, _ = np.histogram(b, edges)
    pa = pa / pa.sum()
    pb = pb / pb.sum()
    return 1 - np.minimum(pa, pb).sum()


def theory_fwhm(z, n_elements, pitch=0.3e-3):
    """Rectangular-aperture estimate 1.2 * lambda * z / D."""
    return 1.2 * cfg.WAVELENGTH * z / (n_elements * pitch)
