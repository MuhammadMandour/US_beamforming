"""Interactive ultrasound simulator: PyMUST SIMUS + DAS / MV beamforming.

Run:  .venv\\Scripts\\python.exe -m streamlit run app.py
"""

import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pymust
import streamlit as st

import config as cfg
import metrics as mt
from beamformers import das_weighted, mv_ustb
from channels import das_matrix, delayed_channels, pixel_grid, to_iq
from params import make_param, plane_wave_delays
from phantoms import make_p1, make_p2

st.set_page_config(page_title="US beamforming simulator", layout="wide")

BF_ALL = ["DAS rectangular", "DAS Hamming", "MV (Capon)"]
GRIDS = {"Fast (0.2 × 0.1 mm)": (0.2e-3, 0.1e-3), "Fine (0.1 × 0.05 mm)": (0.1e-3, 0.05e-3)}


# ---------------------------------------------------------------- computation
@st.cache_data(show_spinner=False, max_entries=8)
def simulate(phantom, n, f0_mhz, angle, density, seed, bright_amp):
    if phantom == "P1 points":
        x, z, rc = make_p1()
    else:
        x, z, rc = make_p2(seed, bright_amplitude=bright_amp, density=density)
    param = make_param(n, f0_mhz * 1e6)
    delays = plane_wave_delays(param, angle)
    t = time.perf_counter()
    if len(x) >= 1000:  # PyMUST's parallel split fails for fewer scatterers than threads
        opt = pymust.utils.Options()
        opt.ParPool = True
        opt.setParPool(8, "thread")
        out = pymust.simus(x.reshape(1, -1), z.reshape(1, -1), rc.reshape(1, -1), delays, param, opt)
    else:
        out = pymust.simus(x, z, rc, delays, param)
    rf = out[0] if isinstance(out, tuple) else out
    return rf, x, z, rc, time.perf_counter() - t


def add_noise(rf, snr_db, seed):
    if snr_db is None:
        return rf
    t = np.arange(rf.shape[0]) / (4 * f0 * 1e6)
    mask = (t >= 2 * 20e-3 / cfg.C) & (t <= 2 * 40e-3 / cfg.C)
    sigma = np.sqrt(np.mean(rf[mask] ** 2)) / 10 ** (snr_db / 20)
    return rf + np.random.default_rng(seed + 1000).normal(0, sigma, rf.shape)


@st.cache_data(show_spinner=False, max_entries=16)
def beamform(rf, n, f0_mhz, angle, x_axis, z_axis, chosen, L_frac, reg, K_lambda):
    iq = to_iq(rf, f0_mhz * 1e6)
    xp, zp = pixel_grid(x_axis, z_axis)
    M = das_matrix(iq, xp, zp, n, f0_mhz * 1e6, angle)
    delayed = delayed_channels(M, iq)
    shape = (x_axis.size, z_axis.size)
    env, times = {}, {}
    for bf in chosen:
        t = time.perf_counter()
        if bf == "DAS rectangular":
            y = das_weighted(delayed, "rect")
        elif bf == "DAS Hamming":
            y = das_weighted(delayed, "hamming")
        else:
            y = mv_ustb(delayed, x_axis, z_axis, n, f0_mhz * 1e6, L_frac, reg, K_lambda)
        times[bf] = time.perf_counter() - t
        env[bf] = np.abs(y).reshape(shape)
    return env, times


def db(e):
    return 20 * np.log10(e / e.max() + 1e-12)


# ---------------------------------------------------------------- sidebar
st.sidebar.title("Settings")
phantom = st.sidebar.radio("Phantom", ["P1 points", "P2 cyst + speckle"])
n = st.sidebar.select_slider("Elements N", [16, 32, 48, 64, 96, 128], value=128)
f0 = st.sidebar.slider("Centre frequency f0 [MHz]", 3.0, 8.0, 5.0, 0.5)
angle = st.sidebar.slider("Plane-wave angle [°]", -20, 20, 0)
density, seed, bright_amp = 0, 0, 0.0
if phantom != "P1 points":
    density = st.sidebar.slider("Scatterer density [/mm²]", 10, 250, 50, 10,
                                help="Simulation time grows linearly with density")
    seed = st.sidebar.number_input("Realisation seed", 0, 999, 1)
    bright_amp = st.sidebar.slider("Bright-point amplitude", 0.0, 80.0, 25.0 * np.sqrt(density / 100), 1.0)
noise_on = st.sidebar.checkbox("Add white noise")
snr = st.sidebar.slider("SNR [dB]", 0, 40, 20) if noise_on else None

st.sidebar.markdown("---")
chosen = st.sidebar.multiselect("Beamformers", BF_ALL, default=BF_ALL)
with st.sidebar.expander("MV settings"):
    L_frac = st.slider("Subarray length L / N", 0.1, 0.9, cfg.MV_L_FRACTION, 0.05)
    reg = st.select_slider("Diagonal loading ε", [1e-4, 1e-3, 1e-2, 1e-1, 1.0], value=cfg.MV_REG_COEF)
    K_lambda = st.slider("Axial averaging K [λ]", 0.0, 3.0, cfg.MV_K_IN_LAMBDA, 0.5)
grid_name = st.sidebar.radio("Image grid", list(GRIDS))
dr = st.sidebar.slider("Dynamic range [dB]", 20, 80, cfg.DYNAMIC_RANGE_DB, 5)
run = st.sidebar.button("▶ Run simulation", type="primary", use_container_width=True)

# ---------------------------------------------------------------- main
st.title("Ultrasound simulator: plane-wave DAS vs minimum-variance")
lam = cfg.C / (f0 * 1e6)
D = n * 0.3e-3
st.caption(f"L11-5v pitch 0.30 mm · λ = {lam * 1e3:.3f} mm · aperture D = {D * 1e3:.1f} mm · "
           f"fs = {4 * f0:.0f} MHz · theory FWHM at 30 mm = {1.2 * lam * 30e-3 / D * 1e3:.2f} mm")

if "MV (Capon)" in chosen and n >= 96:
    st.info("MV with many elements takes about 10–40 s on the fast grid and longer on the fine grid.")

if not run and "result" not in st.session_state:
    st.write("Choose settings on the left and press **Run simulation**.")
    st.stop()

if run:
    with st.status("Running…", expanded=True) as status:
        st.write("SIMUS: simulating RF channel data")
        rf, sx, sz, src, t_sim = simulate(phantom, n, f0, angle, density, seed, bright_amp)
        rf_n = add_noise(rf, snr, seed)
        dx, dz = GRIDS[grid_name]
        x_axis = np.arange(-8e-3, 8e-3 + 1e-9, dx)
        z_axis = np.arange(18e-3, 42e-3 + 1e-9, dz)
        st.write(f"Beamforming {x_axis.size * z_axis.size:,} pixels: {', '.join(chosen)}")
        env, times = beamform(rf_n, n, f0, angle, x_axis, z_axis, tuple(chosen), L_frac, reg, K_lambda)

        # zoomed point grid for resolution metrics
        if phantom == "P1 points":
            targets = cfg.P1_POINTS_MM
        else:
            targets = cfg.P2_BRIGHT_POINTS_MM
        zoom = {}
        for (px, pz) in targets:
            zx = np.arange(px * 1e-3 - 1.5e-3, px * 1e-3 + 1.5e-3 + 1e-9, 0.03e-3)
            zz = np.arange(pz * 1e-3 - 1e-3, pz * 1e-3 + 1e-3 + 1e-9, 0.05e-3)
            st.write(f"Zoomed grid around point ({px}, {pz}) mm")
            zoom[(px, pz)] = (zx, zz, beamform(rf_n, n, f0, angle, zx, zz, tuple(chosen),
                                               L_frac, reg, K_lambda)[0])
        status.update(label="Done", state="complete", expanded=False)
    st.session_state.result = dict(phantom=phantom, n=n, f0=f0, rf=rf_n, sx=sx, sz=sz, src=src,
                                   t_sim=t_sim, x=x_axis, z=z_axis, env=env, times=times, zoom=zoom,
                                   chosen=list(chosen))

r = st.session_state.result
if not r["chosen"]:
    st.warning("Pick at least one beamformer.")
    st.stop()

tab_img, tab_prof, tab_data = st.tabs(["Images", "Point profiles", "Phantom & RF data"])

with tab_img:
    cols = st.columns(len(r["chosen"]))
    ext = [r["x"][0] * 1e3, r["x"][-1] * 1e3, r["z"][-1] * 1e3, r["z"][0] * 1e3]
    for c, bf in zip(cols, r["chosen"]):
        fig, ax = plt.subplots(figsize=(4, 5.6))
        ax.imshow(db(r["env"][bf]).T, cmap="gray", vmin=-dr, vmax=0, extent=ext)
        ax.set_title(f"{bf}, N = {r['n']}")
        ax.set_xlabel("x [mm]"); ax.set_ylabel("z [mm]")
        if r["phantom"] != "P1 points":
            for rad in (cfg.CR_INSIDE_R_MM, *cfg.CR_BG_R_MM):
                ax.add_patch(plt.Circle(cfg.CYST_CENTER_MM, rad, fill=False, color="tab:red", lw=0.6, ls="--"))
        c.pyplot(fig)
        plt.close(fig)

    rows = []
    for bf in r["chosen"]:
        row = {"Beamformer": bf, "Run time [s]": round(r["times"][bf], 3)}
        if r["phantom"] != "P1 points":
            inside, bg = mt.cyst_masks(r["x"], r["z"])
            row["CR [dB]"] = round(mt.contrast_ratio(r["env"][bf], inside, bg), 2)
            row["gCNR"] = round(mt.gcnr(r["env"][bf], inside, bg), 3)
        for (px, pz), (zx, zz, zenv) in r["zoom"].items():
            row[f"FWHM ({px},{pz}) [mm]"] = round(mt.fwhm(zenv[bf], zx) * 1e3, 3)
            row[f"PSL ({px},{pz}) [dB]"] = round(mt.psl(zenv[bf], zx), 1)
        rows.append(row)
    st.subheader("Metrics")
    st.dataframe(rows, use_container_width=True, hide_index=True)
    st.caption(f"SIMUS time: {r['t_sim']:.1f} s. CR/gCNR use the red circles "
               f"(inside r < {cfg.CR_INSIDE_R_MM} mm, background {cfg.CR_BG_R_MM[0]}–{cfg.CR_BG_R_MM[1]} mm). "
               "FWHM/PSL come from a fine zoomed grid around each point.")

with tab_prof:
    pts = list(r["zoom"])
    sel = st.selectbox("Point", pts, format_func=lambda p: f"({p[0]}, {p[1]}) mm")
    zx, zz, zenv = r["zoom"][sel]
    fig, ax = plt.subplots(figsize=(8, 3.8))
    for bf in r["chosen"]:
        e = zenv[bf]
        iz = np.unravel_index(np.argmax(e), e.shape)[1]
        ax.plot(zx * 1e3, db(e[:, iz]), label=bf)
    ax.axhline(-6, color="k", lw=0.6, ls=":")
    ax.set_ylim(-dr, 2); ax.set_xlabel("x [mm]"); ax.set_ylabel("dB"); ax.legend()
    ax.set_title("Lateral profile through the peak")
    st.pyplot(fig)
    plt.close(fig)
    cols = st.columns(len(r["chosen"]))
    zext = [zx[0] * 1e3, zx[-1] * 1e3, zz[-1] * 1e3, zz[0] * 1e3]
    for c, bf in zip(cols, r["chosen"]):
        fig, ax = plt.subplots(figsize=(4, 3))
        ax.imshow(db(zenv[bf]).T, cmap="gray", vmin=-dr, vmax=0, extent=zext, aspect="auto")
        ax.set_title(bf, fontsize=10); ax.set_xlabel("x [mm]")
        c.pyplot(fig)
        plt.close(fig)

with tab_data:
    c1, c2 = st.columns(2)
    fig, ax = plt.subplots(figsize=(5, 5))
    big = len(r["sx"]) > 50
    ax.scatter(r["sx"] * 1e3, r["sz"] * 1e3, s=0.05 if big else 30,
               c=np.abs(r["src"]) if big else "k", cmap="gray_r", vmin=0, vmax=2)
    half = r["n"] * 0.15
    ax.plot([-half, half], [16, 16], lw=5, color="tab:blue", label=f"array ({r['n']} el.)")
    ax.set_xlim(-max(12, half + 1), max(12, half + 1)); ax.set_ylim(45, 15)
    ax.set_aspect("equal"); ax.legend(loc="lower right")
    ax.set_title(f"Phantom: {len(r['sx']):,} scatterers"); ax.set_xlabel("x [mm]"); ax.set_ylabel("z [mm]")
    c1.pyplot(fig)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(5, 5))
    rf = r["rf"]
    t_us = np.arange(rf.shape[0]) / (4 * r["f0"])
    lim = np.percentile(np.abs(rf), 99.5)
    ax.imshow(rf, aspect="auto", cmap="gray", vmin=-lim, vmax=lim,
              extent=[0.5, rf.shape[1] + 0.5, t_us[-1], t_us[0]])
    ax.set_title("Raw RF channel data"); ax.set_xlabel("element"); ax.set_ylabel("time [µs]")
    c2.pyplot(fig)
    plt.close(fig)
