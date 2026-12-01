"""Interactive ultrasound simulator: PyMUST SIMUS + DAS / MV beamforming.

Run:  .venv\\Scripts\\python.exe -m streamlit run app.py
"""

import csv
import io
import time

import numpy as np
import plotly.graph_objects as go
import pymust
import streamlit as st
from plotly.subplots import make_subplots

import config as cfg
import metrics as mt
from beamformers import das_weighted, mv_ustb
from channels import das_matrix, delayed_channels, pixel_grid, to_iq
from params import make_param, plane_wave_delays
from phantoms import make_p1, make_p2

st.set_page_config(page_title="US Beamforming Simulator", layout="wide")

PITCH = 0.3e-3
BF_ALL = ["DAS rectangular", "DAS Hamming", "MV (Capon)"]
BF_SHORT = {"DAS rectangular": "DAS-rect", "DAS Hamming": "DAS-Ham", "MV (Capon)": "MV"}
BF_COLOR = {"DAS rectangular": "#60a5fa", "DAS Hamming": "#fbbf24", "MV (Capon)": "#2dd4bf"}
GRIDS = {"Fast": (0.2e-3, 0.1e-3), "Fine": (0.1e-3, 0.05e-3)}
PHANTOMS = {"Points (P1)": "p1", "Cyst in speckle (P2)": "p2"}

DEFAULTS = dict(phantom="Points (P1)", n=128, f0=5.0, angle=0, density=50, seed=1, bright_amp=18.0,
                noise=False, snr=20, chosen=BF_ALL, L_frac=cfg.MV_L_FRACTION, reg=cfg.MV_REG_COEF,
                K_lambda=cfg.MV_K_IN_LAMBDA, grid="Fast", dr=cfg.DYNAMIC_RANGE_DB)

PRESETS = {
    "Custom": {},
    "E1 · points, 128 elements": dict(phantom="Points (P1)", n=128, noise=False),
    "E1 · cyst, 128 elements": dict(phantom="Cyst in speckle (P2)", n=128, noise=False),
    "E2 · points, 64 elements": dict(phantom="Points (P1)", n=64, noise=False),
    "E2 · cyst, 64 elements": dict(phantom="Cyst in speckle (P2)", n=64, noise=False),
    "Noisy cyst, 20 dB SNR": dict(phantom="Cyst in speckle (P2)", n=128, noise=True, snr=20),
}

st.markdown("""
<style>
.block-container {padding-top: 2.2rem; padding-bottom: 2rem; max-width: 1500px;}
section[data-testid="stSidebar"] .block-container {padding-top: 1.2rem;}
div[data-testid="stMetric"] {background: #131c2e; border: 1px solid #1f2a40; border-radius: 10px;
    padding: 10px 14px;}
div[data-testid="stMetricLabel"] p {font-size: 0.78rem; color: #94a3b8;}
div[data-testid="stMetricValue"] {font-size: 1.45rem;}
.hero {background: linear-gradient(135deg, #0f2a3a 0%, #131c2e 60%); border: 1px solid #1f2a40;
    border-radius: 14px; padding: 22px 26px; margin-bottom: 14px;}
.hero h1 {font-size: 1.7rem; margin: 0 0 4px 0;}
.hero p {color: #94a3b8; margin: 0;}
.step {background: #131c2e; border: 1px solid #1f2a40; border-radius: 10px; padding: 14px; height: 100%;}
.step b {color: #2dd4bf;}
.bfhead {font-weight: 600; font-size: 1.0rem; margin-bottom: 4px;}
</style>
""", unsafe_allow_html=True)


# ---------------------------------------------------------------- state
for k, v in DEFAULTS.items():
    st.session_state.setdefault(k, v)
if not st.session_state.grid:  # segmented control can be deselected
    st.session_state.grid = "Fast"
st.session_state.setdefault("history", [])


def apply_preset():
    for k, v in PRESETS[st.session_state.preset].items():
        st.session_state[k] = v


def mark_custom():
    st.session_state.preset = "Custom"


# ---------------------------------------------------------------- computation
@st.cache_data(show_spinner=False, max_entries=8)
def simulate(phantom, n, f0_mhz, angle, density, seed, bright_amp):
    if phantom == "p1":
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


def add_noise(rf, f0_mhz, snr_db, seed):
    if snr_db is None:
        return rf
    t = np.arange(rf.shape[0]) / (4 * f0_mhz * 1e6)
    mask = (t >= 2 * 20e-3 / cfg.C) & (t <= 2 * 40e-3 / cfg.C)
    sigma = np.sqrt(np.mean(rf[mask] ** 2)) / 10 ** (snr_db / 20)
    return rf + np.random.default_rng(seed + 1000).normal(0, sigma, rf.shape)


@st.cache_data(show_spinner=False, max_entries=24)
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


def estimate_seconds(s):
    """Rough run-time estimate from timings measured on this PC."""
    n = s["n"]
    sim = 0.5 if s["phantom"] == "Points (P1)" else 1.15e-5 * s["density"] * 437 * n
    dx, dz = GRIDS[s["grid"]]
    pix = (16e-3 / dx + 1) * (24e-3 / dz + 1)
    n_pts = 5 if s["phantom"] == "Points (P1)" else 2
    pix += n_pts * 101 * 41
    mv = 0.0
    if "MV (Capon)" in s["chosen"]:
        L = max(1, round(s["L_frac"] * n))
        K = 2 * max(1, round(s["K_lambda"] * cfg.C / (s["f0"] * 1e6) / dz)) + 1
        mv = 1.6e-10 * pix * (n - L + 1) * L ** 2 * K
    return sim + mv + 0.3 * n_pts + 2


def db(e):
    return 20 * np.log10(e / e.max() + 1e-12)


# ---------------------------------------------------------------- plotting
def fig_layout(fig, height):
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=36, b=10), paper_bgcolor="rgba(0,0,0,0)",
                      plot_bgcolor="rgba(0,0,0,0)", font=dict(color="#cbd5e1", size=12))
    return fig


def bmode_figure(r, dr, show_roi):
    names = r["chosen"]
    fig = make_subplots(rows=1, cols=len(names), shared_yaxes=True, horizontal_spacing=0.02,
                        subplot_titles=[f"{bf}  ·  N = {r['n']}" for bf in names])
    xm, zm = r["x"] * 1e3, r["z"] * 1e3
    for i, bf in enumerate(names, start=1):
        fig.add_trace(go.Heatmap(
            z=db(r["env"][bf]).T, x=xm, y=zm, colorscale="gray", zmin=-dr, zmax=0,
            showscale=(i == len(names)), colorbar=dict(title="dB", thickness=12),
            hovertemplate="x %{x:.2f} mm<br>z %{y:.2f} mm<br>%{z:.1f} dB<extra>" + bf + "</extra>"),
            row=1, col=i)
        fig.update_xaxes(title_text="x [mm]", row=1, col=i, constrain="domain",
                         scaleanchor=f"y{'' if i == 1 else i}")
        if show_roi and r["phantom"] == "p2":
            xc, zc = cfg.CYST_CENTER_MM
            for rad, col in ((cfg.CR_INSIDE_R_MM, "#f87171"), (cfg.CR_BG_R_MM[0], "#fbbf24"),
                             (cfg.CR_BG_R_MM[1], "#fbbf24")):
                fig.add_shape(type="circle", x0=xc - rad, x1=xc + rad, y0=zc - rad, y1=zc + rad,
                              line=dict(color=col, width=1, dash="dot"), row=1, col=i)
    fig.update_yaxes(title_text="z [mm]", autorange="reversed", row=1, col=1)
    fig.update_yaxes(autorange="reversed")
    return fig_layout(fig, 560)


def profile_figure(zoom, point, names, dr):
    zx, zz, zenv = zoom[point]
    fig = go.Figure()
    for bf in names:
        e = zenv[bf]
        iz = np.unravel_index(np.argmax(e), e.shape)[1]
        fig.add_trace(go.Scatter(x=zx * 1e3, y=db(e[:, iz]), name=bf, line=dict(color=BF_COLOR[bf], width=2)))
    fig.add_hline(y=-6, line=dict(color="#64748b", dash="dot"), annotation_text="−6 dB")
    fig.update_xaxes(title_text="x [mm]", gridcolor="#1f2a40")
    fig.update_yaxes(title_text="dB", range=[-dr, 2], gridcolor="#1f2a40")
    fig.update_layout(legend=dict(orientation="h", y=1.08), title="Lateral profile through the peak")
    return fig_layout(fig, 380)


def zoom_figure(zoom, point, names, dr):
    zx, zz, zenv = zoom[point]
    fig = make_subplots(rows=1, cols=len(names), shared_yaxes=True, horizontal_spacing=0.03,
                        subplot_titles=names)
    for i, bf in enumerate(names, start=1):
        fig.add_trace(go.Heatmap(z=db(zenv[bf]).T, x=zx * 1e3, y=zz * 1e3, colorscale="gray", zmin=-dr, zmax=0,
                                 showscale=False, hovertemplate="%{z:.1f} dB<extra></extra>"), row=1, col=i)
        fig.update_xaxes(title_text="x [mm]", row=1, col=i)
    fig.update_yaxes(autorange="reversed")
    return fig_layout(fig, 300)


# ---------------------------------------------------------------- sidebar
sb = st.sidebar
sb.markdown("### Simulator")
sb.selectbox("Preset", list(PRESETS), key="preset", on_change=apply_preset,
             help="Load the settings of one of the proposal's experiments")

est = estimate_seconds(st.session_state)
run = sb.button("Run simulation", type="primary", width="stretch")
sb.caption(f"Estimated time ≈ {est:.0f} s" if est < 90 else f"Estimated time ≈ {est / 60:.1f} min")

with sb.expander("Phantom", expanded=True):
    st.radio("Phantom", list(PHANTOMS), key="phantom", on_change=mark_custom, label_visibility="collapsed")
    if st.session_state.phantom != "Points (P1)":
        st.slider("Scatterer density [/mm²]", 10, 250, key="density", step=10, on_change=mark_custom,
                  help="Simulation time grows linearly with density")
        st.number_input("Realisation seed", 0, 999, key="seed", on_change=mark_custom)
        st.slider("Bright-point amplitude", 0.0, 80.0, key="bright_amp", step=1.0, on_change=mark_custom,
                  help="≈ 25·√(density/100) gives ~20 dB above speckle")

with sb.expander("Transducer & transmit", expanded=True):
    st.select_slider("Elements N", [16, 32, 48, 64, 96, 128], key="n", on_change=mark_custom)
    st.slider("Centre frequency f₀ [MHz]", 3.0, 8.0, key="f0", step=0.5, on_change=mark_custom)
    st.slider("Plane-wave angle [°]", -20, 20, key="angle", on_change=mark_custom)

with sb.expander("Noise"):
    st.toggle("Add white noise to RF", key="noise", on_change=mark_custom)
    if st.session_state.noise:
        st.slider("SNR [dB]", 0, 40, key="snr", on_change=mark_custom)

with sb.expander("Beamformers", expanded=True):
    st.multiselect("Beamformers", BF_ALL, key="chosen", label_visibility="collapsed")
    if "MV (Capon)" in st.session_state.chosen:
        st.slider("MV subarray L / N", 0.1, 0.9, key="L_frac", step=0.05, on_change=mark_custom)
        st.select_slider("MV diagonal loading ε", [1e-4, 1e-3, 1e-2, 1e-1, 1.0], key="reg",
                         format_func=lambda v: f"{v:g}", on_change=mark_custom)
        st.slider("MV axial averaging K [λ]", 0.0, 3.0, key="K_lambda", step=0.5, on_change=mark_custom)

with sb.expander("Display"):
    st.segmented_control("Image grid", list(GRIDS), key="grid",
                         help="Fast: 0.2 × 0.1 mm · Fine: 0.1 × 0.05 mm (≈4× slower MV)")
    st.slider("Dynamic range [dB]", 20, 80, key="dr", step=5)
    st.toggle("Show CR / gCNR regions", value=True, key="show_roi")

s = st.session_state

# ---------------------------------------------------------------- header
lam = cfg.C / (s.f0 * 1e6)
D = s.n * PITCH
st.markdown(
    '<div class="hero"><h1>Ultrasound Beamforming Simulator</h1>'
    "<p>PyMUST SIMUS · single plane wave · delay-and-sum vs adaptive minimum-variance (Capon) on the same "
    "channel data</p></div>", unsafe_allow_html=True)

c = st.columns(5)
c[0].metric("Wavelength λ", f"{lam * 1e3:.3f} mm")
c[1].metric("Aperture D", f"{D * 1e3:.1f} mm", help=f"{s.n} elements × 0.30 mm pitch")
c[2].metric("f-number at 30 mm", f"{30e-3 / D:.2f}")
c[3].metric("Theory FWHM at 30 mm", f"{1.2 * lam * 30e-3 / D * 1e3:.2f} mm", help="1.2 λ z / D")
c[4].metric("Sampling fₛ", f"{4 * s.f0:.0f} MHz")

if not s.chosen:
    st.warning("Pick at least one beamformer in the sidebar.")
    st.stop()

# ---------------------------------------------------------------- run
if run:
    phantom = PHANTOMS[s.phantom]
    prog = st.progress(0, text="Simulating RF channel data with SIMUS…")
    rf, sx, sz, src, t_sim = simulate(phantom, s.n, s.f0, s.angle, s.density, s.seed, s.bright_amp)
    rf_n = add_noise(rf, s.f0, s.snr if s.noise else None, s.seed)

    dx, dz = GRIDS[s.grid]
    x_axis = np.arange(-8e-3, 8e-3 + 1e-9, dx)
    z_axis = np.arange(18e-3, 42e-3 + 1e-9, dz)
    chosen = tuple(bf for bf in BF_ALL if bf in s.chosen)
    mv_args = (s.L_frac, s.reg, s.K_lambda)
    prog.progress(30, text=f"Beamforming {x_axis.size * z_axis.size:,} pixels ({', '.join(chosen)})…")
    env, times = beamform(rf_n, s.n, s.f0, s.angle, x_axis, z_axis, chosen, *mv_args)

    targets = cfg.P1_POINTS_MM if phantom == "p1" else cfg.P2_BRIGHT_POINTS_MM
    zoom = {}
    for k, (px, pz) in enumerate(targets):
        prog.progress(60 + int(35 * k / len(targets)), text=f"Fine grid around point ({px}, {pz}) mm…")
        zx = np.arange(px * 1e-3 - 1.5e-3, px * 1e-3 + 1.5e-3 + 1e-9, 0.03e-3)
        zz = np.arange(pz * 1e-3 - 1e-3, pz * 1e-3 + 1e-3 + 1e-9, 0.05e-3)
        zoom[(px, pz)] = (zx, zz, beamform(rf_n, s.n, s.f0, s.angle, zx, zz, chosen, *mv_args)[0])
    prog.empty()

    # metrics
    rows = []
    for bf in chosen:
        row = {"Beamformer": bf, "Time [s]": times[bf]}
        if phantom == "p2":
            inside, bg = mt.cyst_masks(x_axis, z_axis)
            row["CR [dB]"] = mt.contrast_ratio(env[bf], inside, bg)
            row["gCNR"] = mt.gcnr(env[bf], inside, bg)
        fw = [mt.fwhm(zenv[bf], zx) * 1e3 for zx, zz, zenv in zoom.values()]
        ps = [mt.psl(zenv[bf], zx) for zx, zz, zenv in zoom.values()]
        row["Mean FWHM [mm]"] = float(np.nanmean(fw))
        row["Mean PSL [dB]"] = float(np.nanmean(ps))
        for (px, pz), f in zip(zoom, fw):
            row[f"FWHM ({px},{pz})"] = f
        rows.append(row)

    s.result = dict(phantom=phantom, n=s.n, f0=s.f0, rf=rf_n, sx=sx, sz=sz, src=src, t_sim=t_sim,
                    x=x_axis, z=z_axis, env=env, times=times, zoom=zoom, chosen=list(chosen), rows=rows)
    s.run_count = s.get("run_count", 0) + 1
    label = (f"#{s.run_count} ·{'points' if phantom == 'p1' else 'cyst'} · N={s.n} · {s.f0:g} MHz · "
             f"{s.angle}° · {'SNR ' + str(s.snr) + ' dB' if s.noise else 'no noise'}")
    for row in rows:
        s.history.append({"Run": label, **{k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}})
    st.toast(f"Done: SIMUS {t_sim:.1f} s, total {t_sim + sum(times.values()):.1f} s")

# ---------------------------------------------------------------- empty state
if "result" not in s:
    st.markdown("#### How it works")
    cols = st.columns(4)
    steps = [("1 · Phantom", "Point targets or an anechoic cyst in speckle with two bright points."),
             ("2 · SIMUS", "PyMUST simulates the RF echo on every element for one plane wave."),
             ("3 · Beamform", "DAS (rectangular, Hamming) and Capon MV on the same delayed channel data."),
             ("4 · Measure", "FWHM and PSL on points, CR and gCNR on the cyst, and run time.")]
    for col, (t, d) in zip(cols, steps):
        col.markdown(f'<div class="step"><b>{t}</b><br>{d}</div>', unsafe_allow_html=True)
    st.write("")
    st.info("Pick a **preset** or adjust the settings in the sidebar, then press **Run simulation**.")
    st.stop()

r = s.result

# ---------------------------------------------------------------- results
tab_img, tab_met, tab_prof, tab_data, tab_hist = st.tabs(
    ["B-mode images", "Metrics", "Point profiles", "Phantom & RF", "Run history"])

with tab_img:
    st.plotly_chart(bmode_figure(r, s.dr, s.show_roi), width="stretch",
                    config={"displaylogo": False, "toImageButtonOptions": {"format": "png", "scale": 2}})
    st.caption("Drag to zoom, double-click to reset, hover for values. The camera icon saves a PNG."
               + (" Red circle: cyst ROI (r < 3 mm). Yellow ring: background (5.5–7.5 mm)."
                  if r["phantom"] == "p2" and s.show_roi else ""))

with tab_met:
    base = r["rows"][0]
    cols = st.columns(len(r["rows"]))
    for col, row in zip(cols, r["rows"]):
        with col:
            st.markdown(f'<div class="bfhead" style="color:{BF_COLOR[row["Beamformer"]]}">'
                        f'{row["Beamformer"]}</div>', unsafe_allow_html=True)
            same = row is base
            if r["phantom"] == "p2":
                st.metric("gCNR", f"{row['gCNR']:.3f}",
                          None if same else f"{row['gCNR'] - base['gCNR']:+.3f}")
                st.metric("CR", f"{row['CR [dB]']:.1f} dB",
                          None if same else f"{row['CR [dB]'] - base['CR [dB]']:+.1f} dB", delta_color="inverse")
            st.metric("Mean FWHM", f"{row['Mean FWHM [mm]']:.3f} mm",
                      None if same else f"{row['Mean FWHM [mm]'] - base['Mean FWHM [mm]']:+.3f} mm",
                      delta_color="inverse")
            st.metric("Mean PSL", f"{row['Mean PSL [dB]']:.1f} dB",
                      None if same else f"{row['Mean PSL [dB]'] - base['Mean PSL [dB]']:+.1f} dB",
                      delta_color="inverse")
            st.metric("Beamforming time", f"{row['Time [s]']:.3f} s")
    st.caption(f"Changes are relative to {base['Beamformer']}; green means better. "
               f"SIMUS took {r['t_sim']:.1f} s. FWHM and PSL come from a fine 0.03 mm grid around each point.")
    st.dataframe([{k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items()} for row in r["rows"]],
                 hide_index=True, width="stretch")

with tab_prof:
    left, right = st.columns([1, 3])
    pts = list(r["zoom"])
    sel = left.radio("Point", pts, format_func=lambda p: f"({p[0]}, {p[1]}) mm")
    th = 1.2 * cfg.C / (r["f0"] * 1e6) * sel[1] * 1e-3 / (r["n"] * PITCH) * 1e3
    left.metric("Theory FWHM (rect.)", f"{th:.3f} mm")
    zx = r["zoom"][sel][0]
    for bf in r["chosen"]:
        left.metric(f"{BF_SHORT[bf]} FWHM", f"{mt.fwhm(r['zoom'][sel][2][bf], zx) * 1e3:.3f} mm")
    right.plotly_chart(profile_figure(r["zoom"], sel, r["chosen"], s.dr), width="stretch",
                       config={"displaylogo": False})
    right.plotly_chart(zoom_figure(r["zoom"], sel, r["chosen"], s.dr), width="stretch",
                       config={"displaylogo": False})

with tab_data:
    c1, c2 = st.columns(2)
    sx, sz, src = r["sx"] * 1e3, r["sz"] * 1e3, r["src"]
    if len(sx) > 20000:  # thin out for the browser
        k = np.random.default_rng(0).choice(len(sx), 20000, replace=False)
        sx, sz, src = sx[k], sz[k], src[k]
    fig = go.Figure(go.Scattergl(x=sx, y=sz, mode="markers",
                                 marker=dict(size=3 if len(sx) > 50 else 10, color=np.abs(src),
                                             colorscale="ice", cmin=0, cmax=2, showscale=False)))
    half = r["n"] * PITCH * 1e3 / 2
    fig.add_shape(type="line", x0=-half, x1=half, y0=14, y1=14, line=dict(color="#2dd4bf", width=6))
    fig.add_annotation(x=0, y=13, text=f"array: {r['n']} elements, {2 * half:.1f} mm", showarrow=False,
                       font=dict(color="#2dd4bf"))
    fig.update_yaxes(autorange="reversed", title_text="z [mm]", scaleanchor="x", gridcolor="#1f2a40")
    fig.update_xaxes(title_text="x [mm]", gridcolor="#1f2a40")
    fig.update_layout(title=f"Phantom: {len(r['sx']):,} scatterers")
    c1.plotly_chart(fig_layout(fig, 520), width="stretch", config={"displaylogo": False})

    rf = r["rf"]
    lim = np.percentile(np.abs(rf), 99.5)
    t_us = np.arange(rf.shape[0]) / (4 * r["f0"])
    fig = go.Figure(go.Heatmap(z=rf, x=np.arange(1, rf.shape[1] + 1), y=t_us, colorscale="gray",
                               zmin=-lim, zmax=lim, showscale=False,
                               hovertemplate="element %{x}<br>%{y:.2f} µs<extra></extra>"))
    fig.update_yaxes(autorange="reversed", title_text="time [µs]")
    fig.update_xaxes(title_text="element")
    fig.update_layout(title="Raw RF channel data (one column per element)")
    c2.plotly_chart(fig_layout(fig, 520), width="stretch", config={"displaylogo": False})

with tab_hist:
    if s.history:
        st.caption("Every run in this session. Use it to compare settings, e.g. N = 64 vs 128 (experiment E2).")
        st.dataframe(s.history, hide_index=True, width="stretch")
        buf = io.StringIO()
        keys = list(dict.fromkeys(k for h in s.history for k in h))
        w = csv.DictWriter(buf, fieldnames=keys)
        w.writeheader()
        w.writerows(s.history)
        b1, b2 = st.columns([1, 5])
        b1.download_button("Download CSV", buf.getvalue(), "simulator_runs.csv", "text/csv")
        if b2.button("Clear history"):
            s.history = []
            st.rerun()
