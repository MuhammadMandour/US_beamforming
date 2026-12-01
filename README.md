# Adaptive Minimum-Variance vs. Delay-and-Sum Beamforming

**A PyMUST (SIMUS) simulation study for 64- and 128-element linear arrays**
Medical Imaging I (SBE 4120), Fall 2026 · Team 15: Mohamed Khaled, Mohamed Ahmed Gad, Mahmoud Mohamed, Mohamed Hamdy

We simulate one 0° plane wave on an L11-5v linear array (5 MHz, 0.30 mm pitch) with PyMUST. On
the **same channel data** we compare three receive beamformers:
- delay-and-sum with rectangular weights
- delay-and-sum with Hamming weights
- adaptive Capon minimum-variance (MV) from USTB

We measure lateral resolution, sidelobes, cyst contrast and run time. The repository also includes
an **interactive simulator** for exploring the same pipeline.

![Simulator: cyst phantom, three beamformers side by side](docs/app_cyst_images.png)

---

## Contents

- [Pipeline](#pipeline)
- [Interactive simulator](#interactive-simulator)
- [Results](#results)
- [Setup](#setup)
- [Reproducing the study](#reproducing-the-study)
- [Files](#files)
- [Checks and notes](#checks-and-notes)

---

## Pipeline

![Pipeline](docs/pipeline.svg)

| Step | Tool | What happens |
|---|---|---|
| Phantoms | our code | **P1**: five points at (0,20), (0,30), (0,40), (±6,30) mm. **P2**: speckle with an anechoic 4 mm cyst at (0,30) mm and bright points at (−6,22) and (6,38) mm |
| Simulation | PyMUST `simus` | RF signal on every element for one 0° plane wave, fs = 20 MHz |
| Noise and I/Q | our code, `rf2iq` | white Gaussian noise at 20 dB SNR (or none), then demodulation |
| Delays | PyMUST `dasmtx` | sparse DAS matrix, split per channel → delayed signal of every element at every pixel |
| Beamforming | NumPy, USTB | DAS-rect, DAS-Hamming (fixed `hamming(N)`), MV (L = N/2, K = 1.5λ, ε = 1/100) |
| Metrics | our code | FWHM and PSL on points, CR and gCNR on the cyst, wall-clock time |

What SIMUS produces, from phantom to raw RF to the DAS image:

![Phantom → RF channel data → B-mode](docs/simulation_overview.png)

---

## Interactive simulator

```powershell
.venv\Scripts\python.exe -m streamlit run app.py
```

This opens <http://localhost:8501>. To use it:
1. Pick a **preset**, for example one of the proposal's experiments (E1, E2), or set the parameters yourself.
2. Press **Run simulation**. The estimated time is shown under the button.

You can change these settings:
- phantom, scatterer density and realisation seed
- number of elements, f₀ and plane-wave angle
- noise level
- which beamformers to run, and the MV settings L, ε and K
- image grid and dynamic range

| Metrics, relative to DAS-rect (green = better) | Point profiles with theoretical FWHM |
|---|---|
| ![Metrics tab](docs/app_cyst_metrics.png) | ![Point profiles tab](docs/app_point_profiles.png) |

<details>
<summary>More screenshots</summary>

**Phantom and raw RF data**
![Phantom & RF tab](docs/app_phantom_rf.png)

**Run history** (compare runs, export to CSV)
![Run history tab](docs/app_history.png)

**Start screen**
![Start screen](docs/app_start.png)

</details>

---

## Results

All numbers come from `results/*_summary.csv` and are means over five speckle realisations, or over
five noise seeds for noisy P1.

### Cyst images (P2, noiseless, −60 dB)

![Cyst images: 3 beamformers × 2 arrays](docs/cyst_clean.png)

### Lateral resolution (P1)

![FWHM vs depth](docs/fwhm_vs_depth.png)

- **DAS-rect is wider than 1.2λz/D.** With 128 elements it measures 0.30, 0.38 and 0.46 mm against
  0.19, 0.29 and 0.39 mm at 20, 30 and 40 mm. The excess is largest at shallow depth (low f-number),
  where element directivity shrinks the effective aperture.
- **Hamming is about 40% wider than DAS-rect,** with much lower sidelobes. For example, at 30 mm and
  N = 128 the PSL is −41 dB against −19 dB.
- **MV is the narrowest on noiseless points.** Its 0.07–0.16 mm is close to the 0.03 mm grid step,
  so this is a best case. With 20 dB noise its advantage mostly disappears.

### Cyst contrast (P2)

![gCNR and CR](docs/contrast.png)

- **Both Hamming and MV clearly beat DAS-rect.** gCNR goes from 0.95 to about 0.99 with 128 elements.
- **MV is not better than Hamming:** their gCNR values are equal within the error bars.
- **MV darkens the cyst more than it improves detectability.** With 64 elements its CR is −43 dB
  against −38 dB for Hamming, at the same gCNR. This is the dark-region effect described in
  Rindal et al. (2017).

### Run time

![Run time](docs/runtime.png)

MV takes seconds per image, while DAS takes milliseconds. The MV time grows about 3.4× from 64 to 128
elements on the cyst grid.

### Against the proposal's hypotheses

| Hypothesis | Outcome |
|---|---|
| H1: DAS-rect FWHM within ±15% of 1.2λz/D | ✗ 20–56% wider, mostly from element directivity at low f-number |
| H1: Hamming is wider with lower sidelobes | ✓ |
| H1: MV is narrower than DAS, and noise reduces the gain | ✓ |
| H1: MV deepens the cyst more than it raises gCNR | ✓, and MV's gCNR is no better than Hamming's |
| H2: DAS FWHM doubles from 128 to 64 elements | ✗ it grows 1.5–1.8× |
| H2: MV-64 beats DAS-64 but does not reach DAS-128 | ✓ with noise and on bright points in speckle; ✗ on noiseless isolated points |
| H2: MV time grows 4–8× from 64 to 128 elements | ~ 3.4× on the cyst grid, about 11× on the point grids |

> **PSL on noisy P1 is limited by noise.** All three beamformers come out at about −10 dB, because
> the P1 points are weak compared with the σ taken from P2. Report PSL from the noiseless runs.

---

## Setup

Windows, PowerShell, Python ≥ 3.9:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Reproducing the study

| Step | Command | Time (this PC) |
|---|---|---|
| 1. Simulate P1 | `python simulate.py --phantom p1` | seconds |
| 2. Simulate P2 (dev + 5 realisations, 64 and 128 elements) | `python simulate.py --phantom p2` | ~10 min |
| 3. Development checks (bright-point level, annulus uniformity) | `python calibrate_dev.py` | ~1 min |
| 4. Metrics on P1 | `python run_experiments.py --phantom p1` | ~5 min |
| 5. Metrics on P2 | `python run_experiments.py --phantom p2` | ~15 min |
| 6. Figures | `python make_figures.py` | seconds |
| 7. README charts and screenshots | `python make_docs.py charts`, then `python make_docs.py screenshots` (with the simulator running) | ~3 min |

Notes:
- Step 7's screenshots also need `pip install playwright` and Microsoft Edge, which Playwright drives.
- Add `--quick` to `run_experiments.py` for a smoke test on coarser grids.
- `simulate.py` skips files that already exist, so you can stop and restart it.
- Measure run times with nothing else running, because they are wall-clock times.

## Files

| File | What it does |
|---|---|
| `config.py` | All parameters: array, phantoms, grids, MV settings, ROIs |
| `params.py` | PyMUST `getparam('L11-5v')` at f₀ with N elements; plane-wave delays |
| `phantoms.py` | P1 points; P2 speckle with cyst and bright points |
| `simulate.py` | `simus`; saves `data/rf_*.npz` |
| `channels.py` | Noise, `rf2iq`, `dasmtx`, per-channel delayed data |
| `beamformers.py` | DAS-rect, DAS-Hamming, USTB `CaponMinimumVariance`, NumPy MV fallback |
| `metrics.py` | FWHM, PSL, CR, gCNR, theoretical FWHM |
| `run_experiments.py` | E1/E2 runs and timing; `results/*_metrics.csv` and `*_summary.csv` |
| `calibrate_dev.py` | Development-realisation checks |
| `make_figures.py`, `show_simulation.py` | Study figures |
| `make_docs.py` | README charts and app screenshots in `docs/` |
| `app.py` | Interactive Streamlit simulator |

## Checks and notes

- **Delayed data:** the per-channel delayed data must sum to the `dasmtx` image, and the script
  stops if they don't.
- **Positions:** point positions are checked against the true positions (within 10 µm).
- **MV implementation:** USTB's MV matches a NumPy version of the proposal's equations to 1e-7.
- **Timing:** MV times exclude numba compilation, because a warm-up call runs first.
- **USTB's axial window:** USTB turns `K_in_lambda = 1.5` into a **half-window** in samples. That is
  11 samples (0.55 mm) on the point grids and 7 samples (0.7 mm) on the cyst grid.
- **Changes from the proposal, made for speed:**
  - P2 density is 100 scatterers/mm² instead of 250. That is about 4 per resolution cell, still
    fully developed speckle.
  - The bright-point amplitude is 25, giving about 20 dB above speckle with 128 elements and about
    17 dB with 64.
  - The P2 grid is 0.15 × 0.1 mm instead of 0.1 × 0.05 mm.
  - Point grids span z ±1 mm instead of ±3 mm.
