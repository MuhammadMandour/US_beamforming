# MV vs DAS beamforming with PyMUST (SIMUS): Team 15, SBE 4120

Python pipeline for the proposal *Adaptive Minimum-Variance vs. Delay-and-Sum Beamforming for
64- and 128-Element Linear Arrays*.

PyMUST simulates the data and builds the delays, and USTB supplies the Capon MV beamformer.
The phantoms, noise, metrics and figures are our own code.

## Setup (Windows, PowerShell)

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Interactive simulator

```powershell
.venv\Scripts\python.exe -m streamlit run app.py
```

This opens http://localhost:8501. On the page you can:
- Choose the phantom, the number of elements, f0, the plane-wave angle, the scatterer density, the noise level and the MV settings.
- Press **Run simulation** to see the images from each beamformer side by side, with CR, gCNR, FWHM, PSL and run time.
- Use the other tabs for point profiles and for the raw phantom and RF data.

## Run order

| Step | Command | Time (this PC) |
|---|---|---|
| 1. Simulate P1 (points) | `python simulate.py --phantom p1` | seconds |
| 2. Simulate P2 (cyst): dev + 5 realisations, 64 and 128 elements | `python simulate.py --phantom p2` | ~10 min |
| 3. Development checks (bright-point level, annulus uniformity) | `python calibrate_dev.py` | ~1 min |
| 4. Beamform and compute metrics on P1 | `python run_experiments.py --phantom p1` | ~5 min |
| 5. Beamform and compute metrics on P2 | `python run_experiments.py --phantom p2` | ~15 min (MV-128 dominates) |

Measure run times with nothing else running: the `time_s` column is wall-clock time.
| 6. Figures | `python make_figures.py` | seconds |

Add `--quick` to `run_experiments.py` for a smoke test on coarser grids.
`simulate.py` skips files that already exist, so you can stop and restart it.

## Files

| File | What it does |
|---|---|
| `config.py` | All parameters (array, phantoms, grids, MV settings, ROIs). Edit here only. |
| `params.py` | PyMUST `getparam('L11-5v')` at 5 MHz with 64 or 128 elements, 0° plane wave |
| `phantoms.py` | P1 points; P2 speckle with cyst and bright points |
| `simulate.py` | `simus` and saving `data/rf_*.npz` |
| `channels.py` | Noise (σ from the 128-element dev P2 RMS, 20 dB), `rf2iq`, `dasmtx`, per-channel delayed data |
| `beamformers.py` | DAS-rect, DAS-Hamming, USTB `CaponMinimumVariance`, and a NumPy MV fallback |
| `metrics.py` | FWHM, PSL, CR, gCNR, theoretical FWHM |
| `run_experiments.py` | E1/E2 runs, timing, `results/*_metrics.csv` and `*_summary.csv` |
| `make_figures.py` | Cyst images (3 beamformers × 2 arrays, −60 dB) and point profiles |

## Checks built in

- The per-channel delayed data sum to the `dasmtx` image (the script stops if they don't).
- Point positions are reported as `peak_dx_mm` and `peak_dz_mm`. The theoretical FWHM, 1.2λz/D,
  is in every point row.
- The USTB MV output was checked against `mv_numpy` (Section 2 equations) on a small grid.
  The relative difference was 1e-7.
- MV run times exclude numba compilation, because a warm-up call runs first.

## Notes for the report

- USTB converts `K_in_lambda = 1.5` to **K = 11 samples as a half-window**, so the axial
  averaging uses 2K+1 = 23 samples (≈1.15 mm). Describe it that way.
- USTB returns the conjugate of wᴴx (its MATLAB convention). We conjugate it back, and the envelope
  is unchanged.
- **Changes from the proposal, made for speed** (all in `config.py`):
  - P2 density is 100 scatterers/mm² instead of 250. That is about 4 per resolution cell, still fully
    developed speckle.
  - The P2 grid is 0.15 × 0.1 mm instead of 0.1 × 0.05 mm.
  - Point grids span z ±1 mm instead of ±3 mm. P1 metrics did not change.
  - Because of the coarser z step, USTB's MV axial half-window is 7 samples (0.7 mm) on the P2 grid
    and 11 samples (0.55 mm) on the point grids.
- Bright-point amplitude is 25, scaled from 40 at 250/mm² to keep about 20 dB above speckle for
  N = 128. Confirm it with `calibrate_dev.py`. N = 64 comes out about 3 dB lower because its
  resolution cell is larger.
