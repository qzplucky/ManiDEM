# ManiDEM — Self-Supervised DEM Inversion with a Frozen Smooth Manifold

`ManiDEM` is a fully **self-supervised** Differential Emission Measure (DEM) inversion
method for SDO/AIA EUV imagery.  It removes the temperature-axis **wiggle** of
unregularised DEM inversion *by construction*: the predicted DEM is constrained to
a fixed, non-linear **smooth manifold** learned offline from synthetic DEMs, so no
output can oscillate along `log T` regardless of the latent code.

The method is described in detail in `ManiDEM.TEX` (the accompanying manuscript).
This directory contains the **core training code** (network, configuration, data
loading, Stage-1 VAE / Stage-2 inversion training) as a self-contained snapshot.

---

## 1. Method in one paragraph

DEM inversion from EUV imaging is ill-posed: six AIA bands
(`94 131 171 193 211 335 Å`) constrain a **21-bin** DEM
(`log T ∈ [5.5, 7.5]`, `ΔlogT = 0.1`), leaving a large null space.  ManiDEM works in
two stages:

* **Stage 1 — learn a smooth DEM manifold (offline, once).**  A variational
  autoencoder (`DEMVAE`) is trained on a broad synthetic DEM ensemble
  (single/multi-component Gaussians, quiet-Sun and flare hot tails).  Only the
  **decoder** (`DEMDecoder`) is kept and **frozen**.  Crucially, the decoder does
  *not* output 21 independent DEM bins: it predicts the coefficients of a fixed set
  of **radial-basis-function (RBF) bumps** on the `logT` grid and sums them.  Because
  the RBF basis is smooth in `logT`, *every* latent code maps to a smooth DEM by
  construction — the wiggle is structurally impossible.

* **Stage 2 — per-pixel inversion (self-supervised).**  A per-pixel MLP
  (`PixelLatentMLP`) predicts the latent code from the six observed bands (plus an
  iteratively-fedback residual), refined over `n_iter` unrolled steps by the
  differentiable CHIANTI forward model.  The loss is **pure AIA reconstruction L1**
  in log-intensity space — **no DEM labels, no hand-chosen regulariser tuning**.

This is summarised by the equations (also in the manuscript):

\[
\mathcal L_{\rm VAE} = \mathbb E_{q_\phi(\mathbf z\mid\ell)}
  \big\lVert D(\mathbf z)-\ell\big\rVert_1
  + \beta\,\mathrm{KL}\!\big(q_\phi(\mathbf z\mid\ell)\,\|\,\mathcal N(0,I)\big),
\]
with a Gaussian encoder and the reparameterisation trick
\(\mathbf z = \boldsymbol\mu + \boldsymbol\sigma\odot\boldsymbol\varepsilon,\;
\boldsymbol\varepsilon\sim\mathcal N(\mathbf 0,\mathbf I)\).

---

## 2. Directory layout

```
github/
├── core/                          # ← core training package
│   ├── __init__.py
│   ├── config.py                  # bands, logT grid, EM_REF
│   ├── model.py                   # DEMVAE, DEMDecoder, PixelLatentMLP, NaivePixelMLP, ...
│   ├── physics.py                 # CHIANTI forward model + R(T) builder
│   ├── data.py                    # SolarDB CEA FITS loading / datasets
│   ├── loss.py                    # self-supervised losses
│   ├── gen_dem.py                 # Stage-1 VAE training + Stage-2 loss/forward helpers
│   ├── train_basis.py             # SyntheticHotDataset (Stage-2 hot augmentation)
│   ├── train_stage2.py            # Stage-2 inversion training (main entry)
│   ├── gen_dem_ae.py              # alias shim → gen_dem.py (legacy import compat)
│   └── model_ae.py                # alias shim → model.py (legacy import compat)
├── eval_solardb_combined.py       # SolarDB visualisation (reconstruction + temperature slices)
├── eval_ae_basis.py               # helper: invert_latentmlp (wraps core.gen_dem.iterative_latent_forward)
├── eval_solardb_ae.py             # helper: load_solardb_stack + BANDS (SolarDB FITS loading)
├── dn2dem_pos.py                  # Hannah & Kontar regularised inversion (wrapper)
├── demmap_pos.py                  # H&K inversion core (parallel, per-pixel)
├── dem_inv_gsvd.py                # GSVD inversion primitive (numpy-only)
├── dem_reg_map.py                 # regularisation-map primitive (numpy-only)
├── response_cache/                # R_chianti_6b.npz — precomputed CHIANTI response R (21×6)
├── stats_qs.json                  # per-band log10(DN/s) mean/std (input normalisation)
├── basis/                         # frozen RBF decoders
│   ├── dem_decoder_d8r.pt         #   Stage-1 example (hidden=64)
│   └── dem_decoder_n16_w0.45.pt   #   CANONICAL manuscript decoder (hidden=128)
├── checkpoints/
│   └── best_latentmlp.pt          # CANONICAL manuscript Stage-2 inversion model
├── case/                          # SolarDB visualisation outputs (see case/README.md)
│   ├── solardb_*_combined.png     #   reconstruction + temperature-slice figures
│   └── solardb_*_demcurve.png     #   1-D DEM curves
├── requirements.txt
└── README.md
```

### Module responsibilities

**`core/` — training (self-contained; imports each other by plain name)**

| File | Contents |
|---|---|
| `config.py` | `BANDS`, `logT_grid()` (21 bins), `dT_grid()`, `EM_REF = 1e21`. |
| `model.py` | `DEMEncoder`, `DEMDecoder` (frozen RBF), `DEMVAE`, `PixelLatentMLP`, `NaivePixelMLP`, legacy `PixelMLP`/`BasisMLP`/`DEMUNet`. |
| `physics.py` | `CHIANTIForward` (differentiable `log10(DEM) → I`), `compute_response_matrix` (fiasco/aiapy), `toy_response_matrix`, `load_or_build_response`. |
| `data.py` | SolarDB CEA discovery, frame indexing, `SolarDBDEMDataset`, `build_datasets`. |
| `loss.py` | `dem_loss` (L1 recon + sparsity + TV + max-entropy), legacy basis losses. |
| `gen_dem.py` | `train_dem_vae` (Stage-1), `load_frozen_decoder`, `latent_iter_loss` / `naive_iter_loss` (Stage-2), `_ae_ensemble`. |
| `train_basis.py` | `SyntheticHotDataset`, `SyntheticColdARDataset` (Stage-2 label-free hot/cold augmentation). |
| `train_stage2.py` | Stage-2 `PixelLatentMLP` training loop (main entry). |
| `gen_dem_ae.py`, `model_ae.py` | alias shims → `gen_dem.py` / `model.py` (legacy import compatibility). |

**top level — visualisation, H&K reference, data**

| File | Contents |
|---|---|
| `eval_solardb_combined.py` | SolarDB 5-row reconstruction + temperature-slice figure (uses canonical model by default). |
| `eval_ae_basis.py` | `invert_latentmlp` (wraps `core.gen_dem.iterative_latent_forward`). |
| `eval_solardb_ae.py` | `load_solardb_stack` + `BANDS` (SolarDB FITS loading). |
| `dn2dem_pos.py` / `demmap_pos.py` / `dem_inv_gsvd.py` / `dem_reg_map.py` | Hannah & Kontar regularised inversion chain. |

**Note on running:** the `core/` modules use plain absolute imports (`import config`,
`from model import ...`), so `core/` must be on `sys.path`.  The top-level scripts
(`eval_*.py`) already add `core/` to `sys.path` themselves; for training, run from
this directory (see §5 / §6), or `cd core && python train_stage2.py ...`.

---

## 3. Environment

```bash
conda create -n manidem python=3.10
conda activate manidem
pip install -r requirements.txt
```

Only `torch`, `numpy`, `astropy`, `scipy` are required for training.
`fiasco` + `aiapy` are needed **only** if you regenerate the CHIANTI response matrix
from scratch (see §5).

---

## 4. Data

### 4.1 Precomputed response matrix (already included)

`response_cache/R_chianti_6b.npz` contains the 6-band CHIANTI temperature-response
matrix `R` of shape `(21, 6)`, computed from the curated ion list in
`physics.compute_response_matrix`.  The core training loop reads it directly and
never calls fiasco.

### 4.2 External AIA observations (NOT included — must be provided)

The Stage-2 training data are **real AIA observations**, supplied at runtime via
four **required** CLI flags to `train_stage2.py` (`--qs-root`, `--mix-root`,
`--fl-root`, `--solardb-root`).  No data are hard-coded in the source.

| Flag | Example path (original machine) | Contents |
|---|---|---|
| `--qs-root` | `/home/zth24029/project/data/classified_aia_bands_fits` | Quiet-Sun 2021-02-18 (`0094-HR` layout) |
| `--mix-root` | `/home/zth24029/project/data/classified_aia_fits` | Mixed 2024-05-15 (AR/flare) |
| `--fl-root` | `/home/zth24029/project/data/aia_synoptic_20110905` | Flare day 2011-09-05 (`AIA*_{band}.fits`) |
| `--solardb-root` | `/home/zth24029/project/BasisDEM/solardb_data` | Real AR cutouts (SHARP-CEA) |

The two full-disk layouts are handled by `GenericDiskPatchDataset` (`{band}-HR`) and
`FlatFlarePatchDataset` (`AIA*_{band}.fits`); the SolarDB cutouts by
`data.SolarDBDEMDataset`.

---

## 5. Stage 1 — train + freeze the smooth decoder (VAE)

Build the frozen non-linear basis (an RBF-bump decoder).  This is a *one-time*
offline step; the shipped `basis/dem_decoder_d8r.pt` is an example output.

```bash
# from the github/ directory
python core/gen_dem.py \
    --latent 8 --hidden 64 --n-rbf 16 --rbf-width 0.45 \
    --n-synth 20000 --epochs 300 --beta 1e-3 --batch-size 1024 \
    --device cuda:0 \
    --out basis/dem_decoder.pt
```

Key hyper-parameters:

| Flag | Default | Meaning |
|---|---|---|
| `--latent` | 8 | latent dimension `d` (≥ 6) |
| `--n-rbf` / `--rbf-width` | 16 / 0.45 | #RBF bumps and their width on `logT` (sets the smoothness prior) |
| `--n-synth` | 20000 | synthetic ensemble size |
| `--epochs` | 300 | VAE training epochs |
| `--beta` | 1e-3 | KL weight |

The saved artifact is a `torch` dict:
`{decoder, latent, hidden, n_bins, logT, n_rbf, rbf_width, beta, recon_l1}`.

---

## 6. Stage 2 — per-pixel inversion training (main entry)

Train `PixelLatentMLP` with the frozen decoder, using pure AIA reconstruction L1
over `n_iter` unrolled residual steps.  The four data roots are **required**:

```bash
# from the github/ directory
python core/train_stage2.py \
    --qs-root /path/to/classified_aia_bands_fits \
    --mix-root /path/to/classified_aia_fits \
    --fl-root /path/to/aia_synoptic_20110905 \
    --solardb-root /path/to/solardb_data \
    --device cuda:0
```

Reproduces the **no-augmentation** model (`--mix-hot 0`, no synthetic hot patches),
saved as `checkpoints/best_latentmlp_diverse_noaug.pt`.

### Key flags

| Flag | Default | Meaning |
|---|---|---|
| `--qs-root` / `--mix-root` / `--fl-root` / `--solardb-root` | *(required)* | real AIA data roots (§4.2) |
| `--decoder` | `basis/dem_decoder_d8r.pt` | frozen RBF decoder (Stage-1 output) |
| `--epochs` | 40 | number of epochs |
| `--n-iter` | 3 | residual-unroll steps (weight-shared) |
| `--batch-size` | 256 | batch size |
| `--lr` | 1e-3 | Adam learning rate |
| `--mix-hot` | 0.0 | fraction of synthetic hot patches to mix in (0 = no augmentation) |
| `--hot-frac` | 0.6 | per-pixel probability of a hot component (used if `mix-hot>0`) |
| `--warm-start` | `checkpoints/best_latentmlp_d8r_e100.pt` | optional warm start (missing → random init) |
| `--device` | `cuda:0` | device |

### 6.1 The loss (pure self-supervised L1)

```python
from gen_dem import latent_iter_loss
loss, parts = latent_iter_loss(model, decoder, x, logI, forward,
                               bmean_t, bstd_t, n_iter=3, mask=mask)
```

* `x` : `(B, 6, H, W)` normalised AIA (`(log10 I - band_mean)/band_std`).
* `logI` : `(B, 6, H, W)` physical `log10(DN/s)` — the observation target.
* Over `n_iter` steps the input is `[x, residual]` (12 channels), the model predicts
  `z`, the frozen decoder maps `z → log_dem`, the forward model reconstructs the
  bands, and the normalised residual feeds the next step.  No DEM labels are used.

### 6.2 SolarDB visualisation: reconstruction + temperature slices

`eval_solardb_combined.py` produces the **5-row, 6-column** combined figure for a
SolarDB active region — observed / ManiDEM / H&K reconstructions of the six bands
(rows 0-2), then Total-EM + per-`logT` temperature-slice maps for ManiDEM and H&K
(rows 3-4) — plus a 1-D DEM curve and per-event metrics over the connected bright
region.  It uses the pre-trained canonical model by default.

```bash
# from the github/ directory (the script auto-adds core/ to sys.path)
python eval_solardb_combined.py \
    --event /path/to/solarDB/AR11302/2011_09_25_0431 \
    --event-label AR11302 \
    --device cpu --outdir out
```

| Flag | Default | Meaning |
|---|---|---|
| `--event` | *(required)* | SolarDB AR event dir with `cea/aia.euv/12m/<band>/fits/*.fits` |
| `--ckpt` | `checkpoints/best_latentmlp.pt` | Stage-2 inversion model |
| `--decoder` | `basis/dem_decoder_n16_w0.45.pt` | frozen RBF decoder |
| `--slice-logts` | `5.7,6.1,6.5,6.9,7.1` | temperature slices to show |
| `--select` | `median` | frame choice: `median`/`hottest`/`quiet` |
| `--full` | *(off)* | use the whole frame instead of the bright-region mask |
| `--outdir` | `out` | output directory |

Dependencies for this script: `matplotlib`, `sunpy` (registers the official
`sdoaia*` colour maps), and the shipped H&K chain (`dn2dem_pos`/`demmap_pos`/
`dem_inv_gsvd`/`dem_reg_map`) which requires `tqdm` + `threadpoolctl` — all listed
in `requirements.txt`.

Pre-generated outputs for several SolarDB events (AR11283, AR11302, AR11429,
AR11515, AR11877, AR12192) are included in `case/`, with a per-event metrics table
and reproduction notes in `case/README.md`.

---

## 7. Model configuration notes

* **Latent dimension vs smoothness.**  The latent `d` sets the *capacity* of the
  `z → coefficient` map; the *smoothness* is fixed entirely by the RBF bump grid
  `(n_rbf, width)`.  In the manuscript `d=8`, `n_rbf=16`, `width=0.45` for the
  deployed model.
* **Decoder variants.**  `basis/dem_decoder_d8r.pt` in this snapshot is `n_rbf=16,
  width=0.45, hidden=64`.  A canonical manuscript decoder with `hidden=128` is used
  in the published model (`复核/core/mod/dem_decoder_n16_w0.45.pt` in the parent
  repo); pass `--decoder <path>` to `train_stage2.py` to use it.  The Stage-1 training
  code (`gen_dem.py --hidden 128 --n-rbf 16 --rbf-width 0.45`) reproduces it.
* **Naive baseline.**  `NaivePixelMLP` + `naive_iter_loss` provide the
  smooth-prior-free lower bound for ablation (direct 21-bin DEM regression).

---

## 8. Reproducing the manuscript numbers

The manuscript tables/figures are produced by the evaluation scripts in the parent
repository (`ManiDEM/ManiDEM/eval/`, README-mapped to each `tab:`/`fig:`).  This
`github/` directory contains only the **training** core.  See `ManiDEM.TEX` for the
full method and results.

The canonical paper model uses **N16 W0.45** (`hidden=128`):
```bash
# from the github/ directory
# Stage 1 -> canonical decoder
python core/gen_dem.py --latent 8 --hidden 128 --n-rbf 16 --rbf-width 0.45 \
    --n-synth 20000 --epochs 300 --beta 1e-3 --device cuda:0 \
    --out basis/dem_decoder_n16_w0.45.pt

# Stage 2 -> canonical inversion model (data roots required)
python core/train_stage2.py \
    --qs-root /path/to/classified_aia_bands_fits \
    --mix-root /path/to/classified_aia_fits \
    --fl-root /path/to/aia_synoptic_20110905 \
    --solardb-root /path/to/solardb_data \
    --decoder basis/dem_decoder_n16_w0.45.pt \
    --device cuda:0
```

---

## 9. Pre-trained models (shipped in this repo)

The canonical manuscript weights are included, so you can run inference without
re-training:

| File | Model | Description |
|---|---|---|
| `checkpoints/best_latentmlp.pt` | `PixelLatentMLP` (latent=8, hidden=128) | **canonical Stage-2 inversion network** (N16 W0.45). |
| `basis/dem_decoder_n16_w0.45.pt` | frozen RBF `DEMDecoder` (hidden=128) | **canonical frozen smooth manifold** (n_rbf=16, width=0.45). |
| `basis/dem_decoder_d8r.pt` | frozen RBF `DEMDecoder` (hidden=64) | example/no-augment decoder used by the default `train_stage2.py`. |

They pair as: `best_latentmlp.pt` + `dem_decoder_n16_w0.45.pt` = the manuscript model.
Loading the pair (verified):

```python
import sys; sys.path.insert(0, '.'); sys.path.insert(0, 'core')
import torch
from gen_dem import load_frozen_decoder   # from core/gen_dem.py (core/ on path)
from model import PixelLatentMLP          # from core/model.py

dec, meta = load_frozen_decoder('basis/dem_decoder_n16_w0.45.pt', device='cpu')
latent = meta['latent']
model = PixelLatentMLP(in_ch=12, hidden=128, latent=latent)
model.load_state_dict(torch.load('checkpoints/best_latentmlp.pt', map_location='cpu'))
model.eval()
# forward a (B,12,H,W) normalised 6-band + residual patch -> 21-bin log_dem
# z = model(x);  log_dem = dec(z)   # (B,21,H,W)
```

---

## 10. Notes on the snapshot

* The Stage-2 data paths are **not hard-coded**; they are supplied via the required
  `--qs-root / --mix-root / --fl-root / --solardb-root` CLI flags (§4.2).  Provide
  your own copies when re-training.
* `core/train_basis.py`'s `main()` also depends on legacy modules (`train_qs`,
  `gen_dem_basis`) that are **not** included here; only its `SyntheticHotDataset`
  / `SyntheticColdARDataset` classes are used by Stage-2 training and import fine.
* `core/physics.py` sets `XUVTOP` to a local CHIANTI database path; it only matters
  when rebuilding the response matrix and can be ignored if you keep the shipped `R`.
* The `core/` modules use plain absolute imports, so `core/` must be on `sys.path`
  (the top-level `eval_*.py` scripts add it automatically; training commands run
  from the `github/` directory as shown in §5 / §6).
* The pre-trained models are from the original training environment and are
  provided as-is for inference/reproduction of the manuscript numbers.

## 11. Citation

If you use ManiDEM, please cite the accompanying manuscript.
