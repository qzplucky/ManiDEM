# SolarDB event cases

This directory collects the combined **reconstruction + temperature-slice** figures
for a set of SolarDB active regions, produced by `../eval_solardb_combined.py`
with the canonical ManiDEM model (`checkpoints/best_latentmlp.pt` +
`basis/dem_decoder_n16_w0.45.pt`).

Each `combined` figure is a 5-row × 6-column panel:

- **rows 0–2** — the six AIA bands (94, 131, 171, 193, 211, 335 Å): observed /
  ManiDEM reconstruction / H&K reconstruction.
- **rows 3–4** — Total EM + per-`logT` temperature-slice maps (ManiDEM / H&K).
- A **green contour** marks the connected bright region used for the 1-D DEM
  average and the event metrics.

## Interpreting the metrics

- **Tpeak / EM** — integrated DEM diagnostics (mean over the bright-region mask);
  lower `|ΔTpeak|` / `|Δlog EM|` vs H&K means better integral agreement.
- **χ² (10%)** — reduced per-band reconstruction χ² under nominal 10% uncertainties;
  ≈1 means the reconstruction is within the band error.  H&K is the reference.
- **fwd resid** — mean six-band `|Δlog I|` between the reconstruction and the
  observation.
- **wiggle** — temperature-axis roughness `sqrt(Σ (2nd-diff log10 DEM)²)`; lower =
  smoother.
- **corr(M, H&K)** — correlation between the ManiDEM and H&K event-mean DEMs.

## Reproducing

```bash
# from the github/ directory
python eval_solardb_combined.py \
    --event /path/to/solarDB/AR12192/2014_10_24_2107 \
    --event-label AR12192_2014_10_24_2107 \
    --device cuda:0 --outdir case
```

## AR12192 (2014-10-24 21:07 UT)

![AR12192 combined](solardb_AR12192_2014_10_24_2107_combined.png)

![AR12192 demcurve](solardb_AR12192_2014_10_24_2107_demcurve.png)

| Tpeak (logT) M / H&K | EM (1e28) M / H&K | χ² (10%) M / H&K | fwd resid M / H&K | wiggle M / H&K | corr(M,H&K) |
|---|---|---|---|---|---|
| 6.80 / 6.30 | 6.90 / 5.34 | 3.57 / 1.81 | 0.047 / 0.043 | 0.64 / 0.86 | 0.895 |

---

## AR11877 (2013-10-24 00:21 UT)

![AR11877 combined](solardb_AR11877_2013_10_24_0021_combined.png)

![AR11877 demcurve](solardb_AR11877_2013_10_24_0021_demcurve.png)

| Tpeak (logT) M / H&K | EM (1e28) M / H&K | χ² (10%) M / H&K | fwd resid M / H&K | wiggle M / H&K | corr(M,H&K) |
|---|---|---|---|---|---|
| 6.30 / 6.30 | 3.32 / 2.46 | 1.10 / 1.27 | 0.032 / 0.036 | 0.32 / 0.53 | 0.987 |

---

## AR11283 (2011-09-06 22:12 UT)

![AR11283 combined](solardb_AR11283_2011_09_06_2212_combined.png)

![AR11283 demcurve](solardb_AR11283_2011_09_06_2212_demcurve.png)

| Tpeak (logT) M / H&K | EM (1e28) M / H&K | χ² (10%) M / H&K | fwd resid M / H&K | wiggle M / H&K | corr(M,H&K) |
|---|---|---|---|---|---|
| 6.40 / 6.40 | 5.78 / 3.98 | 2.90 / 3.81 | 0.063 / 0.060 | 0.49 / 0.88 | 0.975 |

---

## AR11302 (2011-09-25 04:31 UT)

![AR11302 combined](solardb_AR11302_combined.png)

---

## AR11429 (2012-03-07 00:02 UT)

![AR11429 combined](solardb_AR11429_2012_03_07_0002_combined.png)

![AR11429 demcurve](solardb_AR11429_2012_03_07_0002_demcurve.png)

| Tpeak (logT) M / H&K | EM (1e28) M / H&K | χ² (10%) M / H&K | fwd resid M / H&K | wiggle M / H&K | corr(M,H&K) |
|---|---|---|---|---|---|
| 6.80 / 7.00 | 117 / 26.0 | 17.7 / 32.4 | 0.096 / 0.370 | 0.31 / 2.02 | 0.710 |

---

## AR11515 (2012-07-04 09:47 UT)

![AR11515 combined](solardb_AR11515_2012_07_04_0947_combined.png)

![AR11515 demcurve](solardb_AR11515_2012_07_04_0947_demcurve.png)

| Tpeak (logT) M / H&K | EM (1e28) M / H&K | χ² (10%) M / H&K | fwd resid M / H&K | wiggle M / H&K | corr(M,H&K) |
|---|---|---|---|---|---|
| 6.60 / 7.00 | 41.3 / 9.52 | 107 / 38.1 | 0.178 / 0.433 | 0.20 / 38.1 | 0.542 |
