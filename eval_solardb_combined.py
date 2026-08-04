"""Combined 5-row SolarDB AR figure (ManiDEM vs H&K), code-level merge of
`eval_solardb_recon5.py` (reconstruction) and `eval_solardb_slices5_totalem.py`
(temperature slices).

One figure, full frame, native aspect, equal pixels (aspect='equal'):

    row 0   Observed AIA bands : 94 131 171 193 211 335
    row 1   ManiDEM reconstruction (forward R@DEM) of the 6 bands
    row 2   H&K (dn2dem_pos) reconstruction of the 6 bands
    row 3   ManiDEM : Total EM + EM(T) temperature slices
    row 4   H&K (12) : Total EM + EM(T) temperature slices

No residual panels, no colour bars.  Each slice row has a leading "Total EM"
column (= integral of DEM over T, sum_b DEM(T_b)*dT_b) in column 0, then the
requested logT slices in columns 1..N (default 5.7,6.1,6.5,6.9,7.1 -> 5 slices).

The MAIN 5x6 figure shows the WHOLE AR frame (observed / ManiDEM / H&K
reconstructions + Total EM + temperature slices), unchanged.  The connected
bright region (94-A threshold + connected component of the hottest pixel,
aligned with eval_solardb_recon5.py) is drawn as a GREEN CONTOUR on the
observed 94-A panel only.  A separate 1-D DEM curve is produced from that
masked region: every masked pixel is drawn faint and the two bold lines are
the mean over all masked pixels (ManiDEM vs H&K).  Use --full to drop the mask.

Usage:
  python 复核/core/code/eval_solardb_combined.py \
      --event /mnt/zth24029/DataHDD/Hi-C/solarDB/AR11302/2011_09_25_0431 \
      --event-label AR11302 --device cpu --outdir 复核/core
"""
import os
import sys
import json
import argparse
import multiprocessing as mp
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import sunpy.map  # noqa: F401  (registers official sdoaia* colormaps)

_ROOT = os.path.dirname(os.path.abspath(__file__))
for _p in (_ROOT, os.path.join(_ROOT, 'core')):
    if _p not in sys.path:
        sys.path.insert(0, _p)      # github/ (helpers, H&K chain) + github/core/ (training)

import config
from gen_dem_ae import AEBasisConfig, load_frozen_decoder
from model_ae import PixelLatentMLP
from eval_ae_basis import invert_latentmlp
from dn2dem_pos import dn2dem_pos
from eval_solardb_ae import load_solardb_stack, BANDS

CFG = AEBasisConfig()

matplotlib.rcParams.update({
    'font.size': 18, 'axes.labelsize': 22,
    'xtick.labelsize': 13, 'ytick.labelsize': 13,
    'axes.linewidth': 1.2,
})


def _nearest_bin(lt, logT):
    return int(round((lt - logT[0]) / (logT[1] - logT[0])))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt',
                    default=os.path.join(_ROOT, 'checkpoints', 'best_latentmlp.pt'),
                    help='Stage-2 PixelLatentMLP checkpoint (default: canonical model)')
    ap.add_argument('--decoder',
                    default=os.path.join(_ROOT, 'basis', 'dem_decoder_n16_w0.45.pt'),
                    help='frozen RBF decoder (default: canonical N16 W0.45)')
    ap.add_argument('--response-cache',
                    default=os.path.join(_ROOT, 'response_cache', 'R_chianti_6b.npz'))
    ap.add_argument('--stats',
                    default=os.path.join(_ROOT, 'stats_qs.json'))
    ap.add_argument('--event', required=True,
                    help='path to a SolarDB AR event directory, e.g. '
                         '<solarDB>/AR11302/2011_09_25_0431 (must contain '
                         'cea/aia.euv/12m/<band>/fits/*.fits)')
    ap.add_argument('--event-label', default=None)
    ap.add_argument('--frame-idx', type=int, default=None)
    ap.add_argument('--select', default='median',
                    choices=['median', 'hottest', 'quiet'])
    ap.add_argument('--full', action='store_true',
                    help='use the WHOLE AR frame (no bright-region mask).  '
                         'Default: connected bright-region mask -- only the '
                         'masked region is inverted for DEM, everything else '
                         'stays blank.')
    ap.add_argument('--bright-frac', type=float, default=0.12,
                    help='connected bright-region mode.  Threshold the 94-A image '
                         'at BRIGHT_FRAC * (hottest pixel), keep the connected '
                         'component containing that pixel, and compute the DEM '
                         'curve over THAT irregular mask.  Smaller frac -> lower '
                         'threshold -> more area.  Ignored if --full.')
    ap.add_argument('--mask-dilate', type=int, default=1,
                    help='dilate the connected bright mask by N pixels before '
                         'computing the DEM / drawing the outline.  0 = no '
                         'dilation.  Ignored if --full.')
    ap.add_argument('--n-iter', type=int, default=CFG.n_iter)
    ap.add_argument('--slice-logts', default='5.7,6.1,6.5,6.9,7.1',
                    help='comma-separated logT values for the temperature slices '
                         '(default 5.7,6.1,6.5,6.9,7.1 -> 5 slices)')
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--outdir', default='newBas')
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    device = args.device
    logT = config.logT_grid()
    dT = config.dT_grid().astype(np.float64)
    DLOGT = float(logT[1] - logT[0])
    R = np.load(args.response_cache)['R'].astype(float)

    # ---- model + frozen decoder ----
    decoder, meta = load_frozen_decoder(args.decoder, device=device)
    latent = meta['latent']
    stats = json.load(open(args.stats))
    bmean = torch.tensor(np.array(stats['band_mean'], np.float32), device=device)
    bstd = torch.tensor(np.array(stats['band_std'], np.float32), device=device)

    from physics import CHIANTIForward, load_or_build_response
    forward = CHIANTIForward(config.logT_grid())
    forward.set_response(load_or_build_response(args.response_cache, toy=False))
    forward = forward.to(device)

    model = PixelLatentMLP(in_ch=CFG.in_ch, hidden=CFG.hidden, latent=latent).to(device)
    model.load_state_dict(torch.load(args.ckpt, map_location=device))
    model.eval()

    # ---- load one AR frame ----
    stack, fidx, date_obs = load_solardb_stack(
        args.event, args.frame_idx, select=args.select)
    H, W = stack.shape[1], stack.shape[2]
    logI = np.log10(stack)
    bmean_np = bmean.cpu().numpy(); bstd_np = bstd.cpu().numpy()

    # =====================================================================
    # connected bright-region MASK (aligned with eval_solardb_recon5.py).
    # It is used ONLY as a green contour overlay on the observed 94-A panel
    # of the MAIN figure, and to define the region over which the 1-D DEM
    # curve is plotted.  The main figure itself (reconstructions + slices)
    # is computed for the WHOLE AR frame, unchanged.
    # =====================================================================
    i94 = BANDS.index('94')
    core = np.unravel_index(np.argmax(stack[i94]), stack[i94].shape)
    if args.full:
        mask_full = np.ones((H, W), dtype=bool)
    else:
        from scipy import ndimage
        i94_img = stack[i94]
        thr = args.bright_frac * i94_img[core]
        bin_img = i94_img >= thr
        labels, _ = ndimage.label(bin_img)
        lab_core = labels[core]
        mask_full = (labels == lab_core) if lab_core != 0 else bin_img
        if args.mask_dilate and args.mask_dilate > 0:
            mask_full = ndimage.binary_dilation(
                mask_full, iterations=args.mask_dilate)
        mask_full = ndimage.binary_fill_holes(mask_full)  # one closed blob
    n_reg = int(mask_full.sum())
    ev = args.event_label or os.path.basename(args.event.rstrip('/'))

    # ---- full-frame inversions (main figure = whole AR frame) ----
    xnorm = ((logI - bmean_np[:, None, None]) / bstd_np[:, None, None]).astype(np.float32)
    dem = invert_latentmlp(model, decoder, xnorm, forward, bmean, bstd,
                           args.n_iter, device)                    # (21,H,W)
    I_ae = np.einsum('ki,khw->ihw', R, dem * dT[:, None, None])    # (6,H,W) ManiDEM DN

    temps_trad = 10.0 ** (logT[0] - DLOGT / 2.0
                          + np.arange(len(logT) + 1) * DLOGT)
    dn2d = np.transpose(stack, (1, 2, 0))            # (H, W, 6)
    edn2d = 0.1 * dn2d + 1e-3
    nw = min(8, max(1, mp.cpu_count() // 2))
    dem_trad_pix, _, _, _, dn_reg = dn2dem_pos(
        dn2d, edn2d, R, logT, temps_trad,
        reg_tweak=1.0, max_iter=10, rgt_fact=1.5, warn=False, max_workers=nw)
    dem_hk = np.transpose(dem_trad_pix, (2, 0, 1))   # (21, H, W)
    I_hk = np.transpose(np.clip(dn_reg, 0, None), (2, 0, 1))  # (6,H,W) H&K DN

    # =====================================================================
    # requested slice bins (nearest grid point)
    # =====================================================================
    req = [float(x) for x in args.slice_logts.split(',') if x.strip()]
    slice_lt = [min(max(lt, logT[0]), logT[-1]) for lt in req]
    slice_bins = [_nearest_bin(lt, logT) for lt in slice_lt]
    nslice = len(slice_bins)

    # =====================================================================
    # colour scales -- computed from the FULL frame (main figure = full AR)
    # =====================================================================
    # per-band observed stretch (full frame, for row-0 context)
    band_disp = {}
    for b in BANDS:
        bi = BANDS.index(b)
        d = np.log10(np.clip(stack[bi], 1e-3, None))
        band_disp[b] = (d, np.percentile(d, 1), np.percentile(d, 99.5))
    # global log EM scale from the full frame
    all_slice = np.concatenate(
        [dem[b].ravel() for b in slice_bins]
        + [dem_hk[b].ravel() for b in slice_bins])
    s_floor = max(1e-6, 1e-3 * all_slice.max())
    s_vmax = np.log10(max(np.percentile(all_slice, 99.9), s_floor * 1.1))
    s_vmin = np.log10(s_floor)

    # Total EM = integral of DEM over T (full frame)
    total_ae = np.tensordot(dem, dT, axes=([0], [0]))      # (H, W)
    total_hk = np.tensordot(dem_hk, dT, axes=([0], [0]))   # (H, W)
    all_total = np.concatenate([total_ae.ravel(), total_hk.ravel()])
    t_floor = max(1e-6, 1e-3 * all_total.max())
    t_vmax = np.log10(max(np.percentile(all_total, 99.9), t_floor * 1.1))
    t_vmin = np.log10(t_floor)

    # =====================================================================
    # build figure: 5 rows x 6 cols (FULL AR frame).
    #   rows 0-2 : 6 band panels each (observed / ManiDEM / H&K)
    #   rows 3-4 : 5 temperature-slice panels (ManiDEM / H&K); col 5 empty
    #   the connected bright-region mask is drawn as a green contour on the
    #   observed 94-A panel (row 0, col 0) only.
    # =====================================================================
    base_h = 2.4
    cell_w = base_h * (W / H)
    fig_w = 6 * cell_w + 0.3
    fig_h = 5 * base_h + 0.9
    fig, ax = plt.subplots(5, 6, figsize=(fig_w, fig_h), squeeze=False)
    fig.subplots_adjust(left=0.05, right=0.99, top=0.95, bottom=0.02,
                        wspace=0.06, hspace=0.10)

    row_labels = ['Observed', 'ManiDEM', 'H&K',
                  'ManiDEM', 'H&K']
    for r in range(5):
        ax[r, 0].set_ylabel(row_labels[r], fontsize=20, fontweight='bold')

    # ---- rows 0-2 : band observations + reconstructions ----
    for c, b in enumerate(BANDS):
        bi = BANDS.index(b)
        d_obs, vmin, vmax = band_disp[b]
        ax[0, c].imshow(d_obs, cmap=f'sdoaia{b}', vmin=vmin, vmax=vmax,
                        aspect='equal')
        # band label in the top-left corner of the first-row panel
        ax[0, c].text(0.03, 0.97, f'{b} \u00c5', transform=ax[0, c].transAxes,
                      fontsize=20, fontweight='bold', color='white',
                      ha='left', va='top',
                      bbox=dict(boxstyle='round,pad=0.2', fc='black',
                                ec='none', alpha=0.45))
        # ManiDEM recon (full frame)
        ax[1, c].imshow(np.log10(np.clip(I_ae[bi], 1e-3, None)),
                        cmap=f'sdoaia{b}', vmin=vmin, vmax=vmax, aspect='equal')
        # H&K recon (full frame)
        ax[2, c].imshow(np.log10(np.clip(I_hk[bi], 1e-3, None)),
                        cmap=f'sdoaia{b}', vmin=vmin, vmax=vmax, aspect='equal')
        for r in range(3):
            ax[r, c].set_xticks([]); ax[r, c].set_yticks([])
    # green contour of the connected bright-region mask on the observed 94-A panel
    if not args.full:
        ax[0, 0].contour(mask_full.astype(float), levels=[0.5],
                         colors='green', linewidths=1.6)

    # ---- rows 3-4 : Total EM (col 0) + temperature slices (cols 1-5) ----
    for r in range(2):
        total_map = total_ae if r == 0 else total_hk
        dem_r = dem if r == 0 else dem_hk
        # Total EM in col 0
        ax[3 + r, 0].imshow(np.log10(np.clip(total_map, t_floor, None)),
                            cmap='plasma', vmin=t_vmin, vmax=t_vmax,
                            aspect='equal')
        ax[3 + r, 0].set_xticks([]); ax[3 + r, 0].set_yticks([])
        if r == 0:
            ax[3 + r, 0].set_title('Total EM', fontsize=16,
                                    fontweight='bold', pad=5)
        # temperature slices in cols 1..nslice (no "MK" suffix)
        for i, bidx in enumerate(slice_bins):
            d = np.log10(np.clip(dem_r[bidx], s_floor, None))
            ax[3 + r, 1 + i].imshow(d, cmap='viridis', vmin=s_vmin,
                                    vmax=s_vmax, aspect='equal')
            ax[3 + r, 1 + i].set_xticks([]); ax[3 + r, 1 + i].set_yticks([])
            if r == 0:
                ax[3 + r, 1 + i].set_title(
                    f'logT = {slice_lt[i]:.1f}',
                    fontsize=16, fontweight='bold', pad=5)

    out = os.path.join(args.outdir, f'solardb_{ev}_combined.png')
    fig.savefig(out, dpi=140); plt.close(fig)
    print(f'[fig] saved {out}  ({fig_w:.1f}x{fig_h:.1f} in, frame {W}x{H}, '
          f'5 rows x 6 cols, {nslice} slices @ {slice_lt}, '
          f'date {date_obs}, frame {fidx}, mask {n_reg} px)')

    # =====================================================================
    # 1-D DEM curve over the masked region: every pixel inside the mask is
    # drawn as a faint line (ManiDEM in blue, H&K in orange); the two bold
    # solid/dashed lines are the MEAN over all masked pixels (event-level DEM).
    # =====================================================================
    dem_m = dem.reshape(21, -1)[:, mask_full.ravel()]        # (21, n_reg) ManiDEM
    dem_hk_m = dem_hk.reshape(21, -1)[:, mask_full.ravel()]  # (21, n_reg) H&K
    dem_ae_mean = dem_m.mean(axis=1)         # mean over all masked pixels
    dem_hk_mean = dem_hk_m.mean(axis=1)
    em_floor = max(1e14, 0.05 * max(dem_ae_mean.max(), dem_hk_mean.max()))
    em_ceil = 5.0 * max(dem_ae_mean.max(), dem_hk_mean.max())
    figC, axC = plt.subplots(1, 1, figsize=(6.2, 4.2))
    # spread of all masked pixels: filled band = min..max across pixels (range),
    # then a single MEAN line on top.
    for dem_arr, mean_arr, col, lab in [
            (dem_m, dem_ae_mean, 'C0', 'ManiDEM'),
            (dem_hk_m, dem_hk_mean, 'C1', 'H&K')]:
        lo = dem_arr.min(axis=1); hi = dem_arr.max(axis=1)
        axC.fill_between(logT, lo, hi, color=col, alpha=0.18, lw=0, zorder=1)
        axC.plot(logT, mean_arr, color=col, lw=2.4, zorder=5,
                 label=f'{lab} (mean)')
    axC.set_yscale('log')
    axC.set_ylim(bottom=em_floor, top=em_ceil)
    axC.set_xlabel('log T  [K]', fontsize=13)
    axC.set_ylabel(r'EM(T)  [cm$^{-5}$ K$^{-1}$]', fontsize=13)
    axC.tick_params(labelsize=11)
    axC.legend(fontsize=10, frameon=False, loc='upper left')
    outC = os.path.join(args.outdir, f'solardb_{ev}_demcurve.png')
    figC.savefig(outC, dpi=140, bbox_inches='tight'); plt.close(figC)
    pk_ae_ms = logT[np.argmax(dem_ae_mean)]; pk_hk_ms = logT[np.argmax(dem_hk_mean)]
    print(f'[fig] saved {outC}  (1-D DEM curve, all {n_reg} mask pixels faint + '
          f'mean solid)')
    print(f'[mean-spec DEM] ManiDEM peak logT={pk_ae_ms:.2f} '
          f'(EM={dem_ae_mean.max():.2e})  H&K(12) peak logT={pk_hk_ms:.2f} '
          f'(EM={dem_hk_mean.max():.2e})  dlogT={abs(pk_ae_ms-pk_hk_ms):.2f}')

    # ---- event-level diagnostics over the MASKED region (table row) ----
    def _roughness(dem21):
        ld = np.log10(np.clip(dem21, 1e-6, None))
        d2 = ld[2:] - 2 * ld[1:-1] + ld[:-2]
        return float(np.sqrt(np.sum(d2 ** 2)))
    w_ae = _roughness(dem_ae_mean); w_hk = _roughness(dem_hk_mean)
    em_ae = float((dem_m * dT[:, None]).sum(0).mean().item())  # mean total EM
    em_hk = float((dem_hk_m * dT[:, None]).sum(0).mean().item())
    Iobs_m = stack.reshape(6, -1)[:, mask_full.ravel()]   # (6, n_reg)
    Iae_m = I_ae.reshape(6, -1)[:, mask_full.ravel()]
    Ihk_m = I_hk.reshape(6, -1)[:, mask_full.ravel()]
    sq_ae = ((Iae_m - Iobs_m) / (0.1 * Iobs_m + 1e-3)) ** 2
    sq_hk = ((Ihk_m - Iobs_m) / (0.1 * Iobs_m + 1e-3)) ** 2
    chi_ae = float(sq_ae.mean().item())
    chi_hk = float(sq_hk.mean().item())
    fr_ae = float(np.abs(np.log10(np.clip(Iae_m, 1e-3, None)) -
                         np.log10(np.clip(Iobs_m, 1e-3, None))).mean().item())
    fr_hk = float(np.abs(np.log10(np.clip(Ihk_m, 1e-3, None)) -
                         np.log10(np.clip(Iobs_m, 1e-3, None))).mean().item())
    corr = float(np.corrcoef(dem_ae_mean, dem_hk_mean)[0, 1].item())
    print(f'[event table] mask n={n_reg}: '
          f'Tpeak M={logT[np.argmax(dem_ae_mean)]:.2f}/HK='
          f'{logT[np.argmax(dem_hk_mean)]:.2f} '
          f'EM(1e28) M={em_ae/1e28:.2f}/HK={em_hk/1e28:.2f} '
          f'chi2 M={chi_ae:.2f}/HK={chi_hk:.2f} '
          f'fwdres M={fr_ae:.3f}/HK={fr_hk:.3f} '
          f'wiggle M={w_ae:.2f}/HK={w_hk:.2f} corr={corr:.3f}')

    # ---- chi2 recon comparison (full-frame bright pixels) ----
    bright = np.all(stack > 0.1, axis=0)
    for name, Ire in (('ManiDEM', I_ae), ('H&K', I_hk)):
        r = ((Ire - stack) / (0.1 * stack + 1e-3)) ** 2
        print(f'[chi2] {name}: mean={r[:, bright].mean():.2f} '
              f'median={np.median(r[:, bright]):.3f} '
              f'(bright px {int(bright.sum())}/{bright.size})')

    # ---- slice agreement summary (full frame) ----
    eps = 1e-12
    def _agree(a, b):
        m = a > s_floor * 2
        if m.sum() > 10:
            corr = float(np.corrcoef(a[m], b[m])[0, 1])
            md = float(np.median(np.abs(a[m] - b[m])
                                 / (0.5 * (a[m] + b[m]) + eps)))
        else:
            corr, md = float('nan'), float('nan')
        return corr, md
    for i, bidx in enumerate(slice_bins):
        c, md = _agree(dem[bidx].ravel(), dem_hk[bidx].ravel())
        print(f'[slice logT={slice_lt[i]:.1f}] spearman-corr={c:.3f} '
              f'med|M-H|/(M+H)={md:.3f}')


if __name__ == '__main__':
    main()
