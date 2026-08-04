"""Stage-2 training of the NO-AUGMENTATION (no thermal augmentation) ManiDEM
inversion network (PixelLatentMLP + frozen RBF Decoder).

This is the EXACT script that produced the manuscript's no-augmentation model
``best_latentmlp_diverse_noaug.pt``.  It is a flattened, self-contained copy of
``BasisDEM/ae_basis/train_ae_basis_diverse.py`` so it runs directly inside
``ManiDEM/ManiDEM/`` (all imports resolve to the sibling modules config.py,
physics.py, data.py, model.py, gen_dem.py, train_basis.py).

Key property of the NO-AUGMENTATION model
------------------------------------------
  * ``--mix-hot`` defaults to 0.0  -> NO synthetic hot patches (SyntheticHotDataset)
    are added to the training set.  The training data is therefore PURELY REAL
    AIA observations:
        - QS2021 quiet-Sun full disk  (classified_aia_bands_fits)
        - Mixed2024 real AR / flare  (classified_aia_fits)
        - FL2011 real flare day       (aia_synoptic_20110905)
        - SolarDB real AR cutouts      (/home/zth24029/project/BasisDEM/solardb_data)
  * The frozen RBF Decoder (basis/dem_decoder_d8r.pt) is shared with the
    thermal-augmented ("diverse") model and is NEVER re-trained here.
  * Loss = pure AIA reconstruction L1 (unroll T=3). No DEM labels are used.

Reproduce the no-augmentation checkpoint
-----------------------------------------
  python train_stage2.py --device cuda:0
which is equivalent to the run that logged
  "[data] synthetic hot=0 (NO thermal augmentation)"
and saved best recon=0.2111 -> checkpoints/best_latentmlp_diverse_noaug.pt.

If you instead want the thermal-augmented variant, pass --mix-hot 0.5 (note:
the manuscript uses the no-augmentation model, whose Stage-2 data contains no
synthetic observations).
"""
import os
import sys
import re
import json
import glob
import argparse
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, ConcatDataset

# run from this directory so sibling modules resolve
_ROOT = os.path.dirname(os.path.abspath(__file__))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import config
from physics import CHIANTIForward, load_or_build_response
from data import discover_events, SolarDBDEMDataset
from train_basis import SyntheticHotDataset
from gen_dem import latent_iter_loss, load_frozen_decoder
from model import PixelLatentMLP

# --------------------------------------------------------------------------- #
# data roots: supplied via CLI (--qs-root / --mix-root / --fl-root /
# --solardb-root) so the code is portable.  They point at the REAL AIA
# observations used for Stage-2 training:
#   QS       : quiet-Sun full disk (2021-02-18, `{band}-HR` layout)
#   MIX      : mixed AR/flare full disk (2024-05-15, `{band}-HR` layout)
#   FL       : flare day (2011-09-05, `AIA*_{band}.fits` layout)
#   SOLARDB  : real AR cutouts (NJIT SolarDB SHARP-CEA)
# --------------------------------------------------------------------------- #
BANDS = ['0094', '0131', '0171', '0193', '0211', '0335']
FIT_PAT = re.compile(r'AIA(\d{8})_(\d{4})_(\d{4})\.fits')


# --------------------------------------------------------------------------- #
# generic full-disk patch dataset (QS2021 / Mixed2024 share {b}-HR layout)
# --------------------------------------------------------------------------- #
def find_frames_root(root):
    sets, ts = {}, set()
    for b in BANDS:
        s = {}
        for p in glob.glob(os.path.join(root, f'{b}-HR', '*.fits')):
            m = re.search(r'AIA(\d{8})_(\d{4})_(\d{4})\.fits', os.path.basename(p))
            if m:
                s[m.group(1) + '_' + m.group(2)] = p
        sets[b] = s
        ts = ts | set(s.keys())
    return sets, sorted(set.intersection(*[set(v) for v in sets.values()]))


def load_stack_root(sets, ts):
    arrs = [np.clip(np.asarray(_fits(sets[b][ts]), np.float64), 1e-3, None)
            for b in BANDS]
    return np.stack(arrs, 0)


def _fits(p):
    from astropy.io import fits
    return fits.getdata(p)


class GenericDiskPatchDataset(Dataset):
    """Patches from a full-disk root with ``{b}-HR`` subdirs (QS2021 / Mixed2024)."""

    def __init__(self, root, stats, ps=64, patches_per_frame=8, limit=None,
                 seed=0, disk_frac=0.46, margin_frac=0.03):
        self.ps = ps
        self.bmean = np.array(stats['band_mean'], np.float32)
        self.bstd = np.array(stats['band_std'], np.float32)
        rng = np.random.default_rng(seed)
        sets, ts_list = find_frames_root(root)
        if limit:
            ts_list = ts_list[:limit]
        # adaptive disk geometry (sun-centred full disk)
        H = W = 1024
        probe = load_stack_root(sets, ts_list[0]) if ts_list else None
        if probe is not None:
            H, W = probe.shape[1], probe.shape[2]
        cy, cx = (H - 1) / 2, (W - 1) / 2
        yy, xx = np.ogrid[:H, :W]
        R = disk_frac * min(H, W)
        margin = max(2, int(margin_frac * min(H, W)))
        rr = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
        disk = (rr <= (R - margin)).astype(np.float32)
        try:
            from scipy.ndimage import binary_erosion
            ok_tl = binary_erosion(disk.astype(bool),
                                   structure=np.ones((ps, ps), bool))
        except Exception:
            ok_tl = disk.astype(bool).copy()
        cand = np.argwhere(ok_tl)
        self.samples = []
        for ts in ts_list:
            st = load_stack_root(sets, ts)
            logx = np.log10(st).astype(np.float32)
            x = ((logx - self.bmean[:, None, None]) / self.bstd[:, None, None]).astype(np.float32)
            valid = (np.isfinite(st).all(0) & (st > 0).all(0)).astype(np.float32)
            mask = valid * disk
            for _ in range(patches_per_frame):
                if cand.size:
                    yi, xi = cand[rng.integers(0, len(cand))]
                    y0, x0 = int(yi), int(xi)
                else:
                    y0 = rng.integers(0, max(1, H - ps + 1))
                    x0 = rng.integers(0, max(1, W - ps + 1))
                self.samples.append((x[:, y0:y0 + ps, x0:x0 + ps],
                                     logx[:, y0:y0 + ps, x0:x0 + ps],
                                     mask[y0:y0 + ps, x0:x0 + ps]))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        x, logx, mask = self.samples[i]
        return {'x': torch.from_numpy(x), 'logI': torch.from_numpy(logx),
                'mask': torch.from_numpy(mask)}


# --------------------------------------------------------------------------- #
# flat flare-day dataset (FL2011: AIA20110905_HHMM_00BB.fits)
# --------------------------------------------------------------------------- #
class FlatFlarePatchDataset(Dataset):
    def __init__(self, root, stats, ps=64, patches_per_frame=8, seed=0,
                 disk_frac=0.46, margin_frac=0.03):
        self.ps = ps
        self.bmean = np.array(stats['band_mean'], np.float32)
        self.bstd = np.array(stats['band_std'], np.float32)
        rng = np.random.default_rng(seed)
        # group files by HHMM timestamp
        by_ts = {}
        for b in BANDS:
            for p in glob.glob(os.path.join(root, f'AIA*_{b}.fits')):
                m = re.search(r'AIA\d{8}_(\d{4})_(\d{4})\.fits', os.path.basename(p))
                if not m:
                    continue
                ts, bb = m.group(1), m.group(2)
                by_ts.setdefault(ts, {})[bb] = p
        frames = [d for d in by_ts.values() if len(d) == len(BANDS)]
        self.samples = []
        for d in frames:
            arrs = [np.clip(np.asarray(_fits(d[b]), np.float64), 1e-3, None)
                    for b in BANDS]
            st = np.stack(arrs, 0)
            H, W = st.shape[1], st.shape[2]
            cy, cx = (H - 1) / 2, (W - 1) / 2
            yy, xx = np.ogrid[:H, :W]
            R = disk_frac * min(H, W)
            margin = max(2, int(margin_frac * min(H, W)))
            rr = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
            disk = (rr <= (R - margin)).astype(np.float32)
            logx = np.log10(st).astype(np.float32)
            x = ((logx - self.bmean[:, None, None]) / self.bstd[:, None, None]).astype(np.float32)
            valid = (np.isfinite(st).all(0) & (st > 0).all(0)).astype(np.float32)
            mask = valid * disk
            for _ in range(patches_per_frame):
                if H >= ps and W >= ps:
                    y0 = rng.integers(0, H - ps + 1)
                    x0 = rng.integers(0, W - ps + 1)
                    self.samples.append((x[:, y0:y0 + ps, x0:x0 + ps],
                                         logx[:, y0:y0 + ps, x0:x0 + ps],
                                         mask[y0:y0 + ps, x0:x0 + ps]))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        x, logx, mask = self.samples[i]
        return {'x': torch.from_numpy(x), 'logI': torch.from_numpy(logx),
                'mask': torch.from_numpy(mask)}


# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser()
    # ---- data roots (REQUIRED; real AIA observations are not shipped) ----
    ap.add_argument('--qs-root', required=True,
                    help='quiet-Sun full-disk root (2021-02-18, `{band}-HR` layout)')
    ap.add_argument('--mix-root', required=True,
                    help='mixed AR/flare full-disk root (2024-05-15, `{band}-HR` layout)')
    ap.add_argument('--fl-root', required=True,
                    help='flare-day root (2011-09-05, `AIA*_{band}.fits` layout)')
    ap.add_argument('--solardb-root', required=True,
                    help='NJIT SolarDB real-AR cutout root (SHARP-CEA)')
    # ---- model / normalisation ----
    ap.add_argument('--decoder', default='basis/dem_decoder_d8r.pt')
    ap.add_argument('--stats', default='stats_qs.json')
    ap.add_argument('--epochs', type=int, default=40)
    ap.add_argument('--n-iter', type=int, default=3)
    ap.add_argument('--batch-size', type=int, default=256)
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--mix-hot', type=float, default=0.0,
                    help='synthetic hot patches as a FRACTION of (QS+Mix) patches. '
                         'DEFAULT 0.0 = NO thermal augmentation (no-aug model).')
    ap.add_argument('--hot-frac', type=float, default=0.6)
    ap.add_argument('--qs-limit', type=int, default=200)
    ap.add_argument('--mix-limit', type=int, default=300)
    ap.add_argument('--solardb-repeat', type=int, default=12,
                    help='repeat the (tiny) SolarDB AR set to give real AR weight')
    ap.add_argument('--warm-start', default='checkpoints/best_latentmlp_d8r_e100.pt',
                    help='optional PixelLatentMLP warm-start; if missing, trains from '
                         'random init. The no-aug ckpt was warm-started from this e100 '
                         'checkpoint (now optional / may be absent).')
    ap.add_argument('--tag', default='diverse_noaug')
    ap.add_argument('--out-dir', default='checkpoints')
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--num-workers', type=int, default=4)
    args = ap.parse_args()

    device = args.device
    decoder, meta = load_frozen_decoder(args.decoder, device=device)
    latent = meta['latent']
    n_bins = meta['n_bins']
    assert n_bins == len(config.logT_grid())
    print(f"[decoder] latent={latent} n_bins={n_bins}")

    stats = json.load(open(args.stats))
    R = load_or_build_response('response_cache/R_chianti_6b.npz', toy=False)
    dT = config.dT_grid()

    # ---- build the DIVERSE (but NO-augmentation) training set ----
    qs_ds = GenericDiskPatchDataset(args.qs_root, stats, limit=args.qs_limit)
    mix_ds = GenericDiskPatchDataset(args.mix_root, stats, limit=args.mix_limit)
    fl_ds = FlatFlarePatchDataset(args.fl_root, stats)
    print(f"[data] QS={len(qs_ds)} Mixed2024={len(mix_ds)} FL2011={len(fl_ds)}")
    src = [qs_ds, mix_ds, fl_ds]

    if args.mix_hot > 0:
        hot_n = int(args.mix_hot * (len(qs_ds) + len(mix_ds)))
        hot_ds = SyntheticHotDataset(R if isinstance(R, np.ndarray) else R.cpu().numpy(),
                                     dT, np.array(stats['band_mean']), np.array(stats['band_std']),
                                     hot_n, ps=64, hot_frac=args.hot_frac, noise=0.05, seed=1234)
        src.append(hot_ds)
        print(f"[data] synthetic hot={hot_n} (mix_hot={args.mix_hot})")
    else:
        print("[data] synthetic hot=0 (NO thermal augmentation)")

    # REAL active regions (SolarDB SHARP-CEA cutouts); cnn mode -> x/logI/mask
    # patches compatible with the full-disk/flare datasets above.  Tiny vs QS,
    # so repeat --solardb-repeat times to give the real AR distribution weight.
    sev = discover_events(args.solardb_root)
    sol_ds = SolarDBDEMDataset(sev, mode='cnn', stats_path=args.stats, patch_size=64)
    print(f"[data] SolarDB events={len(sev)} patches(per copy)={len(sol_ds)} "
          f"repeat={args.solardb_repeat}")
    for _ in range(max(1, args.solardb_repeat)):
        src.append(sol_ds)

    full = ConcatDataset(src)
    print(f"[data] TOTAL patches={len(full)}")
    dl = DataLoader(full, batch_size=args.batch_size, shuffle=True,
                    num_workers=args.num_workers)

    forward = CHIANTIForward(config.logT_grid())
    forward.set_response(R)
    forward = forward.to(device)

    model = PixelLatentMLP(in_ch=12, hidden=128, latent=latent).to(device)
    if args.warm_start and os.path.exists(args.warm_start):
        sd = torch.load(args.warm_start, map_location=device)
        msd = model.state_dict()
        copied = 0
        for k, v in msd.items():
            if k in sd and tuple(v.shape) == tuple(sd[k].shape):
                v.copy_(sd[k]); copied += 1
        print(f"[model] warm-started from {args.warm_start}: {copied}/{len(msd)} layers")
    else:
        print(f"[model] no warm-start found ({args.warm_start}); training from random init")
    bmean_t = torch.tensor(np.array(stats['band_mean'], np.float32), device=device)
    bstd_t = torch.tensor(np.array(stats['band_std'], np.float32), device=device)

    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    os.makedirs(args.out_dir, exist_ok=True)
    tag = ('_' + args.tag) if args.tag else ''
    best_ckpt = os.path.join(args.out_dir, f'best_latentmlp{tag}.pt')
    last_ckpt = os.path.join(args.out_dir, f'last_latentmlp{tag}.pt')

    best = float('inf')
    for epoch in range(1, args.epochs + 1):
        model.train()
        tr = 0.0
        n = 0
        for batch in dl:
            x = batch['x'].to(device)
            logI = batch['logI'].to(device)
            mask = batch['mask'].to(device)
            loss, parts = latent_iter_loss(
                model, decoder, x, logI, forward, bmean_t, bstd_t,
                n_iter=args.n_iter, mask=mask)
            opt.zero_grad(); loss.backward(); opt.step()
            tr += parts['recon'].item()
            n += 1
        tr /= max(n, 1)
        print(f"[epoch {epoch:3d}] recon={tr:.4f}")
        if tr < best:
            best = tr
            torch.save(model.state_dict(), best_ckpt)
    torch.save(model.state_dict(), last_ckpt)
    print(f"[done] best recon={best:.4f} -> {best_ckpt}")


if __name__ == '__main__':
    main()
