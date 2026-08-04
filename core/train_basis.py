"""Training entry point for the locked DEM-basis framework (variant C).

Fine-tunes ``BasisMLP`` (MLP + 6 basis coeff + 21 residual + residual
iteration) on QUIET-SUN data, using the fixed DEM ``Basis`` / ``mean``
produced by ``gen_dem_basis.py``.

The network is unrolled ``n_iter`` steps with weight sharing; the new loss
(``basis_iter_loss``) sums the reconstruction error over all steps and feeds
back the observation-space residual (X - reconstruction) into the next step.

Usage:
  # 1) generate the basis once
  python gen_dem_basis.py --n-synth 2000 --k 6

  # 2) train
  python train_basis.py --epochs 20 --n-iter 3 --device cuda:1
"""
import os
import sys
import json
import argparse
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, ConcatDataset

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'dem_net'))

import config
from physics import CHIANTIForward, load_or_build_response
# flattened layout: data.py is a sibling module (not dem_net.data)
try:
    from data import discover_events, SolarDBDEMDataset
except Exception:  # allow import even if only SyntheticHotDataset is needed
    discover_events = SolarDBDEMDataset = None
# The legacy k6 PixelMLP trainer (train_basis.main) and its helpers live in the
# original repository and depend on the OLD linear-basis framework
# (train_qs -> dem_net/model.py, gen_dem_basis).  Those symbols are NOT used by
# the self-contained SyntheticHotDataset below, so they are guarded here to keep
# this module importable as part of the BasisDEM_core snapshot.
try:
    from train_qs import find_frames, compute_qs_stats, QSDataset
    from gen_dem_basis import basis_iter_loss, PixelMLPConfig
    CFG = PixelMLPConfig()
except Exception:  # legacy deps absent in the core snapshot
    find_frames = compute_qs_stats = QSDataset = None
    basis_iter_loss = PixelMLPConfig = None
    CFG = None

QS_ROOT = '/home/zth24029/project/data/classified_aia_bands_fits'
BANDS = ['0094', '0131', '0171', '0193', '0211', '0335']

# Default configuration -- the single source of truth.  CLI flags below
# override individual fields; anything not exposed on the CLI falls back to
# PixelMLPConfig's defaults.  (Guarded: the legacy PixelMLPConfig import can
# fail in the BasisDEM_core snapshot; only train_basis.main() needs it, not the
# SyntheticHotDataset import used by train_ae_basis_diverse.py.)
CFG = PixelMLPConfig() if PixelMLPConfig is not None else None


class SyntheticHotDataset(Dataset):
    """Synthetic active-region / flare DEM patches for full-temperature coverage.

    Every pixel gets a DEM built as a sum of up to two logT Gaussians: a cool
    quiet-sun component (always present) plus, with probability ``hot_frac``, a
    hot coronal component (peak logT 6.7-7.4) standing in for AR / flare plasma.
    The DEM is forward-modelled through the CHIANTI response to AIA DN/s, noised,
    and returned in the *same* ``{x, logI, mask}`` format as ``QSDataset`` so the
    two can be concatenated.  This keeps the physics-reconstruction loss (no true
    DEM required) while forcing the model to learn the hot end of the grid that
    pure QS training never sees.
    """

    def __init__(self, R, dT, bmean, bstd, n_samples, ps=64, hot_frac=0.5,
                 noise=0.05, seed=0, a2_range=(20.0, 22.5)):
        self.R = np.asarray(R, float)          # (6, 21)
        self.dT = np.asarray(dT, float)         # (21,)
        self.bmean = np.asarray(bmean, float)   # (6,)
        self.bstd = np.asarray(bstd, float)     # (6,)
        self.n = int(n_samples)
        self.ps = ps
        self.hot_frac = hot_frac
        self.noise = noise
        self.a2_range = a2_range
        self.logT = config.logT_grid()
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return self.n

    def _sample(self):
        ps, npx = self.ps, self.ps * self.ps
        lt = self.logT
        # ---- cool / quiet component (always) ----
        mu1 = self.rng.uniform(5.9, 6.3, npx)
        s1 = self.rng.uniform(0.10, 0.25, npx)
        A1 = 10 ** self.rng.uniform(20.5, 21.8, npx)
        dem = A1[:, None] * np.exp(-((lt[None, :] - mu1[:, None]) ** 2)
                                   / (2 * s1[:, None] ** 2))
        # ---- hot component (AR / flare), only on a fraction of pixels ----
        hot = self.rng.random(npx) < self.hot_frac
        mu2 = self.rng.uniform(6.7, 7.4, npx)
        s2 = self.rng.uniform(0.10, 0.25, npx)
        A2 = 10 ** self.rng.uniform(*self.a2_range, npx)
        dem = dem + (hot * A2)[:, None] * np.exp(
            -((lt[None, :] - mu2[:, None]) ** 2) / (2 * s2[:, None] ** 2))
        # ---- forward to AIA DN/s + photon-like noise ----
        I = (dem * self.dT[None, :]) @ self.R           # (npx, 6)
        I = I * (1.0 + self.noise * self.rng.normal(size=I.shape))
        I = np.clip(I, 1e-3, None)
        logI = np.log10(I).reshape(ps, ps, 6).transpose(2, 0, 1).astype(np.float32)
        x = ((logI - self.bmean[:, None, None]) / self.bstd[:, None, None]).astype(np.float32)
        mask = np.ones((ps, ps), dtype=np.float32)
        return x, logI, mask

    def __getitem__(self, i):
        x, logI, mask = self._sample()
        return {'x': torch.from_numpy(x), 'logI': torch.from_numpy(logI),
                'mask': torch.from_numpy(mask)}


class SyntheticColdARDataset(Dataset):
    """Cold-synthesis AR patches that TEACH THE CORRECT cool-end shape.

    Motivated by the vertical-uncertainty finding that the hot-synthesis
    training (``SyntheticHotDataset``) over-predicts the AR cool bins
    (logT~5.6-5.85): its always-on cool component peaks at mu1 in [5.9, 6.3]
    with amplitude A1 up to 1e21.8 (~6e21), so the network learns a ~2e21 cool
    pedestal instead of the true CHIANTI-AR rising tail (4e20 @5.55 ->
    3.85e21 @6.05).

    This class is the cold analogue: the cool component is shifted DOWN and
    made weaker (mu1 in [5.65, 6.05], A1 in 10^[19.5, 21.0]) so it reaches
    logT 5.55 with the right low amplitude, while an OPTIONAL hot bump (with
    the same a2_range ceiling) preserves hot-end coverage.  Mixing this into
    Stage-2 training should pull the cool pedestal down toward truth without
    losing the 1e24 hot reach.
    """

    def __init__(self, R, dT, bmean, bstd, n_samples, ps=64, hot_frac=0.5,
                 noise=0.05, seed=0, a2_range=(20.0, 24.0),
                 cool_mu=(5.65, 6.05), cool_A=(19.5, 21.0)):
        self.R = np.asarray(R, float)          # (6, 21)
        self.dT = np.asarray(dT, float)         # (21,)
        self.bmean = np.asarray(bmean, float)   # (6,)
        self.bstd = np.asarray(bstd, float)     # (6,)
        self.n = int(n_samples)
        self.ps = ps
        self.hot_frac = hot_frac
        self.noise = noise
        self.a2_range = a2_range
        self.cool_mu = cool_mu
        self.cool_A = cool_A
        self.logT = config.logT_grid()
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return self.n

    def _sample(self):
        ps, npx = self.ps, self.ps * self.ps
        lt = self.logT
        # ---- cool / active-region component (correct, LOW, extended) ----
        mu1 = self.rng.uniform(*self.cool_mu, npx)
        s1 = self.rng.uniform(0.10, 0.22, npx)
        A1 = 10 ** self.rng.uniform(*self.cool_A, npx)
        dem = A1[:, None] * np.exp(-((lt[None, :] - mu1[:, None]) ** 2)
                                   / (2 * s1[:, None] ** 2))
        # ---- hot component (AR / flare), optional, keeps hot coverage ----
        hot = self.rng.random(npx) < self.hot_frac
        mu2 = self.rng.uniform(6.7, 7.4, npx)
        s2 = self.rng.uniform(0.10, 0.25, npx)
        A2 = 10 ** self.rng.uniform(*self.a2_range, npx)
        dem = dem + (hot * A2)[:, None] * np.exp(
            -((lt[None, :] - mu2[:, None]) ** 2) / (2 * s2[:, None] ** 2))
        # ---- forward to AIA DN/s + photon-like noise ----
        I = (dem * self.dT[None, :]) @ self.R           # (npx, 6)
        I = I * (1.0 + self.noise * self.rng.normal(size=I.shape))
        I = np.clip(I, 1e-3, None)
        logI = np.log10(I).reshape(ps, ps, 6).transpose(2, 0, 1).astype(np.float32)
        x = ((logI - self.bmean[:, None, None]) / self.bstd[:, None, None]).astype(np.float32)
        mask = np.ones((ps, ps), dtype=np.float32)
        return x, logI, mask

    def __getitem__(self, i):
        x, logI, mask = self._sample()
        return {'x': torch.from_numpy(x), 'logI': torch.from_numpy(logI),
                'mask': torch.from_numpy(mask)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--epochs', type=int, default=CFG.epochs)
    ap.add_argument('--n-iter', type=int, default=CFG.n_iter,
                    help='residual-iteration unroll steps (weight-shared)')
    ap.add_argument('--patches-per-frame', type=int, default=CFG.patches_per_frame)
    ap.add_argument('--limit', type=int, default=None)
    ap.add_argument('--batch-size', type=int, default=CFG.batch_size)
    ap.add_argument('--lr', type=float, default=CFG.lr)
    ap.add_argument('--lambda-ent', type=float, default=CFG.lambda_ent,
                    help='entropy prior (degeneracy breaker); 0 disables')
    ap.add_argument('--lambda-rtv', type=float, default=CFG.lambda_rtv,
                    help='temperature-axis roughness on the free residual r '
                         '(suppresses the in-DEM vertical wiggle)')
    ap.add_argument('--lambda-resid', type=float, default=CFG.lambda_resid,
                    help='L2 penalty on the free residual r (||r||^2); pulls r to '
                         'zero so DEM collapses to the basis span (fixes wiggle)')
    ap.add_argument('--basis', default=CFG.basis_path,
                    help='fixed DEM basis (.npz with Basis, mean)')
    ap.add_argument('--response-cache', default=CFG.response_cache)
    ap.add_argument('--stats', default=CFG.stats)
    ap.add_argument('--device', default=CFG.device)
    ap.add_argument('--num-workers', type=int, default=4)
    ap.add_argument('--warm-start', default='dem_net/checkpoints/best_pixelmlp.pt',
                    help='optional BasisMLP checkpoint to warm-start from '
                         '(defaults to the QS-trained model)')
    ap.add_argument('--tag', default=CFG.tag, help='suffix for checkpoint names')
    ap.add_argument('--out-dir', default=CFG.out_dir, help='checkpoint dir')
    ap.add_argument('--mix-hot', type=float, default=CFG.mix_hot,
                    help='synthetic hot patches as a fraction of QS patches; '
                         '0 = QS-only, 0.5 = 50%% extra hot patches (full active-state)')
    ap.add_argument('--hot-frac', type=float, default=CFG.hot_frac,
                    help='per-pixel probability of a hot (AR/flare) component')
    ap.add_argument('--hot-noise', type=float, default=CFG.hot_noise,
                    help='relative photon-noise level on synthetic AIA')
    ap.add_argument('--solardb-root', default=None,
                    help='if set, also train on real AR cutouts from NJIT SolarDB '
                         '(CEA; ~364 km/px, comparable to AIA native ~435 km/px). '
                         'They are standardized with the SAME stats as QS so AR '
                         'pixels land in the synthetic-hot input regime.')
    ap.add_argument('--solardb-limit', type=int, default=None,
                    help='use only the first N SolarDB events')
    ap.add_argument('--solardb-repeat', type=int, default=8,
                    help='repeat the SolarDB dataset this many times to balance '
                         'its frame count against the QS patch count')
    ap.add_argument('--solardb-patch-size', type=int, default=64)
    args = ap.parse_args()

    cfg = PixelMLPConfig(
        epochs=args.epochs, n_iter=args.n_iter,
        patches_per_frame=args.patches_per_frame, batch_size=args.batch_size,
        lr=args.lr, lambda_ent=args.lambda_ent,
        lambda_rtv=args.lambda_rtv, lambda_resid=args.lambda_resid,
        basis_path=args.basis, response_cache=args.response_cache,
        stats=args.stats, device=args.device, warm_start=args.warm_start,
        tag=args.tag, out_dir=args.out_dir,
        mix_hot=args.mix_hot, hot_frac=args.hot_frac, hot_noise=args.hot_noise,
    )

    # ---- basis + stats ----
    b = np.load(cfg.basis_path)
    Basis_np, mean_np = b['Basis'], b['mean']
    assert Basis_np.shape[1] == len(config.logT_grid()), \
        f"Basis has {Basis_np.shape[1]} logT bins but config wants " \
        f"{len(config.logT_grid())}"
    k = Basis_np.shape[0]
    cfg.out_ch = Basis_np.shape[0] + len(config.logT_grid())   # K-flexible: model
    #   output channels = n_basis (K) + n_temperature_bins (21)
    print(f"[basis] loaded {cfg.basis_path}: Basis={Basis_np.shape} mean={mean_np.shape}")
    print(f"[basis] model out_ch set to {cfg.out_ch} (K={k})")

    stats = json.load(open(cfg.stats)) if os.path.exists(cfg.stats) else None
    sets, ts_list = find_frames()
    print(f"[qs] {len(ts_list)} common frames")
    stats = compute_qs_stats(sets, ts_list, cfg.stats)
    bmean = np.array(stats['band_mean'], dtype=np.float32)   # (6,)
    bstd = np.array(stats['band_std'], dtype=np.float32)

    # ---- physics response (needed before the dataset block for hot aug) ----
    R = load_or_build_response(cfg.response_cache, toy=False)

    ds = QSDataset(sets, ts_list, stats, ps=64,
                   patches_per_frame=cfg.patches_per_frame, limit=args.limit)
    print(f"[qs] dataset patches={len(ds)}")

    # ---- optional synthetic hot (AR/flare) augmentation for full active-state ----
    dT = config.dT_grid()
    train_src = [ds]
    if cfg.mix_hot and cfg.mix_hot > 0:
        hot_n = int(len(ds) * cfg.mix_hot)
        hot_ds = SyntheticHotDataset(
            R if isinstance(R, np.ndarray) else R.cpu().numpy(),
            dT, bmean, bstd, hot_n, ps=64,
            hot_frac=cfg.hot_frac, noise=cfg.hot_noise, seed=1234)
        train_src.append(hot_ds)
        print(f"[mix] +{hot_n} synthetic hot patches "
              f"(hot_frac={cfg.hot_frac}, noise={cfg.hot_noise})")
    # ---- optional real AR data from SolarDB (NJIT flare cutouts) ----
    if args.solardb_root:
        sev = discover_events(args.solardb_root)
        if args.solardb_limit:
            sev = sev[:args.solardb_limit]
        sol_ds = SolarDBDEMDataset(
            sev, mode='cnn', stats_path=cfg.stats,
            patch_size=args.solardb_patch_size)
        print(f"[solardb] {len(sev)} events -> {len(sol_ds)} frame-patches "
              f"(standardized by {cfg.stats})")
        train_src.append(sol_ds)
        for _ in range(max(0, args.solardb_repeat - 1)):
            train_src.append(sol_ds)
    full_ds = ConcatDataset(train_src) if len(train_src) > 1 else ds
    print(f"[train] total patches={len(full_ds)}")
    dl = DataLoader(full_ds, batch_size=cfg.batch_size, shuffle=True,
                    num_workers=args.num_workers)

    # ---- physics forward ----
    forward = CHIANTIForward(config.logT_grid())
    forward.set_response(R)
    forward = forward.to(cfg.device)

    # ---- model ----
    model = cfg.build_model().to(cfg.device)
    if cfg.warm_start and os.path.exists(cfg.warm_start):
        sd = torch.load(cfg.warm_start, map_location=cfg.device)
        # K-flexible warm-start: copy only SHAPE-MATCHING params (the shared
        # trunk). strict=False alone does NOT skip shape-mismatched keys
        # (it only handles missing/unexpected NAMES), so we copy manually.
        # The final layer (out_ch = K+21) differs across K -> stays random.
        msd = model.state_dict()
        copied = 0
        for k, v in msd.items():
            if k in sd and tuple(v.shape) == tuple(sd[k].shape):
                v.copy_(sd[k]); copied += 1
        model.load_state_dict(msd)
        print(f"[model] warm-started from {cfg.warm_start}: "
              f"{copied}/{len(msd)} layers copied")

    # fixed tensors on device
    Basis = torch.tensor(Basis_np, dtype=torch.float32, device=cfg.device)
    mean = torch.tensor(mean_np, dtype=torch.float32, device=cfg.device)
    bmean_t = torch.tensor(bmean, dtype=torch.float32, device=cfg.device)
    bstd_t = torch.tensor(bstd, dtype=torch.float32, device=cfg.device)

    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    os.makedirs(cfg.out_dir, exist_ok=True)
    best_ckpt = cfg.checkpoint_path('best')
    last_ckpt = cfg.checkpoint_path('last')

    best = float('inf')
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        tr = tr_tv = tr_ent = tr_rtv = tr_resid = 0.0
        n = 0
        for batch in dl:
            x = batch['x'].to(cfg.device)          # (B,6,ps,ps) normalized
            logI = batch['logI'].to(cfg.device)    # (B,6,ps,ps) physical log10
            mask = batch['mask'].to(cfg.device)    # (B,ps,ps)
            loss, parts = basis_iter_loss(
                model, x, logI, forward, Basis, mean, bmean_t, bstd_t,
                n_iter=cfg.n_iter, mask=mask,
                lambda_ent=cfg.lambda_ent,
                lambda_rtv=cfg.lambda_rtv, lambda_resid=cfg.lambda_resid)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            tr += parts['recon'].item()
            tr_ent += parts['ent'].item()
            tr_rtv += parts['rtv'].item()
            tr_resid += parts['resid'].item()
            n += 1
        tr /= max(n, 1); tr_ent /= max(n, 1); tr_rtv /= max(n, 1); tr_resid /= max(n, 1)
        print(f"[epoch {epoch:3d}] recon={tr:.4f} "
              f"ent={tr_ent:.3f} rtv={tr_rtv:.4f} resid={tr_resid:.4f}")
        if tr < best:
            best = tr
            torch.save(model.state_dict(), best_ckpt)
    torch.save(model.state_dict(), last_ckpt)
    print(f"[done] best recon={best:.4f} -> {best_ckpt}")


if __name__ == '__main__':
    main()
