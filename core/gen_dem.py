"""Stage 1 of the AE-basis framework: train the DEM autoencoder (VAE) and
freeze its Decoder as the fixed NON-LINEAR DEM basis.

This mirrors ``gen_dem_basis.py`` (which built a LINEAR PCA/cosine basis) but
replaces it with a smooth non-linear manifold learned by a VAE:

  * ``_ae_ensemble``     -- the DEM "textbook": a broad/hot synthetic Gaussian
    family (peak logT 5.6-7.4, incl. the AR/flare hot tail).  Width floor is
    raised to 0.15 vs the old rich=True (0.08) because a smooth MLP Decoder
    cannot reconstruct needle-sharp peaks, and we do not want the manifold
    biased toward spikes.
  * ``train_dem_vae``    -- fit ``DEMVAE`` on ``ld = log10(DEM/EM_REF)`` with
    an L1 reconstruction loss + KL(z||N(0,I)); save ONLY the frozen Decoder
    (+ latent/hidden meta) to a .pt artifact.

Also provides the inversion-time forward/loss used by Stage 2 (``train_ae_basis``
/ ``eval_ae_basis``):

  * ``iterative_latent_forward`` -- unroll the PixelLatentMLP, feeding back the
    observation-space residual; the DEM is ``Decoder(z)`` (frozen, smooth).
  * ``latent_iter_loss``         -- summed AIA recon L1 over unroll steps.

Usage (build the frozen non-linear basis):
    python ae_basis/gen_dem_ae.py --latent 8 --n-synth 20000 \
        --epochs 300 --beta 1e-3 \
        --out ae_basis/basis/dem_decoder_d8.pt
"""
import os
import sys
import argparse
from dataclasses import dataclass
from typing import Optional

import numpy as np

# Reuse the repo's shared physics/config/data by pointing at the repo root.
_ROOT = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.dirname(_ROOT)
for _p in (_REPO, os.path.join(_REPO, 'dem_net'), _ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import torch
import torch.nn as nn
import config
from model import DEMVAE, DEMDecoder, PixelLatentMLP


# --------------------------------------------------------------------------- #
# Central configuration (single source of truth, mirrors PixelMLPConfig)
# --------------------------------------------------------------------------- #
@dataclass
class AEBasisConfig:
    # ---- Stage-1 VAE / non-linear basis ----
    latent: int = 8            # latent dim d (>= 6 = #AIA bands; 8-12 recommended)
    hidden_ae: int = 64        # Encoder/Decoder hidden width
    decoder_path: str = 'ae_basis/basis/dem_decoder_d8.pt'

    # ---- Stage-2 PixelLatentMLP inversion ----
    in_ch: int = 12            # 6 normalized AIA bands + 6-band iterative residual
    hidden: int = 128          # PixelLatentMLP hidden width
    response_cache: str = 'dem_net/response_cache/R_chianti_6b.npz'
    stats: str = 'dem_net/stats_qs.json'

    # ---- training hyper-parameters ----
    epochs: int = 20
    n_iter: int = 3
    patches_per_frame: int = 12
    batch_size: int = 256
    lr: float = 1e-3
    device: str = 'cuda:1'
    warm_start: Optional[str] = None
    tag: str = ''
    out_dir: str = 'ae_basis/checkpoints'

    # ---- active-state augmentation (same knobs as train_basis) ----
    mix_hot: float = 0.0
    hot_frac: float = 0.5
    hot_noise: float = 0.05

    def build_latent_mlp(self) -> 'PixelLatentMLP':
        return PixelLatentMLP(in_ch=self.in_ch, hidden=self.hidden,
                              latent=self.latent)

    def checkpoint_name(self, which: str) -> str:
        tag = ('_' + self.tag) if self.tag else ''
        return f'{which}_latentmlp{tag}.pt'

    def checkpoint_path(self, which: str) -> str:
        return os.path.join(self.out_dir, self.checkpoint_name(which))


# --------------------------------------------------------------------------- #
# 1. DEM ensemble ("textbook" the Decoder learns) -- broad + hot, smooth peaks
# --------------------------------------------------------------------------- #
def _ae_ensemble(n, logT, rng, em_ref=1e21, sig_floor=0.15,
                 p_double=0.30, p_hot=0.30):
    """Return ld = log10(DEM/EM_REF), (n, n_bins).

    Three families so the frozen Decoder sees realistic DEM shapes AND the
    full flare-regime dynamic range up to ~1e25:

    * ``p_double`` QS-like double peaks (cool 5.8-5.95 + warm 6.05-6.35),
      amplitudes ~1e20-1e21.5.  Real QS DEMs have exactly this shape; without
      it the Decoder approximates the dip with one over-sharp single peak
      (the "roughness").
    * ``p_hot`` PURE hot-flare peaks: a single (sometimes double) Gaussian at
      mu in [6.7, 7.4] with amplitude up to 1e25.  These explicitly teach the
      Decoder to express high-EM hot peaks at logT~7.0 (previously the manifold
      saturated near 3e22 because no training sample reached that high).
    * The remaining samples are 1-3 random Gaussian components spanning
      5.6-7.4 with temperature-tied amplitudes (cool stays cool, warm modest,
      hot can be high).  Width floor 0.15 so the smooth Decoder is not asked
      to fit needle peaks.
    """
    dem = np.zeros((n, len(logT)))
    for i in range(n):
        r = rng.random()
        if r < p_double:
            # --- QS-like double peak (cool + warm) ---
            mu1 = rng.uniform(5.80, 5.95)          # cool TR/low corona
            sig1 = rng.uniform(0.10, 0.20)
            A1 = rng.uniform(20.5, 21.5)
            mu2 = rng.uniform(6.05, 6.35)          # warm corona
            sig2 = rng.uniform(0.10, 0.20)
            dA = rng.uniform(-0.3, 0.6)            # warm can dominate a bit
            A2 = A1 + dA
            d = (10 ** A1 * np.exp(-((logT - mu1) ** 2) / (2 * sig1 ** 2))
                 + 10 ** A2 * np.exp(-((logT - mu2) ** 2) / (2 * sig2 ** 2)))
        elif r < p_double + p_hot:
            # --- PURE hot flare peak(s), up to 1e25 ---
            ncomp = 1 if rng.random() < 0.7 else 2
            d = np.zeros(len(logT))
            for _ in range(ncomp):
                mu = rng.uniform(6.7, 7.4)
                sig = rng.uniform(0.10, 0.30)
                logA = rng.uniform(23.0, 25.0)     # flare-regime high EM
                d = d + 10 ** logA * np.exp(-((logT - mu) ** 2) / (2 * sig ** 2))
        else:
            # --- general 1-3 component family, amplitude tied to temperature ---
            ncomp = int(rng.integers(1, 4))
            d = np.zeros(len(logT))
            for _ in range(ncomp):
                mu = rng.uniform(5.6, 7.4)
                sig = rng.uniform(sig_floor, 0.40)
                if mu < 6.2:
                    logA = rng.uniform(20.0, 22.0)
                elif mu < 6.6:
                    logA = rng.uniform(20.5, 22.5)
                elif mu < 6.9:
                    logA = rng.uniform(21.5, 23.5)
                else:
                    logA = rng.uniform(22.5, 25.0)   # hot tail up to 1e25
                d = d + 10 ** logA * np.exp(-((logT - mu) ** 2) / (2 * sig ** 2))
        dem[i] = d
    ld = np.log10(np.clip(dem, 1e12, None) / em_ref)
    return ld


# --------------------------------------------------------------------------- #
# 2. Train the VAE, freeze + save the Decoder
# --------------------------------------------------------------------------- #
def train_dem_vae(latent=8, hidden=64, n_synth=20000, epochs=300, beta=1e-3,
                  lr=1e-3, batch_size=1024, seed=0, sig_floor=0.15,
                  n_rbf=8, rbf_width=0.28, device='cuda:1',
                  out_path='ae_basis/basis/dem_decoder_d8.pt'):
    """Fit ``DEMVAE`` on the synthetic ensemble and save the frozen Decoder.

    Loss = L1(log_dem_hat, log_dem) + beta * KL(N(mu,sigma) || N(0,I)).
    The Decoder is an RBF decoder (see ``DEMDecoder``): its output is smooth
    in logT by construction, so the frozen basis cannot wiggle.
    Saved artifact (torch): {'decoder', 'latent', 'hidden', 'n_bins', 'logT',
    'n_rbf', 'rbf_width', 'beta', 'recon_l1'} -- ``decoder`` is the
    DEMDecoder state_dict.
    """
    rng = np.random.default_rng(seed)
    logT = config.logT_grid()
    n_bins = len(logT)
    ld = _ae_ensemble(n_synth, logT, rng, em_ref=config.EM_REF,
                      sig_floor=sig_floor).astype(np.float32)
    # simple train/val split for an honest reconstruction number
    n_val = max(1, int(0.1 * len(ld)))
    perm = rng.permutation(len(ld))
    val_idx, tr_idx = perm[:n_val], perm[n_val:]
    X = torch.tensor(ld, device=device)
    Xtr, Xval = X[tr_idx], X[val_idx]
    print(f"[vae] ensemble={ld.shape} latent={latent} hidden={hidden} "
          f"beta={beta} (train={len(tr_idx)} val={len(val_idx)})")

    vae = DEMVAE(n_bins=n_bins, latent=latent, hidden=hidden,
                 n_rbf=n_rbf, rbf_width=rbf_width).to(device)
    opt = torch.optim.Adam(vae.parameters(), lr=lr)
    best = float('inf')
    best_dec = None
    for ep in range(1, epochs + 1):
        vae.train()
        idx = torch.randperm(len(Xtr), device=device)
        tot_r = tot_kl = 0.0
        nb = 0
        for s in range(0, len(Xtr), batch_size):
            xb = Xtr[idx[s:s + batch_size]]
            xr, mu, logvar = vae(xb)
            recon = (xr - xb).abs().mean()               # L1 in log-DEM space
            kl = -0.5 * torch.mean(1 + logvar - mu ** 2 - logvar.exp())
            loss = recon + beta * kl
            opt.zero_grad(); loss.backward(); opt.step()
            tot_r += recon.item(); tot_kl += kl.item(); nb += 1
        # ---- validation recon (deterministic: z = mu) ----
        vae.eval()
        with torch.no_grad():
            xr, mu, logvar = vae(Xval)
            val_r = (xr - Xval).abs().mean().item()
        if val_r < best:
            best = val_r
            best_dec = {k: v.detach().cpu().clone()
                        for k, v in vae.decoder.state_dict().items()}
        if ep % 20 == 0 or ep == 1 or ep == epochs:
            print(f"[vae ep {ep:4d}] recon={tot_r / nb:.4f} kl={tot_kl / nb:.4f} "
                  f"val_recon={val_r:.4f} (best={best:.4f})")

    os.makedirs(os.path.dirname(out_path) or '.', exist_ok=True)
    torch.save({'decoder': best_dec, 'latent': latent, 'hidden': hidden,
                'n_bins': n_bins, 'logT': logT, 'n_rbf': n_rbf,
                'rbf_width': rbf_width, 'beta': beta,
                'recon_l1': best, 'sig_floor': sig_floor}, out_path)
    print(f"[vae] saved frozen Decoder -> {out_path} "
          f"(best val recon L1 = {best:.4f})")
    return out_path


def load_frozen_decoder(path, device='cpu'):
    """Load the frozen Decoder + meta saved by ``train_dem_vae``."""
    # weights_only=False: our artifact stores numpy meta (logT) alongside the
    # decoder tensors; it is produced locally by train_dem_vae (trusted).
    ck = torch.load(path, map_location=device, weights_only=False)
    dec = DEMDecoder(n_bins=ck['n_bins'], latent=ck['latent'],
                     hidden=ck['hidden'], n_rbf=ck.get('n_rbf', 8),
                     logT=ck.get('logT'),
                     rbf_width=ck.get('rbf_width', 0.28)).to(device)
    dec.load_state_dict(ck['decoder'])
    dec.eval()
    for p in dec.parameters():
        p.requires_grad_(False)
    return dec, ck


# --------------------------------------------------------------------------- #
# 3. Inversion-time forward + loss (Stage 2), decoder is FROZEN
# --------------------------------------------------------------------------- #
def _normalize_logI(logI_phys, bmean, bstd):
    sh = [1] * logI_phys.dim(); sh[1] = -1
    return (logI_phys - bmean.reshape(sh)) / bstd.reshape(sh)


def iterative_latent_forward(model, decoder, x_norm, forward, bmean, bstd,
                             n_iter=3, return_steps=False):
    """Unroll ``PixelLatentMLP`` ``n_iter`` steps, feeding back the
    observation-space residual.  DEM = frozen ``Decoder(z)`` (smooth).

    Returns log_dem (B,n_bins,H,W), resid (B,6,H,W), [steps].
    """
    resid = torch.zeros_like(x_norm)
    steps = []
    log_dem = None
    for _ in range(n_iter):
        inp = torch.cat([x_norm, resid], dim=1)          # (B, 12, H, W)
        z = model(inp)                                   # (B, latent, H, W)
        log_dem = decoder(z)                             # (B, n_bins, H, W) frozen
        I, _ = forward(log_dem)
        logI_recon = torch.log10(I + 1e-6)
        resid = x_norm - _normalize_logI(logI_recon, bmean, bstd)
        steps.append((z, log_dem, resid))
    if return_steps:
        return log_dem, resid, steps
    return log_dem, resid


def latent_iter_loss(model, decoder, x_norm, logI_obs, forward, bmean, bstd,
                     n_iter=3, mask=None):
    """AIA recon L1 summed over unroll steps.

    No free 21-bin residual term (there is none): smoothness is structural,
    provided by the frozen Decoder.
    """
    bmean_t = bmean.view(1, 6, 1, 1)
    bstd_t = bstd.view(1, 6, 1, 1)

    def _recon_at(log_dem):
        I, _ = forward(log_dem)
        logI = torch.log10(I + 1e-6)
        recon = (logI - logI_obs).abs()
        if mask is not None:
            m = mask.float()
            if m.dim() == logI.dim() - 1:
                m = m.unsqueeze(1)
            return (recon * m).sum() / m.sum().clamp(min=1.0)
        return recon.mean()

    resid = torch.zeros_like(x_norm)
    total_recon = torch.tensor(0.0, device=x_norm.device)
    last_log_dem = None
    for _ in range(n_iter):
        inp = torch.cat([x_norm, resid], dim=1)
        z = model(inp)
        log_dem = decoder(z)
        total_recon = total_recon + _recon_at(log_dem)
        I, _ = forward(log_dem)
        logI_recon = torch.log10(I + 1e-6)
        resid = x_norm - _normalize_logI(logI_recon, bmean_t, bstd_t)
        last_log_dem = log_dem

    recon = total_recon / max(n_iter, 1)

    loss = recon
    parts = {'recon': recon.detach()}
    return loss, parts


# --------------------------------------------------------------------------- #
# 4. NAIVE baseline (no smooth prior): direct 21-bin DEM, pure AIA L1
# --------------------------------------------------------------------------- #
def naive_iter_forward(model, x_norm, forward, bmean, bstd, n_iter=3,
                       return_steps=False):
    """Unroll ``NaivePixelMLP`` ``n_iter`` steps (same residual feedback as the
    k6/d8r family).  The MLP outputs the 21-bin log_dem DIRECTLY -- no frozen
    decoder, no basis.  DEM = EM_REF * 10**log_dem (handled inside ``forward``).
    """
    resid = torch.zeros_like(x_norm)
    steps = []
    log_dem = None
    for _ in range(n_iter):
        inp = torch.cat([x_norm, resid], dim=1)          # (B, 12, H, W)
        log_dem = model(inp)                             # (B, 21, H, W)
        I, _ = forward(log_dem)
        logI_recon = torch.log10(I + 1e-6)
        resid = x_norm - _normalize_logI(logI_recon, bmean, bstd)
        steps.append((log_dem, resid))
    if return_steps:
        return log_dem, resid, steps
    return log_dem, resid


def naive_iter_loss(model, x_norm, logI_obs, forward, bmean, bstd,
                    n_iter=3, mask=None):
    """Pure AIA reconstruction L1 over the unroll steps.  This is the
    smooth-prior-free baseline.  Synonymous architecture and data as
    ``latent_iter_loss`` so the only difference is the smoothness constraint --
    isolating its effect on the real-data wiggle."""
    bmean_t = bmean.view(1, 6, 1, 1)
    bstd_t = bstd.view(1, 6, 1, 1)

    def _recon_at(log_dem):
        I, _ = forward(log_dem)
        logI = torch.log10(I + 1e-6)
        recon = (logI - logI_obs).abs()
        if mask is not None:
            m = mask.float()
            if m.dim() == logI.dim() - 1:
                m = m.unsqueeze(1)
            return (recon * m).sum() / m.sum().clamp(min=1.0)
        return recon.mean()

    resid = torch.zeros_like(x_norm)
    total_recon = torch.tensor(0.0, device=x_norm.device)
    for _ in range(n_iter):
        inp = torch.cat([x_norm, resid], dim=1)
        log_dem = model(inp)
        total_recon = total_recon + _recon_at(log_dem)
        I, _ = forward(log_dem)
        logI_recon = torch.log10(I + 1e-6)
        resid = x_norm - _normalize_logI(logI_recon, bmean_t, bstd_t)

    recon = total_recon / max(n_iter, 1)
    loss = recon
    parts = {'recon': recon.detach()}
    return loss, parts


# --------------------------------------------------------------------------- #
# CLI: train + freeze the non-linear DEM basis
# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser(
        description="Train the DEM VAE and freeze its Decoder (non-linear basis).")
    ap.add_argument('--latent', type=int, default=8, help='latent dim d (>=6)')
    ap.add_argument('--hidden', type=int, default=64, help='AE hidden width')
    ap.add_argument('--n-rbf', type=int, default=8,
                    help='#RBF bumps the Decoder predicts (smooth logT basis)')
    ap.add_argument('--rbf-width', type=float, default=0.28,
                    help='RBF bump width in logT')
    ap.add_argument('--n-synth', type=int, default=20000, help='ensemble size')
    ap.add_argument('--epochs', type=int, default=300)
    ap.add_argument('--beta', type=float, default=1e-3, help='KL weight')
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--batch-size', type=int, default=1024)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--sig-floor', type=float, default=0.15,
                    help='minimum Gaussian width in the ensemble')
    ap.add_argument('--device', default='cuda:1')
    ap.add_argument('--out', default='ae_basis/basis/dem_decoder_d8.pt')
    args = ap.parse_args()
    train_dem_vae(latent=args.latent, hidden=args.hidden, n_synth=args.n_synth,
                  epochs=args.epochs, beta=args.beta, lr=args.lr,
                  batch_size=args.batch_size, seed=args.seed,
                  sig_floor=args.sig_floor, n_rbf=args.n_rbf,
                  rbf_width=args.rbf_width, device=args.device,
                  out_path=args.out)


if __name__ == '__main__':
    main()
