"""Non-linear fixed-basis (Autoencoder) models for DEM inversion.

See ``README_AE_BASIS.md`` for the full rationale.  In one paragraph:

The old framework (``gen_dem_basis.py``) builds ``log_dem = mean +
softmax(c) @ Basis + r`` where ``r`` is a FREE 21-bin residual living in the
6-band forward operator's null space.  ``r`` carries almost no AIA
reconstruction gradient (6 constraints vs 21 dof), so the network dumps
noise into it -> the in-DEM vertical "wiggle".  ``rtv`` / ``lambda_resid``
only patch the symptom.

This module replaces the "linear basis + free r" with a FROZEN non-linear
Decoder.  Two stages:

  Stage 1 -- ``DEMVAE``: learn a SMOOTH non-linear DEM manifold.
      z         = Encoder(log_dem)
      log_dem^  = Decoder(z)
    Trained as a VAE (KL to N(0,I)) so the whole prior ball is well-posed.

  Stage 2 -- ``PixelLatentMLP`` + frozen ``DEMDecoder``: DEM inversion.
      z        = PixelLatentMLP(6 AIA bands [+ 6-band residual])  # low-dim
      log_dem  = Decoder(z)                                       # frozen

CRITICAL LESSON (learned 2026-07-11): removing the free 21-bin residual ``r``
is NOT sufficient.  A naive MLP Decoder outputs 21 INDEPENDENT neurons, so an
extreme ``z`` can still map to a high-frequency wiggly DEM (the AIA forward
operator is ill-conditioned -- many wiggly DEMs fit the 6 bands equally
well).  The real structural fix is ``DEMDecoder``: it predicts the
coefficients of a FIXED set of smooth RBF bumps on the logT grid and sums
them, so EVERY latent ``z`` maps to a curve that is smooth in logT BY
CONSTRUCTION.  No z-steering can reintroduce a vertical wiggle.
"""
import numpy as np
import torch
import torch.nn as nn


# --------------------------------------------------------------------------- #
# Stage 1: the DEM autoencoder (VAE)
# --------------------------------------------------------------------------- #
class DEMEncoder(nn.Module):
    """log_dem (N, n_bins) -> (mu, logvar) each (N, latent).  Throwaway after
    Stage-1 training (only the Decoder is kept / frozen)."""

    def __init__(self, n_bins=21, latent=8, hidden=64):
        super().__init__()
        self.body = nn.Sequential(
            nn.Linear(n_bins, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(),
        )
        self.mu = nn.Linear(hidden, latent)
        self.logvar = nn.Linear(hidden, latent)

    def forward(self, x):
        h = self.body(x)
        return self.mu(h), self.logvar(h)


class DEMDecoder(nn.Module):
    """The FROZEN non-linear DEM basis:  z (N, latent) -> log_dem (N, n_bins).

    CRUCIAL structural choice to kill the wiggle: the Decoder does NOT output
    21 independent logits.  Instead it predicts the coefficients ``c`` of a
    FIXED set of ``n_rbf`` smooth Radial-Basis-Function bumps placed on the
    logT grid, and the 21-bin curve is their sum:

        log_dem[k] = sum_j c_j * exp(-(logT_k - mu_j)^2 / (2*width^2))

    The RBF basis is smooth in logT, so EVERY latent ``z`` (however extreme)
    maps to a curve that is smooth along the temperature axis BY CONSTRUCTION.
    No amount of z-steering can introduce a high-frequency vertical wiggle,
    because the output lives in the span of smooth bumps.  This is the real
    fix that removing the free 21-bin residual ``r`` alone could not provide
    (an MLP Decoder with 21 independent output neurons can still be steered
    into a wiggly region of z).
    """

    def __init__(self, n_bins=21, latent=8, hidden=64, n_rbf=8,
                 logT=None, rbf_width=0.28):
        super().__init__()
        if logT is None:
            import config as _cfg
            logT = _cfg.logT_grid()
        logT = np.asarray(logT, dtype=np.float32)
        self.n_bins = n_bins
        self.n_rbf = n_rbf
        cmin, cmax = float(logT.min()), float(logT.max())
        centers = np.linspace(cmin, cmax, n_rbf).astype(np.float32)
        d2 = (logT[:, None] - centers[None, :]) ** 2
        phi = np.exp(-d2 / (2.0 * rbf_width ** 2)).astype(np.float32)
        self.register_buffer('phi', torch.from_numpy(phi))  # (n_bins, n_rbf)
        self.net = nn.Sequential(
            nn.Linear(latent, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(),
            nn.Linear(hidden, n_rbf),
        )

    def forward(self, z):
        # z: (N, latent) or (B, latent, H, W)
        if z.dim() == 4:
            B, C, H, W = z.shape
            z = z.permute(0, 2, 3, 1).reshape(-1, C)
            c = self.net(z).reshape(B, H, W, -1).permute(0, 3, 1, 2)
            # c: (B, n_rbf, H, W); phi: (n_bins, n_rbf)
            return torch.einsum('brhw,kr->bkhw', c, self.phi)
        c = self.net(z)                       # (N, n_rbf)
        return c @ self.phi.T                 # (N, n_bins)


class DEMVAE(nn.Module):
    """Encoder + Decoder with the reparameterization trick (Stage-1 training)."""

    def __init__(self, n_bins=21, latent=8, hidden=64, n_rbf=8,
                 logT=None, rbf_width=0.28):
        super().__init__()
        self.latent = latent
        self.encoder = DEMEncoder(n_bins, latent, hidden)
        self.decoder = DEMDecoder(n_bins, latent, hidden, n_rbf=n_rbf,
                                  logT=logT, rbf_width=rbf_width)

    def reparameterize(self, mu, logvar):
        if not self.training:
            return mu
        std = torch.exp(0.5 * logvar)
        return mu + std * torch.randn_like(std)

    def forward(self, x):
        mu, logvar = self.encoder(x)
        z = self.reparameterize(mu, logvar)
        return self.decoder(z), mu, logvar


# --------------------------------------------------------------------------- #
# Stage 2: per-pixel latent predictor (the inversion network)
# --------------------------------------------------------------------------- #
class PixelLatentMLP(nn.Module):
    """Per-pixel MLP that predicts the LATENT ``z`` (not the DEM directly).

    Input  : ``in_ch`` channels = 6 normalized AIA bands (X) optionally
             concatenated with the 6-band iterative residual (X - recon).
             Processed INDEPENDENTLY per pixel (DEM inversion is a per-pixel
             inverse problem).
    Output : ``latent`` channels = the low-dim code fed to the FROZEN Decoder.
             There is NO free 21-bin residual channel any more.
    """

    def __init__(self, in_ch=12, hidden=128, latent=8):
        super().__init__()
        self.latent = latent
        self.net = nn.Sequential(
            nn.Linear(in_ch, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, latent),
        )

    def forward(self, x):
        # x: (N, in_ch) or (B, in_ch, H, W)
        if x.dim() == 4:
            B, C, H, W = x.shape
            x = x.permute(0, 2, 3, 1).reshape(-1, C)
            out = self.net(x).reshape(B, H, W, -1).permute(0, 3, 1, 2)
            return out
        return self.net(x)


class NaivePixelMLP(nn.Module):
    """TRULY-NAIVE self-supervised baseline ("standard self-supervised
    inversion"): a per-pixel MLP that outputs the 21-bin DEM
    (normalized log10(DEM/EM_REF)) *directly*, with NO smooth prior
    whatsoever -- no frozen RBF/fixed basis.  It is trained with pure AIA
    reconstruction L1 (same QS + synthetic-hot data as BasisDEM).

    The 6-band inverse problem is ill-conditioned: many wiggly DEMs fit the
    6 bands equally well, and with nothing to penalise high-frequency
    structure along logT the network simply dumps the null-space freedom into
    a vertical wiggle.  This provides the honest LOWER BOUND against which
    BasisDEM's 14-45x smoothness gain is measured -- the gain is due to the
    frozen smooth decoder, not to anything else (architecture, data, loss
    form are held identical to the k6/d8r family).
    """

    def __init__(self, in_ch=12, hidden=128, out_ch=21):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_ch, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, out_ch),
        )

    def forward(self, x):
        # x: (N, in_ch) or (B, in_ch, H, W)
        if x.dim() == 4:
            B, C, H, W = x.shape
            x = x.permute(0, 2, 3, 1).reshape(-1, C)
            out = self.net(x).reshape(B, H, W, -1).permute(0, 3, 1, 2)
            return out
        return self.net(x)


# --------------------------------------------------------------------------- #
# Legacy neural-net DEM surrogates (originally dem_net/model.py).
# Kept here so that `from model import build_model` (used by the eval scripts)
# resolves in this flattened layout.  These are NOT used by the AE-basis
# production path; they back the fixed-PCA-basis (k6) baselines and the
# eval_synthetic / train_qs QS-frame loaders.
# --------------------------------------------------------------------------- #
class PixelMLP(nn.Module):
    def __init__(self, in_ch=7, hidden=128, out_ch=21):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_ch, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, out_ch),
        )

    def forward(self, x):
        if x.dim() == 4:
            B, C, H, W = x.shape
            x = x.permute(0, 2, 3, 1).reshape(-1, C)
            out = self.net(x).reshape(B, H, W, -1).permute(0, 3, 1, 2)
            return out
        return self.net(x)


class BasisMLP(nn.Module):
    """Per-pixel MLP for the fixed-DEM-basis framework (framework variant C)."""

    def __init__(self, in_ch=12, hidden=128, out_ch=27):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_ch, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, out_ch),
        )

    def forward(self, x):
        if x.dim() == 4:
            B, C, H, W = x.shape
            x = x.permute(0, 2, 3, 1).reshape(-1, C)
            out = self.net(x).reshape(B, H, W, -1).permute(0, 3, 1, 2)
            return out
        return self.net(x)


class _DoubleConv(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1), nn.ReLU(),
            nn.Conv2d(out_ch, out_ch, 3, padding=1), nn.ReLU(),
        )

    def forward(self, x):
        return self.net(x)


class DEMUNet(nn.Module):
    """Compact 2-level UNet: 7 -> 32 -> 64 -> 32 -> 21."""

    def __init__(self, in_ch=7, out_ch=21, base=32):
        super().__init__()
        self.enc1 = _DoubleConv(in_ch, base)
        self.pool = nn.MaxPool2d(2)
        self.enc2 = _DoubleConv(base, base * 2)
        self.up = nn.Upsample(scale_factor=2, mode='nearest')
        self.dec = _DoubleConv(base * 2 + base, base)
        self.head = nn.Conv2d(base, out_ch, 1)

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        u = self.up(e2)
        u = torch.cat([u, e1], dim=1)
        d = self.dec(u)
        return self.head(d)


def build_model(name, out_ch=21, in_ch=7):
    if name == 'mlp':
        return PixelMLP(in_ch=in_ch, out_ch=out_ch)
    elif name == 'basismlp':
        return BasisMLP(in_ch=in_ch, out_ch=out_ch)
    elif name == 'unet':
        return DEMUNet(in_ch=in_ch, out_ch=out_ch)
    else:
        raise ValueError(f"unknown model '{name}' (use 'mlp', 'basismlp' or 'unet')")
