"""Self-supervised DEM loss (framework §4).

    L = L_recon  +  lambda_s * L_sparsity

  * L_recon  : L1 in LOG intensity space between observed and reconstructed
               AIA.  MUST be in log space because AIA spans orders of magnitude
               and a linear L1 would be dominated by the hot bands.
  * L_sparsity: L1 on the emission measure d = 10^log_dem * dT.  DEM is typically
               concentrated in T, so an L1 prior discourages unphysical spread.

IMPORTANT (framework §4 warning): multiple distinct DEMs can yield the same
observed I (the DEM inversion is non-unique).  Therefore a LOW reconstruction
loss does NOT guarantee a correct DEM.  Always evaluate on *integrated* quantities
(total emission measure EM, peak temperature T_peak) rather than bin-by-bin shape.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


def _temp_variation(log_dem, mask=None):
    """Total variation ALONG the temperature (logT) axis (dim 1).

    `log_dem` is (N, K) for MLP or (B, K, H, W) for UNet -- the logT bin is
    always dim 1.  Penalising |log_dem[k+1] - log_dem[k]| discourages
    unphysical jumps between adjacent temperature bins (the DEM inversion is
    under-determined, so without this the network "spends" the free degrees of
    freedom on spiky bin-to-bin structure that fits the 6 bands but is not real).
    Operates in log10(DEM/EM_REF) space, so it is scale-free.
    """
    diff = torch.abs(log_dem[:, 1:] - log_dem[:, :-1])   # (..., K-1, ...)
    if mask is None:
        return diff.mean()
    m = mask.float()
    if m.dim() == log_dem.dim() - 1:        # (..., H, W) -> (..., 1, H, W)
        m = m.unsqueeze(1)
    mw = m                                   # mask is spatial-only -> same across K
    return (diff * mw).sum() / mw.sum().clamp(min=1.0)


def _entropy_penalty(log_dem):
    """Maximum-entropy regularizer over the temperature axis (U1).

    p = softmax(log_dem, dim=1) is the DEM *shape* distribution over the 21
    logT bins.  Minimising -H = Σ p log p (i.e. adding it to the loss) MAXIMISES
    the entropy H = -Σ p log p, biasing toward the FLATTEST DEM consistent with
    the data.  This is the classic DEM degeneracy breaker: the null space of the
    6x21 response R admits many DEMs that all fit I; max-entropy selects the
    flattest, which is what GSVD + discrepancy principle approximates.  It is
    shift-invariant in log_dem, so it regularises SHAPE, not the absolute EM level.
    """
    p = torch.softmax(log_dem, dim=1)
    return -(p * torch.log(p + 1e-12)).sum(dim=1).mean()   # entropy H (positive)


def dem_loss(log_dem, logI_obs, forward, mask=None,
             lambda_s=1e-3, lambda_tvT=0.0, lambda_ent=0.0):
    """Compute the self-supervised DEM loss.

    Args:
        log_dem : (..., K) predicted log10(DEM)
        logI_obs: (..., n_bands) observed log10(intensity)  [PHYSICAL units, NOT normalized]
        forward : CHIANTIForward module (returns I, d)
        mask    : optional (...,) or (...,1) valid-pixel mask (float/bool)
        lambda_s: sparsity regularization weight
    Returns:
        loss (scalar),  dict of components
    """
    I, d = forward(log_dem)                 # I:(...,7)  d:(...,K)
    logI = torch.log10(I + 1e-6)

    recon = (logI - logI_obs).abs()         # L1 in log space
    if mask is not None:
        m = mask.float()
        # mask is spatial-only (..., H, W); insert a singleton band/channel dim
        # so it broadcasts against recon (..., 7, H, W).
        if m.dim() == logI.dim() - 1:
            m = m.unsqueeze(1)
        recon = (recon * m).sum() / m.sum().clamp(min=1.0)
    else:
        recon = recon.mean()

    # Sparsity prior on the NORMALIZED emission measure.  `log_dem` is the
    # network's output = log10(DEM / EM_REF), so 10**log_dem = DEM / EM_REF is
    # O(1) for a physically-plausible DEM (quiet sun ~1).  Using raw `d =
    # EM_REF*10^log_dem*dT` (~1e27) would make this term explode by ~27 decades
    # and lock the solution at log_dem~0 (the earlier recon~48 failure).
    sparsity = (10.0 ** log_dem).abs().mean()

    tvT = torch.tensor(0.0, device=log_dem.device)
    if lambda_tvT > 0:
        tvT = _temp_variation(log_dem, mask)

    # U1: maximum-entropy prior (degeneracy breaker).  Minimising the loss
    # MAXIMISES H, so we subtract lambda_ent * H.
    ent = torch.tensor(0.0, device=log_dem.device)
    if lambda_ent > 0:
        H = _entropy_penalty(log_dem)
        ent = H
        loss = recon + lambda_s * sparsity + lambda_tvT * tvT - lambda_ent * H
    else:
        loss = recon + lambda_s * sparsity + lambda_tvT * tvT

    parts = {'recon': recon.detach(), 'sparsity': sparsity.detach(),
             'tvT': tvT.detach(), 'ent': ent.detach()}
    return loss, parts


# --------------------------------------------------------------------------- #
# Fixed-DEM-basis framework (variant C): combine a fixed basis with the network
# output (K coefficients + 21 residual), then reconstruct via CHIANTIForward.
# --------------------------------------------------------------------------- #
def basis_forward(c_logits, r, forward, Basis, mean):
    """Reconstruct intensity from the fixed-basis representation.

    Args:
        c_logits : (B, K, H, W) basis logits; softmax -> non-negative weights.
        r        : (B, 21, H, W) log_dem residual (refines beyond basis span).
        forward  : CHIANTIForward module.
        Basis    : (K, 21) fixed basis vectors (log_dem / normalized space).
        mean     : (21,) fixed mean DEM shape (log_dem space).
    Returns:
        I        : (B, n_bands, H, W) reconstructed intensity.
        log_dem  : (B, 21, H, W) the combined DEM (normalized log10(DEM/EM_REF)).
    """
    w = torch.softmax(c_logits, dim=1)                       # (B, K, H, W)
    log_dem_basis = torch.einsum('bjhw,jk->bkhw', w, Basis)  # (B, 21, H, W)
    log_dem = mean + log_dem_basis + r
    I, _ = forward(log_dem)
    return I, log_dem


def recon_loss(log_dem, logI_obs, forward, mask=None):
    """Single-step reconstruction loss for the basis framework.

    L = L1(log10 I_recon, log10 I_obs)  [physical log space]
    """
    I, _ = forward(log_dem)
    logI = torch.log10(I + 1e-6)
    recon = (logI - logI_obs).abs()
    if mask is not None:
        m = mask.float()
        if m.dim() == logI.dim() - 1:
            m = m.unsqueeze(1)
        recon = (recon * m).sum() / m.sum().clamp(min=1.0)
    else:
        recon = recon.mean()

    parts = {'recon': recon.detach()}
    return recon, parts
