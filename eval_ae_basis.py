"""Minimal, self-contained subset of the eval helper used by the SolarDB
visualisation script (`eval_solardb_combined.py`).

Only the pieces needed by the visualisation are re-implemented here, so this
snapshot has **no** dependency on the full evaluation suite (`eval_synthetic`,
`train_qs`, `eval_basis`, ...).  The one non-trivial function is:

    invert_latentmlp(model, decoder, x_norm, forward, bmean, bstd, n_iter, device)
        x_norm_np: (N,6) or (6,H,W) normalised AIA  ->  DEM (cm^-5 K^-1) on
        config.logT_grid().

It wraps the frozen-decoder unrolled inference in `gen_dem.iterative_latent_forward`.
"""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (_HERE, os.path.join(_HERE, 'core')):
    if _p not in sys.path:
        sys.path.insert(0, _p)      # github/ (helpers) + github/core/ (training)

import numpy as np
import torch

import config
from gen_dem import AEBasisConfig, iterative_latent_forward, load_frozen_decoder  # noqa: F401

CFG = AEBasisConfig()
R_PATH = CFG.response_cache
ERR_FRAC = 0.10


def invert_latentmlp(model, decoder, x_norm_np, forward, bmean, bstd,
                     n_iter, device):
    """x_norm_np: (N,6) or (6,H,W). Returns DEM (cm^-5 K^-1) on config.logT_grid."""
    is_frame = x_norm_np.ndim == 3
    if is_frame:
        x = torch.tensor(x_norm_np[None], dtype=torch.float32, device=device)
    else:
        x = torch.tensor(x_norm_np[:, :, None, None], dtype=torch.float32,
                         device=device)
    with torch.no_grad():
        log_dem, _ = iterative_latent_forward(
            model, decoder, x, forward, bmean, bstd, n_iter=n_iter)
    log_dem = log_dem[0] if is_frame else log_dem[:, :, 0, 0]
    log_dem = log_dem.detach().cpu().numpy()
    return config.EM_REF * 10.0 ** log_dem
