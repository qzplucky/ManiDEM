"""CHIANTI temperature-response forward model (framework §4).

The physics:  AIA observed intensity in band i satisfies
    I_i = int R_i(T) * DEM(T) dT
        ~ sum_k R_i(T_k) * DEM(T_k) * dT_k
        = sum_k R_ik * d_k                       (d_k = DEM(T_k)*dT_k)

The network predicts log10(DEM(T_k))  (shape K = 21, per pixel).
The forward layer turns that into reconstructed intensity I_i (7 bands),
so a self-supervised loss can be built purely from the observed AIA.

Two ways to obtain R (K x 7):
  1. Real CHIANTI response via `aiapy`/`fiasco`  -> `compute_response_matrix`.
  2. A TOY smooth matrix (Gaussian bumps) for plumbing tests only.
     -> `toy_response_matrix`.  Clearly NOT scientifically valid.
"""
import os
import numpy as np

# Use the CHIANTI 11.0.2 database the user downloaded.  Must be set before
# fiasco is imported so it picks up the right atomic data.
os.environ.setdefault('CHIANTI_LOG_LEVEL', 'ERROR')
os.environ.setdefault('XUVTOP', '/home/zth24029/project/CHIANTI_11.0.2_database')

try:
    import torch
    import torch.nn as nn
    _HAS_TORCH = True
except ImportError:
    torch = None
    nn = None
    _HAS_TORCH = False

import config


def compute_response_matrix(logT=None, wavelengths=None, verbose=True, **kwargs):
    """Real AIA temperature-response matrix R (K x n_bands) from CHIANTI 11.0.2 via
    `fiasco` (atomic data) + aiapy `Channel` (effective area + narrow-band
    filter).  Mirrors the proven method in `fasico.py` and fixes earlier bugs:
      * fiasco 0.8.1 crashed on excitation-autoionization ions (Fe XVI/XVIII/
        XXI ...) -> patched in fiasco/ions.py (`_diparams['ea']` 1-D case).
      * lines outside the band kept a non-zero interpolated A_eff -> now
        `interp1d(fill_value=0)` zeroes them out.

    For each AIA band i:
        R_ik = sum_lines  A_eff(lambda_line)
                          * contribution_function_line(T_k)
                          / photon_energy(lambda_line) / (4 pi)
    where `contribution_function` already folds in emissivity x density^2 x
    ionization fraction x abundance.  Result shape (len(logT), n_bands);
    units ~ DN s^-1 cm^5 pix^-1 per logT sample.

    Requires the `aia_dem` conda env (fiasco + aiapy).  Cached to .npz by
    `load_or_build_response` so training (base env, torch only) never needs
    fiasco.
    """
    if logT is None:
        logT = config.logT_grid()
    if wavelengths is None:
        wavelengths = config.WAVELENGTHS

    import astropy.units as u
    import astropy.constants as const
    import fiasco
    from aiapy.response import Channel
    from scipy.interpolate import interp1d

    T_target = (10 ** np.asarray(logT)) * u.K
    # Coronal pressure: density coupled to temperature (constant pressure),
    # as in fasico.py -- avoids the arbitrary single-density assumption.
    CONSTANT_PRESSURE = 1e15 * u.K * u.cm ** (-3)
    densities = CONSTANT_PRESSURE / T_target

    # Curated, physically-relevant ion list (from fasico.py): dominant AIA
    # emitters.  Avoids iterating all ~500 ions and the few with incomplete
    # CHIANTI datasets.
    ION_LIST = [
        'fe_8', 'fe_9', 'fe_10', 'fe_11', 'fe_12', 'fe_13', 'fe_14', 'fe_15', 'fe_16',
        'fe_17', 'fe_18', 'fe_19', 'fe_20', 'fe_21', 'fe_22', 'fe_23', 'fe_24',
        'o_5', 'o_6', 'o_7', 'ne_8', 'ne_9', 'mg_9', 'mg_10', 'si_10', 'si_11',
        's_11', 's_12', 's_13', 'ar_12', 'ar_13', 'ca_14', 'ca_15', 'ni_17', 'ni_18'
    ]

    n_T = len(logT)
    R = np.zeros((n_T, len(wavelengths)), dtype=np.float64)

    # Pre-compute each band's theoretical wavelength response (effective area x
    # filter x plate scale) on its native AIA wavelength grid, once.  We then
    # fold in every ion's contribution_function exactly once and split it across
    # all bands -- this cuts the fiasco cost from (n_bands * n_ions) to n_ions
    # (~6x speedup; fe_8 alone takes ~90 s).
    band_resp = []
    for ch_wave in wavelengths:
        channel = Channel(ch_wave * u.angstrom)
        wl = channel.wavelength.to(u.angstrom).value
        # IMPORTANT (matches fasico.py build_response_matrix): the STANDARD AIA
        # temperature response R(T) in DN s^-1 cm^5 is obtained by multiplying
        # aiapy's `wavelength_response()` by `channel.plate_scale` (sr/pix,
        # ~8.46e-12).  This is REQUIRED -- omitting it shrinks R by ~1e11 and the
        # forward model I = R @ DEM no longer matches observed DN/s.  (Verified
        # single-ion: 94A/Fe XVIII R_peak = 3.4e-27 with plate_scale, matching
        # fasico.py.)
        wave_response = channel.wavelength_response() * channel.plate_scale
        resp_vals = np.asarray(wave_response.value, dtype=np.float64)
        f_interp = interp1d(wl, resp_vals, fill_value=0.0, bounds_error=False)
        band_resp.append((wl, f_interp))
        if verbose:
            print(f"[response] precomputed band {ch_wave} A response", flush=True)

    for i, ion_name in enumerate(ION_LIST):
        try:
            elem, stage = ion_name.split('_')
            ion = fiasco.Ion(f'{elem.capitalize()} {stage}', T_target)
            g = ion.contribution_function(densities,
                                          couple_density_to_temperature=True)
            if hasattr(ion.transitions, 'is_bound_bound'):
                mask = np.asarray(ion.transitions.is_bound_bound, dtype=bool)
            else:
                mask = np.ones(len(ion.transitions.wavelength), dtype=bool)
            trans_waves = ion.transitions.wavelength[mask].to(u.angstrom)
            if len(trans_waves) == 0:
                continue
            photon_energy = (const.h * const.c / trans_waves / u.photon
                             ).to(u.erg / u.photon)
            # g : (n_T, 1, N_trans) Quantity; broadcast over the transition axis.
            # NOTE: contribution_function G(T) is a cm^3-scale quantity
            # (units ~ photon cm^3 / s); do NOT force-convert to cm^-3.
            # We take the numerical value directly, exactly like fasico.py.
            K = (g / photon_energy)
            K_val = np.asarray(K.value, dtype=np.float64).squeeze()  # (n_T, N)
            if K_val.ndim == 1:
                K_val = K_val[:, None]
            for j, (wl, f_interp) in enumerate(band_resp):
                resp_interp = f_interp(trans_waves.value)  # (N,)
                total = (K_val * resp_interp[None, :]).sum(axis=1) / (4 * np.pi)
                R[:, j] += total
        except Exception as ex:
            if verbose:
                print(f"  skip {ion_name}: {type(ex).__name__}: {str(ex)[:50]}", flush=True)
            continue
        if verbose:
            print(f"  [{i + 1}/{len(ION_LIST)}] {ion_name} done", flush=True)
    return R


def toy_response_matrix(logT=None, wavelengths=None):
    """Placeholder response: Gaussian bumps at each band's characteristic T.

    ONLY for testing the training plumbing.  The shapes are plausible but the
    absolute values are meaningless -- must be replaced by
    `compute_response_matrix` before any scientific use.
    """
    if logT is None:
        logT = config.logT_grid()
    if wavelengths is None:
        wavelengths = config.WAVELENGTHS
    R = np.zeros((len(logT), len(wavelengths)))
    for j, wl in enumerate(wavelengths):
        pk = config._TOY_PEAKS[str(wl)]
        R[:, j] = np.exp(-((logT - pk) ** 2) / (2 * config._TOY_WIDTH ** 2))
    return R


def load_or_build_response(cache_path, toy=False, **kwargs):
    """Load R from `cache_path` (.npz with key 'R'), or build it.

    If `toy=True` (or cache missing AND toy requested) builds the toy matrix
    and writes it to cache_path for reproducibility.
    """
    if cache_path and os.path.exists(cache_path):
        R = np.load(cache_path)['R']
        # Guard against a stale cache generated with a different band set
        # (e.g. the old 7-band response, or one from before 304 was dropped).
        # Always validate against the *current* config band count.
        expected = len(config.WAVELENGTHS)
        if R.shape[1] != expected:
            raise RuntimeError(
                f"Cached response at '{cache_path}' has {R.shape[1]} bands "
                f"but {expected} are required (config.WAVELENGTHS={config.WAVELENGTHS}). "
                "Regenerate it in the aia_dem env with:\n"
                "  /home/zth24029/anaconda3/envs/aia_dem/bin/python -c "
                "\"import sys; sys.path.insert(0,'dem_net'); import physics,numpy as np; "
                "np.savez('dem_net/response_cache/R_chianti.npz', "
                "R=physics.compute_response_matrix())\"\n")
        return R
    if toy:
        R = toy_response_matrix()
    else:
        # Training env (base, torch only) has no fiasco; the real R must have
        # been pre-generated (see response_gen.log / aia_dem env). Give a clear
        # message instead of a cryptic fiasco ImportError.
        try:
            R = compute_response_matrix(**kwargs)
        except Exception as ex:
            raise RuntimeError(
                f"Real CHIANTI response cache not found at '{cache_path}' and "
                "it cannot be computed in this environment (needs fiasco+aiapy, "
                "e.g. the `aia_dem` conda env). Pre-generate it with:\n"
                "  /home/zth24029/anaconda3/envs/aia_dem/bin/python -c "
                "\"import physics,numpy as np;"
                " np.savez('dem_net/response_cache/R_chianti.npz',"
                " R=physics.compute_response_matrix())\"\n"
                f"Underlying error: {type(ex).__name__}: {ex}") from ex
    if cache_path:
        os.makedirs(os.path.dirname(cache_path) or '.', exist_ok=True)
        np.savez(cache_path, R=R)
    return R


class CHIANTIForward(nn.Module if nn is not None else object):
    """Differentiable forward model: log10(DEM) -> reconstructed intensity.

    Input : log_dem, shape (..., K)  (K = 21, any leading spatial dims)
    Output: (I, d)
        I : reconstructed intensity per band, shape (..., n_bands)
        d : emission measure per bin, d_k = 10^log_dem_k * dT_k, shape (..., K)
    """

    def __init__(self, logT=None, em_ref=None):
        super().__init__()
        if logT is None:
            logT = config.logT_grid()
        if em_ref is None:
            em_ref = config.EM_REF
        dT = config.dT_grid().astype(np.float32)
        self.register_buffer('dT', torch.tensor(dT))
        # `em_ref` is the emission-measure reference (cm^-5 K^-1).  The network
        # predicts the *normalized* log10(DEM / EM_REF) so its outputs live in
        # O(0-5) instead of O(20-23); we multiply it back here.  This keeps the
        # regularization (which acts on the normalized quantity) scale-invariant
        # and the forward model I = R @ (EM_REF * 10^log_dem * dT) physically
        # correct (DN/s).
        self.register_buffer('em_ref', torch.tensor(float(em_ref), dtype=torch.float32))

    def set_response(self, R):
        R = np.asarray(R, dtype=np.float32)
        t = torch.tensor(R)
        if not hasattr(self, 'R') or not isinstance(self.R, torch.Tensor):
            self.register_buffer('R', t)
        else:
            self.R = t

    def forward(self, log_dem):
        """log_dem: (N, K) for MLP or (B, K, H, W) for UNet.  Returns (I, d).

        `log_dem` is the NORMALIZED emission measure log10(DEM / EM_REF);
        internally we reconstruct DEM = EM_REF * 10^log_dem.
        """
        if self.R is None:
            raise RuntimeError("Call set_response(R) before forward.")
        # Internally work with K on the LAST axis (einsum + dT broadcast friendly).
        if log_dem.dim() == 4:
            x = log_dem.permute(0, 2, 3, 1).contiguous()   # (B,H,W,K)
        else:
            x = log_dem                                     # (N,K)
        dem = self.em_ref * (10 ** x)                        # (..., K), DEM = EM_REF*10^log_dem
        d = dem * self.dT                                    # (..., K), dT (K,) aligns last
        # I_i = sum_k R_ki * d_k   (R is (K,7))
        I = torch.einsum('ki,...k->...i', self.R, d)        # (..., 7)
        if log_dem.dim() == 4:
            I = I.permute(0, 3, 1, 2).contiguous()          # (B,7,H,W)
            d = d.permute(0, 3, 1, 2).contiguous()
        return I, d
