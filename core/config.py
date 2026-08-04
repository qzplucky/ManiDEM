"""Shared configuration for the NN-DEM training skeleton.

Maps directly to framework_NN_DEM.md:
  - Section 2 (data preprocessing): AIA EUV bands, logT grid (21 bins).
  - The DEM target is represented on a fixed logT grid (K = 21).
"""
import numpy as np

# AIA EUV bands used as DEM-inversion input (framework §2b / §2d).
# NOTE: 304 A is intentionally EXCLUDED (UV channel, different optical path /
# density-driven, not a clean DEM constraint) -- see user decision 2026-07-09.
BANDS = ['94', '131', '171', '193', '211', '335']
WAVELENGTHS = [int(b) for b in BANDS]          # [94, 131, 171, 193, 211, 335]

# DEM temperature grid: log10(T[K]) from 5.5 to 7.5 step 0.1 -> K = 21 bins
LOGT_MIN, LOGT_MAX, DLOGT = 5.5, 7.5, 0.1


def logT_grid():
    """Return the 21-bin logT grid (K,)."""
    return np.arange(LOGT_MIN, LOGT_MAX + 1e-9, DLOGT)


# Emission-measure reference (cm^-5 K^-1) for the *normalized* DEM
# representation.  Typical AIA quiet-sun DEM peaks near 1e21 cm^-5 K^-1, so the
# network predicts log10(DEM / EM_REF) -- a quantity living in O(0-5) rather than
# O(20-23).  The forward model multiplies it back (see physics.CHIANTIForward),
# keeping the self-supervised loss scale-invariant and physically calibrated.
EM_REF = 1e21


def fmt_flaretime(s):
    """'2011-02-13 17:28' -> '2011_02_13_1728' (matches SolarDB dir naming)."""
    return (s.strip().replace('-', '_').replace(' ', '_')
            .replace(':00', '').replace(':', ''))


def dT_grid():
    """Linear-T bin width for each logT bin (midpoint integration).

    dT_k = T_k * ln(10) * dlogT.  Used so that
        I_i = sum_k R_i(T_k) * DEM(T_k) * dT_k .
    """
    T = 10 ** logT_grid()
    return T * np.log(10) * DLOGT


# Approximate characteristic (peak) logT per band -- only used by the
# TOY response matrix for plumbing tests (NOT for real science).
_TOY_PEAKS = {'94': 6.85, '131': 7.05, '171': 5.90,
              '193': 6.20, '211': 6.30, '335': 6.40}
_TOY_WIDTH = 0.35
