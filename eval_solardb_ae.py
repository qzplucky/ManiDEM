"""Minimal, self-contained SolarDB loading helper for the visualisation script
(`eval_solardb_combined.py`).

Exposes only what the combined figure needs:
    * ``BANDS``                -- the six EUV bands (94,131,171,193,211,335)
    * ``load_solardb_stack``   -- read one SolarDB AR frame into a (6,H,W) DN stack

It reads the NJIT SolarDB SHARP-CEA layout ``<event>/cea/aia.euv/12m/<band>/fits/*.fits``
and normalises by the header EXPTIME (DN -> DN/s).
"""
import os
import sys
import glob

_HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (_HERE, os.path.join(_HERE, 'core')):
    if _p not in sys.path:
        sys.path.insert(0, _p)      # github/ (helpers) + github/core/ (training)

import numpy as np
from astropy.io import fits

import config

BANDS = config.BANDS  # ['94','131','171','193','211','335']


def _band_files(event_dir, band):
    d = os.path.join(event_dir, 'cea', 'aia.euv', '12m', band, 'fits')
    return sorted(glob.glob(os.path.join(d, '*.fits')))


def _read(path):
    with fits.open(path) as h:
        d = np.asarray(h[0].data, dtype=np.float64)
        ex = float(h[0].header.get('EXPTIME', 1.0))
    return np.nan_to_num(d / max(ex, 1e-9), nan=0.0, posinf=0.0, neginf=0.0)


def load_solardb_stack(event_dir, frame_idx=None, select='median'):
    """Return (stack (6,H,W) DN, chosen_index, date_obs).

    Frame selection (only used when ``frame_idx`` is None):
      - 'hottest' : 94 A (hot) channel brightest frame -> the flare PEAK.
      - 'median'  : frame whose 94 A mean is closest to the time-series median
                    -> the *typical, non-flaring* active region (default).
      - 'quiet'   : frame at the 25th percentile of 94 A mean.
    """
    files = {b: _band_files(event_dir, b) for b in BANDS}
    for b in BANDS:
        if not files[b]:
            raise FileNotFoundError(f'no fits for band {b} in {event_dir}')
    n = min(len(files[b]) for b in BANDS)

    if frame_idx is None:
        hot = files['94']
        means = np.array([np.mean(_read(hot[i])) for i in range(n)])
        med = np.median(means)
        if select == 'hottest':
            frame_idx = int(np.argmax(means))
        elif select == 'quiet':
            frame_idx = int(np.argmin(np.abs(means - np.percentile(means, 25))))
        else:  # 'median' (default)
            frame_idx = int(np.argmin(np.abs(means - med)))
    frame_idx = max(0, min(frame_idx, n - 1))

    arrs, shapes = [], []
    for b in BANDS:
        d = _read(files[b][frame_idx])
        arrs.append(d); shapes.append(d.shape)
    Hs = min(s[0] for s in shapes); Ws = min(s[1] for s in shapes)
    stack = np.stack([a[:Hs, :Ws] for a in arrs], axis=0)
    stack = np.clip(stack, 1e-3, None)
    date_obs = fits.getheader(files['171'][frame_idx]).get('DATE-OBS', '?')
    return stack, frame_idx, date_obs
