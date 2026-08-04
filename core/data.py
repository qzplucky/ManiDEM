"""Data loading for the NJIT SolarDB CEA FITS (framework §2).

Pipeline per frame:
  1. Read the 7 AIA EUV bands (CEA, 12m) for one timestamp.
  2. Exposure normalization:  DN -> DN/s  using FITS header EXPTIME.
  3. log10 calibration:  x = log10(clip(I/EXPTIME, eps, None)).
  4. Per-band standardization (mean/std)  -> model INPUT  (x_norm).
     The TARGET (logI_obs) is the RAW log10 intensity (physical units), because
     the CHIANTI forward model reconstructs physical intensity.
  5. On-disk mask: valid = all bands finite AND > 0 (reprojected off-disk pixels
     are 0/NaN).  HMI could refine this but is not required for 定位1 training.

Event-based train/val/test split (framework §2f): indices are split by EVENT,
never by pixel/frame, to prevent leakage of the same active region across splits.
Frames are grouped across bands by the timestamp embedded in the filename so the
7 channels are temporally aligned.
"""
import os
import re
import glob
import json
from datetime import datetime

import numpy as np
from astropy.io import fits
import torch
from torch.utils.data import Dataset

import config

_FITS_PAT = re.compile(
    r'aia\.lev1_euv_12s\.([0-9TZ\-]+)\.(\d+)\.sharp_cea_image\.(\d+)\.lev1\.fits')


# --------------------------------------------------------------------------- #
# Discovery
# --------------------------------------------------------------------------- #
def discover_events(root):
    """Return list of (ar, flaretime, event_dir) found under `root`."""
    events = []
    for ad in sorted(glob.glob(os.path.join(root, 'AR*'))):
        ar = os.path.basename(ad).replace('AR', '')
        for fd in sorted(glob.glob(os.path.join(ad, '*'))):
            if os.path.isdir(os.path.join(fd, 'cea')):
                events.append((ar, os.path.basename(fd), fd))
    return events


def flare_classes_csv(csv_path):
    """Map (ar, flaretime_str) -> flare class, from Flare_event_list.csv."""
    out = {}
    if not csv_path or not os.path.exists(csv_path):
        return out
    import csv
    with open(csv_path, newline='') as f:
        for row in csv.reader(f):
            if not row or len(row) < 6:
                continue
            ar = row[1].strip()
            ft = config.fmt_flaretime(row[2].strip())
            out[(ar, ft)] = row[0].strip()[0]  # 'X' / 'M' / 'C' / ...
    return out


def _parse_ts(ts):
    """'2011-02-12T172404Z' -> datetime (UTC)."""
    return datetime.strptime(ts, '%Y-%m-%dT%H%M%SZ')


def build_frame_index(event_dir, tol_s=120):
    """Return {timestamp: {band: fits_path}} with all bands present.

    AIA bands are not exposed at exactly the same instant -- they are phase-
    shifted by a few seconds even within the same ~12-min cadence.  Matching by
    exact timestamp string therefore yields zero complete frames.  Instead we
    use the first band in config.BANDS as a reference and, for each of its
    frames, pick the nearest file in every other band within `tol_s` seconds.
    """
    base = os.path.join(event_dir, 'cea', 'aia.euv', '12m')
    band_paths, band_dts = {}, {}
    for band in config.BANDS:
        d = os.path.join(base, band, 'fits')
        if not os.path.isdir(d):
            continue
        p, t = {}, {}
        for fn in os.listdir(d):
            m = _FITS_PAT.match(fn)
            if not m:
                continue
            ts = m.group(1)
            try:
                dt = _parse_ts(ts)
            except ValueError:
                continue
            p[ts] = os.path.join(d, fn)
            t[ts] = dt
        if p:
            band_paths[band] = p
            band_dts[band] = t

    if len(band_paths) < len(config.BANDS):
        return {}

    ref = config.BANDS[0]
    ref_dts = band_dts[ref]
    ref_paths = band_paths[ref]

    frames = {}
    for ts_r, dt_r in ref_dts.items():
        bm = {ref: ref_paths[ts_r]}
        ok = True
        for band in config.BANDS:
            if band == ref:
                continue
            best = None
            best_diff = None
            for ts_b, dt_b in band_dts[band].items():
                diff = abs((dt_b - dt_r).total_seconds())
                if diff <= tol_s and (best is None or diff < best_diff):
                    best = ts_b
                    best_diff = diff
            if best is None:
                ok = False
                break
            bm[band] = band_paths[band][best]
        if ok and len(bm) == len(config.BANDS):
            frames[ts_r] = bm
    return frames


# --------------------------------------------------------------------------- #
# Loading helpers
# --------------------------------------------------------------------------- #
def load_frame(band_map):
    """Return (stack, ) with stack shape (n_bands, H, W) float32 of DN/s."""
    arrs = []
    for b in config.BANDS:
        with fits.open(band_map[b]) as h:
            data = np.asarray(h[0].data, dtype=np.float32)
            ex = float(h[0].header.get('EXPTIME', 1.0))
        arrs.append(data / max(ex, 1e-9))
    return np.stack(arrs, axis=0)


def compute_stats(root, events, out_path, frames_per_event=4):
    """Compute per-band mean/std of raw log10(DN/s) over a sampled subset."""
    sum_b = np.zeros(len(config.BANDS))
    sumsq_b = np.zeros(len(config.BANDS))
    cnt_b = np.zeros(len(config.BANDS))
    for ev in events:
        fidx = build_frame_index(ev[2])
        ts_list = list(fidx.keys())[:frames_per_event]
        for ts in ts_list:
            stack = load_frame(fidx[ts])                  # (7,H,W)
            logx = np.log10(np.clip(stack, 1e-3, None))
            valid = np.isfinite(stack).all(0) & (stack > 0).all(0)
            for k in range(len(config.BANDS)):
                v = logx[k][valid]
                if v.size:
                    sum_b[k] += v.sum()
                    sumsq_b[k] += (v ** 2).sum()
                    cnt_b[k] += v.size
    mean = sum_b / np.maximum(cnt_b, 1)
    std = np.sqrt(np.maximum(sumsq_b / np.maximum(cnt_b, 1) - mean ** 2, 1e-12))
    stats = {'band_mean': mean.tolist(), 'band_std': std.tolist(),
             'n_pixels': cnt_b.tolist()}
    os.makedirs(os.path.dirname(out_path) or '.', exist_ok=True)
    with open(out_path, 'w') as f:
        json.dump(stats, f, indent=2)
    return stats


# --------------------------------------------------------------------------- #
# Dataset
# --------------------------------------------------------------------------- #
class SolarDBDEMDataset(Dataset):
    def __init__(self, events, mode='mlp', stats=None, stats_path=None,
                 pixels_per_sample=1024, patch_size=64, seed=0):
        self.mode = mode
        self.pixels_per_sample = pixels_per_sample
        self.patch_size = patch_size
        self.rng = np.random.default_rng(seed)

        if stats is None:
            if stats_path and os.path.exists(stats_path):
                with open(stats_path) as f:
                    stats = json.load(f)
            else:
                raise RuntimeError(f"stats missing; run compute_stats first or "
                                   f"pass stats_path. (looked at {stats_path})")
        self.band_mean = np.array(stats['band_mean'], dtype=np.float32)
        self.band_std = np.array(stats['band_std'], dtype=np.float32)

        # flatten events -> list of (event_idx, timestamp)
        self.frame_index = [build_frame_index(ev[2]) for ev in events]
        self.samples = []
        for ei, fidx in enumerate(self.frame_index):
            for ts in fidx:
                self.samples.append((ei, ts))

    def __len__(self):
        return len(self.samples)

    def _load(self, idx):
        ei, ts = self.samples[idx]
        stack = load_frame(self.frame_index[ei][ts])          # (7,H,W)
        logx = np.log10(np.clip(stack, 1e-3, None)).astype(np.float32)
        x = (logx - self.band_mean[:, None, None]) / self.band_std[:, None, None]
        mask = (np.isfinite(stack).all(0) & (stack > 0).all(0)).astype(np.float32)
        return x, logx, mask

    def __getitem__(self, idx):
        x, logx, mask = self._load(idx)
        if self.mode == 'mlp':
            ys, xs = np.where(mask > 0)
            if len(ys) == 0:
                ys, xs = np.where(mask >= 0)  # fallback (should not happen)
            if len(ys) > self.pixels_per_sample:
                sel = self.rng.choice(len(ys), self.pixels_per_sample, replace=False)
                ys, xs = ys[sel], xs[sel]
            x_p = x[:, ys, xs].T.astype(np.float32)      # (P, 7)
            logI_p = logx[:, ys, xs].T.astype(np.float32)  # (P, 7)
            return {'x': torch.from_numpy(x_p),
                    'logI': torch.from_numpy(logI_p)}
        else:  # cnn: random patch
            ps = self.patch_size
            H, W = mask.shape
            if H < ps or W < ps:
                # pad if frame smaller than patch
                pad_h = max(0, ps - H); pad_w = max(0, ps - W)
                x = np.pad(x, ((0, 0), (0, pad_h), (0, pad_w)), mode='constant')
                logx = np.pad(logx, ((0, 0), (0, pad_h), (0, pad_w)), mode='constant')
                mask = np.pad(mask, ((0, pad_h), (0, pad_w)), mode='constant')
                H, W = x.shape[1], x.shape[2]
            y0 = self.rng.integers(0, H - ps + 1)
            x0 = self.rng.integers(0, W - ps + 1)
            x_p = x[:, y0:y0 + ps, x0:x0 + ps].astype(np.float32)
            logI_p = logx[:, y0:y0 + ps, x0:x0 + ps].astype(np.float32)
            mask_p = mask[y0:y0 + ps, x0:x0 + ps].astype(np.float32)
            return {'x': torch.from_numpy(x_p),
                    'logI': torch.from_numpy(logI_p),
                    'mask': torch.from_numpy(mask_p)}


# --------------------------------------------------------------------------- #
# Split + builder
# --------------------------------------------------------------------------- #
def stratified_split(n, classes, train_frac=0.7, val_frac=0.15, seed=42):
    """Stratified (by flare class X/M/C) event-index split -> train/val/test."""
    rng = np.random.default_rng(seed)
    idx_by_cls = {}
    for i, c in enumerate(classes):
        idx_by_cls.setdefault(c, []).append(i)
    train, val, test = [], [], []
    for c, idxs in idx_by_cls.items():
        idxs = np.array(idxs)
        rng.shuffle(idxs)
        n_c = len(idxs)
        ntr = int(round(train_frac * n_c))
        nval = int(round(val_frac * n_c))
        train.extend(idxs[:ntr].tolist())
        val.extend(idxs[ntr:ntr + nval].tolist())
        test.extend(idxs[ntr + nval:].tolist())
    return train, val, test


def build_datasets(root, csv_path=None, limit=None, mode='mlp',
                   stats_path='dem_net/stats.json',
                   train_frac=0.7, val_frac=0.15, seed=42, **ds_kwargs):
    """Discover events, split by event, build train/val/test datasets."""
    events = discover_events(root)
    if limit:
        events = events[:limit]

    cls_map = flare_classes_csv(csv_path)
    classes = [cls_map.get((e[0], e[1]), 'U') for e in events]

    if not os.path.exists(stats_path):
        compute_stats(root, events, stats_path)

    tr, va, te = stratified_split(len(events), classes,
                                  train_frac, val_frac, seed)
    make = lambda idxs: SolarDBDEMDataset([events[i] for i in idxs],
                                          mode=mode, stats_path=stats_path,
                                          **ds_kwargs)
    return make(tr), make(va), make(te), {'train': tr, 'val': va, 'test': te}
