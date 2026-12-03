"""STFT magnitude spectrograms.

Paper Section III-A: "Spectrograms are computed by STFT (512-point FFT, Blackman
window, 50% overlap), log-scaled to dB, and resized to 512x512."

Only numpy/scipy are required, so this module runs with no GPU and no hardware.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import signal as sps


@dataclass(frozen=True)
class SpectrogramConfig:
    n_fft: int = 512
    overlap: float = 0.5          # fraction of n_fft
    window: str = "blackman"
    out_size: int = 512           # output is out_size x out_size
    ref_db_floor: float = -120.0  # clip floor in dB before scaling to [0, 1]


def _resize_2d(img: np.ndarray, out_h: int, out_w: int) -> np.ndarray:
    """Bilinear resize of a 2-D array without pulling in extra dependencies."""
    in_h, in_w = img.shape
    if (in_h, in_w) == (out_h, out_w):
        return img
    ys = np.linspace(0, in_h - 1, out_h)
    xs = np.linspace(0, in_w - 1, out_w)
    y0 = np.floor(ys).astype(int)
    x0 = np.floor(xs).astype(int)
    y1 = np.minimum(y0 + 1, in_h - 1)
    x1 = np.minimum(x0 + 1, in_w - 1)
    wy = (ys - y0)[:, None]
    wx = (xs - x0)[None, :]
    top = img[y0][:, x0] * (1 - wx) + img[y0][:, x1] * wx
    bot = img[y1][:, x0] * (1 - wx) + img[y1][:, x1] * wx
    return top * (1 - wy) + bot * wy


def iq_to_spectrogram(
    iq: np.ndarray,
    fs: float = 1.0,
    config: SpectrogramConfig | None = None,
) -> np.ndarray:
    """Convert a complex IQ frame to a normalized magnitude spectrogram image.

    Parameters
    ----------
    iq : np.ndarray
        Complex IQ samples.
    fs : float
        Sample rate in Hz (used only for axis scaling; the image is rate-agnostic).
    config : SpectrogramConfig, optional
        STFT and output settings.

    Returns
    -------
    np.ndarray
        float32 array of shape (out_size, out_size), values in [0, 1], where
        higher = more power. Frequency on the vertical axis, time on horizontal.
    """
    cfg = config or SpectrogramConfig()
    iq = np.asarray(iq).astype(np.complex64)
    noverlap = int(cfg.n_fft * cfg.overlap)

    f, t, zxx = sps.stft(
        iq,
        fs=fs,
        window=cfg.window,
        nperseg=cfg.n_fft,
        noverlap=noverlap,
        return_onesided=False,     # complex IQ -> keep full two-sided spectrum
        boundary=None,
        padded=False,
    )
    # Shift zero frequency to the centre so the image reads like a waterfall.
    zxx = np.fft.fftshift(zxx, axes=0)

    mag = np.abs(zxx)
    db = 20.0 * np.log10(mag + 1e-12)
    db = np.maximum(db, db.max() + cfg.ref_db_floor)  # clip a fixed dynamic range

    lo, hi = db.min(), db.max()
    img = (db - lo) / (hi - lo + 1e-12)                # scale to [0, 1]
    img = _resize_2d(img.astype(np.float32), cfg.out_size, cfg.out_size)
    return img.astype(np.float32)
