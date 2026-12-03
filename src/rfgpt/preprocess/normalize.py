"""Per-frame IQ normalization.

Paper Section III-A: "IQ frames are power-normalized per frame (zero-mean, unit
average power) to remove absolute-gain and automatic-gain-control variation."
"""
from __future__ import annotations

import numpy as np


def normalize_iq(iq: np.ndarray, *, remove_dc: bool = True) -> np.ndarray:
    """Normalize a complex IQ frame to zero mean and unit average power.

    Parameters
    ----------
    iq : np.ndarray
        Complex-valued array of IQ samples (dtype complex64/complex128).
    remove_dc : bool
        Subtract the mean (DC offset) before scaling. Default True.

    Returns
    -------
    np.ndarray
        complex64 array with mean ~0 and mean power ~1.
    """
    iq = np.asarray(iq)
    if not np.iscomplexobj(iq):
        raise TypeError("normalize_iq expects a complex IQ array")

    iq = iq.astype(np.complex64)
    if remove_dc:
        iq = iq - iq.mean()

    power = np.mean(np.abs(iq) ** 2)
    if power > 0:
        iq = iq / np.sqrt(power)
    return iq.astype(np.complex64)
