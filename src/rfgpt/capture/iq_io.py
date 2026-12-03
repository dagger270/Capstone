"""Read and write interleaved complex-float32 (.cf32) IQ files.

This is the common "fc32" / "cf32" format used by GNU Radio, SoapySDR and many
SDR tools: interleaved float32 pairs [I0, Q0, I1, Q1, ...].
"""
from __future__ import annotations

from pathlib import Path

import numpy as np


def write_iq(path: str | Path, iq: np.ndarray) -> None:
    """Write a complex IQ array to an interleaved float32 file."""
    iq = np.asarray(iq).astype(np.complex64)
    interleaved = np.empty(iq.size * 2, dtype=np.float32)
    interleaved[0::2] = iq.real
    interleaved[1::2] = iq.imag
    interleaved.tofile(str(path))


def read_iq(path: str | Path, count: int | None = None, offset: int = 0) -> np.ndarray:
    """Read an interleaved float32 IQ file into a complex64 array.

    Parameters
    ----------
    path : str | Path
    count : int, optional
        Number of complex samples to read (None = all).
    offset : int
        Number of complex samples to skip from the start.
    """
    n_floats = -1 if count is None else count * 2
    raw = np.fromfile(str(path), dtype=np.float32, count=n_floats, offset=offset * 2 * 4)
    if raw.size % 2 != 0:
        raw = raw[:-1]
    return (raw[0::2] + 1j * raw[1::2]).astype(np.complex64)
