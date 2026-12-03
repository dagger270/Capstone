"""HackRF receive capture via SoapySDR.

Receive-only. This module never configures or enables the transmit path.

Requires system SoapySDR with the HackRF driver. Install notes (README/[sdr]):
  - Linux:  apt install soapysdr-module-hackrf python3-soapysdr
  - macOS:  brew install soapysdr hackrf
If SoapySDR is not importable, `capture_to_file` raises a clear error and the rest
of the pipeline (which works from saved IQ files) is unaffected.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .iq_io import write_iq


def capture(
    center_freq_hz: float,
    sample_rate_hz: float = 20e6,
    duration_s: float = 1.0,
    *,
    gain_db: float = 32.0,
    device_args: str = "driver=hackrf",
) -> np.ndarray:
    """Capture IQ from a HackRF and return a complex64 array.

    Raises
    ------
    RuntimeError
        If SoapySDR (or the HackRF driver) is unavailable.
    """
    try:
        import SoapySDR
        from SoapySDR import SOAPY_SDR_RX, SOAPY_SDR_CF32
    except ImportError as exc:  # pragma: no cover - hardware path
        raise RuntimeError(
            "SoapySDR is not available. Install the SoapySDR HackRF module "
            "(see README [sdr] extra). The rest of the pipeline works from "
            "saved .cf32 IQ files without hardware."
        ) from exc

    sdr = SoapySDR.Device(device_args)
    sdr.setSampleRate(SOAPY_SDR_RX, 0, sample_rate_hz)
    sdr.setFrequency(SOAPY_SDR_RX, 0, center_freq_hz)
    sdr.setGain(SOAPY_SDR_RX, 0, gain_db)

    n_samples = int(sample_rate_hz * duration_s)
    buff = np.empty(n_samples, dtype=np.complex64)

    stream = sdr.setupStream(SOAPY_SDR_RX, SOAPY_SDR_CF32)
    sdr.activateStream(stream)
    try:
        filled = 0
        chunk = np.empty(min(n_samples, 1 << 16), dtype=np.complex64)
        while filled < n_samples:
            want = min(chunk.size, n_samples - filled)
            sr = sdr.readStream(stream, [chunk[:want]], want)
            if sr.ret > 0:
                buff[filled : filled + sr.ret] = chunk[: sr.ret]
                filled += sr.ret
    finally:
        sdr.deactivateStream(stream)
        sdr.closeStream(stream)

    return buff[:filled]


def capture_to_file(
    path: str | Path,
    center_freq_hz: float,
    sample_rate_hz: float = 20e6,
    duration_s: float = 1.0,
    **kwargs,
) -> Path:
    """Capture and write to a .cf32 file; returns the path."""
    iq = capture(center_freq_hz, sample_rate_hz, duration_s, **kwargs)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    write_iq(path, iq)
    return path
