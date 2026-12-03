"""Tests for the dependency-light preprocessing (numpy/scipy only)."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from rfgpt.preprocess import iq_to_spectrogram, normalize_iq, SpectrogramConfig
from rfgpt.capture.iq_io import read_iq, write_iq


def _demo_iq(n=4096, fs=20e6):
    t = np.arange(n) / fs
    return (np.exp(2j * np.pi * 2e6 * t)
            + 0.05 * (np.random.randn(n) + 1j * np.random.randn(n))).astype(np.complex64)


def test_normalize_unit_power():
    iq = _demo_iq() * 7.3
    out = normalize_iq(iq)
    assert abs(np.mean(np.abs(out) ** 2) - 1.0) < 1e-3
    assert abs(np.mean(out)) < 1e-2


def test_spectrogram_shape_and_range():
    spec = iq_to_spectrogram(_demo_iq(), fs=20e6, config=SpectrogramConfig(out_size=128))
    assert spec.shape == (128, 128)
    assert spec.dtype == np.float32
    assert 0.0 <= spec.min() <= spec.max() <= 1.0


def test_iq_roundtrip(tmp_path):
    iq = _demo_iq(1024)
    p = tmp_path / "x.cf32"
    write_iq(p, iq)
    back = read_iq(p)
    assert back.shape == iq.shape
    assert np.allclose(back, iq, atol=1e-6)
