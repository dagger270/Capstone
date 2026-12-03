"""Turn an IQ file (or a synthetic demo signal) into a spectrogram.

Examples
--------
    python scripts/make_spectrogram.py --demo
    python scripts/make_spectrogram.py --iq data/captures/demo.cf32 --fs 20e6
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from rfgpt.preprocess import iq_to_spectrogram, normalize_iq  # noqa: E402
from rfgpt.capture.iq_io import read_iq, write_iq  # noqa: E402


def synth_demo(n: int = 8192, fs: float = 20e6) -> np.ndarray:
    """A simple two-tone-plus-noise signal for a visible spectrogram."""
    t = np.arange(n) / fs
    sig = np.exp(2j * np.pi * 1.5e6 * t) + 0.6 * np.exp(2j * np.pi * -3e6 * t)
    noise = (np.random.randn(n) + 1j * np.random.randn(n)) * 0.1
    return (sig + noise).astype(np.complex64)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--iq", help="input .cf32 IQ file")
    ap.add_argument("--fs", type=float, default=20e6, help="sample rate (Hz)")
    ap.add_argument("--demo", action="store_true", help="use a synthetic demo signal")
    ap.add_argument("--out", default="spectrogram.npy", help="output .npy (and .png if matplotlib present)")
    args = ap.parse_args()

    if args.demo:
        iq = synth_demo(fs=args.fs)
        Path("data/captures").mkdir(parents=True, exist_ok=True)
        write_iq("data/captures/demo.cf32", iq)
        print("wrote synthetic capture -> data/captures/demo.cf32")
    elif args.iq:
        iq = read_iq(args.iq)
    else:
        ap.error("pass --demo or --iq PATH")

    iq = normalize_iq(iq)
    spec = iq_to_spectrogram(iq, fs=args.fs)
    np.save(args.out, spec)
    print(f"spectrogram shape={spec.shape} range=[{spec.min():.3f},{spec.max():.3f}] -> {args.out}")

    try:
        import matplotlib.pyplot as plt

        png = Path(args.out).with_suffix(".png")
        plt.imsave(str(png), spec, cmap="viridis", origin="lower")
        print(f"preview image -> {png}")
    except ImportError:
        print("(install matplotlib to also write a .png preview)")


if __name__ == "__main__":
    main()
