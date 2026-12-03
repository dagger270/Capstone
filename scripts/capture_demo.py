"""Capture a short IQ recording from a HackRF (receive only).

    python scripts/capture_demo.py --freq 2.45e9 --rate 20e6 --secs 1 \
        --out data/captures/mycap.cf32

Requires SoapySDR + HackRF (README [sdr] extra). Without hardware, use
make_spectrogram.py --demo to generate a synthetic capture instead.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--freq", type=float, required=True, help="center frequency (Hz)")
    ap.add_argument("--rate", type=float, default=20e6, help="sample rate (Hz)")
    ap.add_argument("--secs", type=float, default=1.0, help="duration (s)")
    ap.add_argument("--gain", type=float, default=32.0, help="RX gain (dB)")
    ap.add_argument("--out", default="data/captures/capture.cf32")
    args = ap.parse_args()

    from rfgpt.capture.hackrf_capture import capture_to_file

    path = capture_to_file(args.out, args.freq, args.rate, args.secs, gain_db=args.gain)
    print(f"wrote capture -> {path}")


if __name__ == "__main__":
    main()
