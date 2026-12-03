"""Inference: load a trained model and classify IQ frames or a capture.

Used by the MCP server's `classify_capture` tool. Falls back to a deterministic
stub classifier when no trained weights are present, so the full pipeline can be
exercised before training finishes.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np

from ..preprocess.normalize import normalize_iq

FRAME_LEN = 1024


@dataclass
class Detection:
    cls: str
    confidence: float
    center_freq_hz: float
    bandwidth_hz: float
    snr_db: float
    start_time: float
    duration_s: float

    def as_dict(self) -> dict:
        d = asdict(self)
        d["class"] = d.pop("cls")   # match the paper's JSON schema
        return d


class Classifier:
    def __init__(self, weights_path: str | None = None, device: str | None = None):
        self.weights_path = weights_path
        self._model = None
        self._classes = None
        self._device = device
        if weights_path and Path(weights_path).exists():
            self._load(weights_path)

    def _load(self, weights_path: str) -> None:
        import torch
        from .model import build_model

        ckpt = torch.load(weights_path, map_location="cpu")
        self._classes = ckpt["classes"]
        self._device = self._device or ("cuda" if torch.cuda.is_available() else "cpu")
        model = build_model(len(self._classes))
        model.load_state_dict(ckpt["state_dict"])
        model.eval().to(self._device)
        self._model = model

    @property
    def is_stub(self) -> bool:
        return self._model is None

    def classify_frame(self, iq: np.ndarray) -> tuple[str, float]:
        """Classify one IQ frame; returns (class_name, confidence)."""
        iq = normalize_iq(iq[:FRAME_LEN])
        if self._model is None:
            return self._stub_classify(iq)

        import torch

        x = np.stack([iq.real, iq.imag], axis=0).astype("float32")[None, ...]
        with torch.no_grad():
            logits = self._model(torch.from_numpy(x).to(self._device))
            probs = torch.softmax(logits, dim=1)[0].cpu().numpy()
        k = int(probs.argmax())
        return self._classes[k], float(probs[k])

    @staticmethod
    def _stub_classify(iq: np.ndarray) -> tuple[str, float]:
        """Deterministic placeholder: label by rough spectral occupancy.

        NOT a real classifier - it only lets the pipeline run end-to-end before a
        model is trained. Replace by training with rfgpt.classifier.train.
        """
        spec = np.abs(np.fft.fftshift(np.fft.fft(iq)))
        occupancy = float((spec > 0.2 * spec.max()).mean())
        label = "wideband-unknown" if occupancy > 0.4 else "narrowband-unknown"
        return label, 0.0


def classify_capture(
    iq: np.ndarray,
    fs: float,
    center_freq_hz: float,
    classifier: Classifier,
    *,
    hop: int = FRAME_LEN,
) -> list[Detection]:
    """Slide over a capture in frames and return per-frame detections.

    A production system would first channelize/detect bursts; this simple framing
    is enough to drive the MCP tools and the UI.
    """
    detections: list[Detection] = []
    n = len(iq)
    for start in range(0, max(1, n - FRAME_LEN + 1), hop):
        frame = iq[start : start + FRAME_LEN]
        if len(frame) < FRAME_LEN:
            break
        cls, conf = classifier.classify_frame(frame)
        detections.append(
            Detection(
                cls=cls,
                confidence=round(conf, 4),
                center_freq_hz=center_freq_hz,
                bandwidth_hz=fs,                 # placeholder: full captured span
                snr_db=_estimate_snr_db(frame),
                start_time=start / fs,
                duration_s=FRAME_LEN / fs,
            )
        )
    return detections


def _estimate_snr_db(iq: np.ndarray) -> float:
    """Rough SNR estimate from the magnitude distribution (signal vs noise floor)."""
    mag2 = np.abs(iq) ** 2
    noise = np.percentile(mag2, 10) + 1e-12
    signal = np.percentile(mag2, 90)
    return float(round(10 * np.log10(signal / noise), 1))
