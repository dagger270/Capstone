"""Tool implementations behind the MCP server.

These are plain Python functions (no MCP dependency) so they can be unit-tested
directly. server.py wraps them as MCP tools. The schemas follow paper Section III-C,
covering the pipeline *up to* electronic attack. There is intentionally no transmit
or jamming tool in this repository (see docs/safety.md); the furthest tool is
`recommend_response`, which returns an operator-facing recommendation only.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..capture.iq_io import read_iq
from ..classifier.infer import Classifier, classify_capture
from ..knowledge.rag import KnowledgeBase


@dataclass
class ToolContext:
    """Shared state for a server session."""

    classifier: Classifier
    knowledge: KnowledgeBase
    recent: list[dict] = field(default_factory=list)   # rolling detection log
    captures: dict[str, dict] = field(default_factory=dict)
    max_recent: int = 500

    def remember(self, detections: list[dict]) -> None:
        self.recent.extend(detections)
        if len(self.recent) > self.max_recent:
            self.recent = self.recent[-self.max_recent :]


# --- Signal metadata library (stub; replace with your threat/emitter library) ---
_SIGNAL_LIBRARY = {
    "FM": {"protocol": "analog FM", "typical_use": "broadcast / voice", "threat_refs": []},
    "GMSK": {"protocol": "GMSK", "typical_use": "GSM, some telemetry", "threat_refs": []},
    "QPSK": {"protocol": "QPSK", "typical_use": "many digital links", "threat_refs": []},
    "BPSK": {"protocol": "BPSK", "typical_use": "low-rate telemetry, beacons", "threat_refs": []},
}


def classify_capture_tool(
    ctx: ToolContext,
    capture_id: str | None = None,
    center_freq_hz: float | None = None,
    span_hz: float | None = None,
    duration_s: float | None = None,
    fs: float | None = None,
) -> dict:
    """classify_capture(...) -> { signals: [...], model_version }.

    Either pass a `capture_id` previously registered via `register_capture`, or a
    live-capture request {center_freq_hz, span_hz, duration_s} if SDR hardware is
    attached. This reference build classifies registered IQ files.
    """
    if capture_id is None:
        raise ValueError(
            "Live capture requires SDR hardware. Register an IQ file first with "
            "register_capture(capture_id, path, fs, center_freq_hz)."
        )
    if capture_id not in ctx.captures:
        raise KeyError(f"unknown capture_id: {capture_id}")

    meta = ctx.captures[capture_id]
    iq = read_iq(meta["path"])
    dets = classify_capture(
        iq,
        fs=meta["fs"],
        center_freq_hz=meta["center_freq_hz"],
        classifier=ctx.classifier,
    )
    signals = [d.as_dict() for d in dets]
    for i, s in enumerate(signals):
        s["signal_id"] = f"{capture_id}:{i}"
    ctx.remember(signals)
    model_version = "stub-0" if ctx.classifier.is_stub else Path(
        ctx.classifier.weights_path or "model"
    ).name
    return {"signals": signals, "model_version": model_version}


def register_capture(
    ctx: ToolContext,
    capture_id: str,
    path: str,
    fs: float,
    center_freq_hz: float,
) -> dict:
    """Register a saved IQ file so classify_capture can operate on it."""
    if not Path(path).exists():
        raise FileNotFoundError(path)
    ctx.captures[capture_id] = {"path": path, "fs": fs, "center_freq_hz": center_freq_hz}
    return {"capture_id": capture_id, "registered": True}


def query_signal_metadata(ctx: ToolContext, signal_id: str) -> dict:
    """query_signal_metadata(signal_id) -> emitter/protocol/threat info."""
    det = next((d for d in ctx.recent if d.get("signal_id") == signal_id), None)
    if det is None:
        raise KeyError(f"unknown signal_id: {signal_id}")
    cls = det["class"]
    lib = _SIGNAL_LIBRARY.get(cls, {"protocol": "unknown", "typical_use": "unknown", "threat_refs": []})
    history = [d for d in ctx.recent if d.get("class") == cls]
    return {
        "signal_id": signal_id,
        "class": cls,
        "emitter_match": lib["protocol"],
        "protocol": lib["protocol"],
        "typical_use": lib["typical_use"],
        "threat_refs": lib["threat_refs"],
        "history_count": len(history),
    }


def scan_spectrum(ctx: ToolContext, freq_start_hz: float, freq_stop_hz: float) -> dict:
    """scan_spectrum(...) -> coarse occupancy summary over recent detections."""
    in_band = [
        d for d in ctx.recent
        if freq_start_hz <= d["center_freq_hz"] <= freq_stop_hz
    ]
    classes = sorted({d["class"] for d in in_band})
    return {
        "freq_start_hz": freq_start_hz,
        "freq_stop_hz": freq_stop_hz,
        "n_detections": len(in_band),
        "classes_present": classes,
    }


def list_recent_detections(ctx: ToolContext, window_s: float | None = None) -> dict:
    """list_recent_detections(window_s) -> recent detection log (summarized)."""
    dets = ctx.recent
    if window_s is not None:
        now = max((d["start_time"] for d in dets), default=0.0)
        dets = [d for d in dets if d["start_time"] >= now - window_s]
    return {"detections": dets[-100:], "total": len(ctx.recent)}


def query_rf_knowledge(ctx: ToolContext, question: str) -> dict:
    """query_rf_knowledge(question) -> grounded answer with citations."""
    return ctx.knowledge.query(question)


def recommend_response(ctx: ToolContext, signal_id: str, rationale: str) -> dict:
    """recommend_response(signal_id, rationale) -> operator-facing recommendation.

    BOUNDARY OF THIS REPOSITORY. This records a recommendation for a human operator
    and returns it. It does NOT stage, authorize, or perform any transmission or
    jamming. Electronic attack is out of scope here by design (docs/safety.md).
    """
    det = next((d for d in ctx.recent if d.get("signal_id") == signal_id), None)
    if det is None:
        raise KeyError(f"unknown signal_id: {signal_id}")
    return {
        "signal_id": signal_id,
        "class": det["class"],
        "confidence": det["confidence"],
        "recommendation": "flag_for_operator_review",
        "rationale": rationale,
        "transmit": False,
        "note": "Electronic attack is out of scope for this repository. Any response "
                "action requires separate, authorized, human-controlled systems.",
        "logged_at": time.time(),
    }
