"""Tests for the MCP tool logic using the stub classifier (no torch, no hardware)."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from rfgpt.capture.iq_io import write_iq
from rfgpt.classifier.infer import Classifier
from rfgpt.knowledge.rag import KnowledgeBase
from rfgpt.mcp_server import tools
from rfgpt.mcp_server.tools import ToolContext


def _ctx(tmp_path):
    return ToolContext(
        classifier=Classifier(weights_path=None),       # forces stub
        knowledge=KnowledgeBase([("doc.md", "QPSK is a digital modulation used widely.")]),
    )


def _register_demo(ctx, tmp_path):
    n, fs = 4096, 20e6
    t = np.arange(n) / fs
    iq = (np.exp(2j * np.pi * 2e6 * t) + 0.05 * np.random.randn(n)).astype(np.complex64)
    p = tmp_path / "demo.cf32"
    write_iq(p, iq)
    tools.register_capture(ctx, "demo", str(p), fs, center_freq_hz=2.45e9)
    return fs


def test_classify_and_log(tmp_path):
    ctx = _ctx(tmp_path)
    _register_demo(ctx, tmp_path)
    res = tools.classify_capture_tool(ctx, capture_id="demo")
    assert res["signals"], "should produce at least one detection"
    assert res["model_version"] == "stub-0"
    assert all("signal_id" in s and "class" in s for s in res["signals"])
    assert ctx.recent, "detections should be logged"


def test_metadata_and_recommend_no_transmit(tmp_path):
    ctx = _ctx(tmp_path)
    _register_demo(ctx, tmp_path)
    sid = tools.classify_capture_tool(ctx, capture_id="demo")["signals"][0]["signal_id"]
    meta = tools.query_signal_metadata(ctx, sid)
    assert meta["signal_id"] == sid
    rec = tools.recommend_response(ctx, sid, rationale="test")
    assert rec["transmit"] is False   # the repo never transmits


def test_knowledge_query(tmp_path):
    ctx = _ctx(tmp_path)
    out = tools.query_rf_knowledge(ctx, "what is QPSK")
    assert out["citations"]
    assert "QPSK" in out["answer"]
