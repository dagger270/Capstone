"""End-to-end dry run with no hardware, no GPU, no API key.

Generates a synthetic capture, registers it, classifies it (stub classifier until
you train one), and runs the LLM orchestrator in dry-run mode so you can see the
structured context the model would reason over.

    python scripts/demo_pipeline.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from rfgpt.capture.iq_io import write_iq  # noqa: E402
from rfgpt.classifier.infer import Classifier  # noqa: E402
from rfgpt.knowledge.rag import KnowledgeBase  # noqa: E402
from rfgpt.llm.orchestrator import Orchestrator  # noqa: E402
from rfgpt.mcp_server.tools import ToolContext, register_capture  # noqa: E402


def main() -> None:
    fs = 20e6
    n = 4096
    t = np.arange(n) / fs
    iq = (np.exp(2j * np.pi * 2e6 * t)
          + 0.1 * (np.random.randn(n) + 1j * np.random.randn(n))).astype(np.complex64)
    Path("data/captures").mkdir(parents=True, exist_ok=True)
    write_iq("data/captures/demo.cf32", iq)

    ctx = ToolContext(
        classifier=Classifier(weights_path="model_weights/resnet1d.pt"),  # stub if absent
        knowledge=KnowledgeBase.from_directory("docs"),
    )
    register_capture(ctx, "demo", "data/captures/demo.cf32", fs, center_freq_hz=2.45e9)

    out = Orchestrator(ctx, backend="dry-run").analyze_capture(
        "demo", question="What is present and what needs a human look?"
    )

    print("=== detections ===")
    for d in out["context"]["detections"][:5]:
        print(f"  {d['signal_id']}: {d['class']}  conf={d['confidence']}  "
              f"snr={d['snr_db']}dB  f0={d['center_freq_hz']/1e9:.3f}GHz")
    print(f"  (classifier: {out['context']['model_version']})")
    print("\n=== LLM analysis (dry-run) ===")
    print(out["analysis"][:600])


if __name__ == "__main__":
    main()
