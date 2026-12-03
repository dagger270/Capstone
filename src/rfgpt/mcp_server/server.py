"""MCP server wiring.

Exposes the tools in tools.py over the Model Context Protocol so an LLM client can
call them. Requires the `mcp` package (pip install "mcp>=1.0"); the tool logic in
tools.py is importable and testable without it.

Run:
    python -m rfgpt.mcp_server.server            # or: rfgpt-mcp
"""
from __future__ import annotations

import os

from ..classifier.infer import Classifier
from ..knowledge.rag import KnowledgeBase
from . import tools
from .tools import ToolContext


def build_context() -> ToolContext:
    weights = os.environ.get("RFGPT_WEIGHTS", "model_weights/resnet1d.pt")
    kb_dir = os.environ.get("RFGPT_KB_DIR", "docs")
    return ToolContext(
        classifier=Classifier(weights_path=weights),
        knowledge=KnowledgeBase.from_directory(kb_dir),
    )


def main() -> None:
    try:
        from mcp.server.fastmcp import FastMCP
    except ImportError as exc:  # pragma: no cover
        raise SystemExit(
            "The 'mcp' package is required to run the server. Install it with "
            "`pip install \"mcp>=1.0\"`. (Tool logic in tools.py can be used "
            "directly without it.)"
        ) from exc

    ctx = build_context()
    app = FastMCP("rf-gpt")

    @app.tool()
    def register_capture(capture_id: str, path: str, fs: float, center_freq_hz: float) -> dict:
        """Register a saved IQ (.cf32) file for classification."""
        return tools.register_capture(ctx, capture_id, path, fs, center_freq_hz)

    @app.tool()
    def classify_capture(capture_id: str) -> dict:
        """Classify the signals in a registered capture."""
        return tools.classify_capture_tool(ctx, capture_id=capture_id)

    @app.tool()
    def query_signal_metadata(signal_id: str) -> dict:
        """Look up protocol / emitter / threat metadata for a detected signal."""
        return tools.query_signal_metadata(ctx, signal_id)

    @app.tool()
    def scan_spectrum(freq_start_hz: float, freq_stop_hz: float) -> dict:
        """Summarize occupancy across recent detections in a frequency range."""
        return tools.scan_spectrum(ctx, freq_start_hz, freq_stop_hz)

    @app.tool()
    def list_recent_detections(window_s: float | None = None) -> dict:
        """Return the recent detection log."""
        return tools.list_recent_detections(ctx, window_s)

    @app.tool()
    def query_rf_knowledge(question: str) -> dict:
        """Answer an RF question from the knowledge base, with citations."""
        return tools.query_rf_knowledge(ctx, question)

    @app.tool()
    def recommend_response(signal_id: str, rationale: str) -> dict:
        """Record an operator-facing recommendation. Does not transmit (out of scope)."""
        return tools.recommend_response(ctx, signal_id, rationale)

    app.run()


if __name__ == "__main__":
    main()
