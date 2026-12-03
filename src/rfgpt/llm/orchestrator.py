"""Minimal LLM orchestration loop.

Paper Section III-C: the LLM consumes *structured detections* (never raw IQ),
reasons over them, cites classifier confidence and knowledge-base passages, and
produces an operator-facing analysis. This repository stops at analysis and
recommendation; it issues no transmit/jamming action.

The LLM backend is pluggable:
  - "dry-run" (default): assembles and returns the prompt/context without calling a
    model, so you can run the whole pipeline with no API key.
  - "openai": calls an OpenAI-compatible chat endpoint via httpx (set RFGPT_LLM_URL
    and RFGPT_LLM_KEY). Works with hosted APIs or a local server (e.g. vLLM/Ollama).
"""
from __future__ import annotations

import json
import os

from ..mcp_server.tools import (
    ToolContext,
    classify_capture_tool,
    list_recent_detections,
    query_rf_knowledge,
    query_signal_metadata,
)

SYSTEM_PROMPT = """You are an RF electronic-warfare decision-support assistant.
You receive STRUCTURED signal detections (class, confidence, frequency, bandwidth,
SNR), never raw IQ. Rules:
- Base every statement on the tool outputs provided. Do not invent signal identities
  the tools did not return.
- Cite the classifier confidence and any knowledge-base passage you rely on.
- You may analyze and recommend, but you must not request or imply any transmission
  or jamming action; electronic attack is handled by separate, human-authorized
  systems outside your control.
- Prefer a short, operator-readable summary: what is present, how confident, and what
  warrants a human's attention."""


class Orchestrator:
    def __init__(self, ctx: ToolContext, backend: str | None = None):
        self.ctx = ctx
        self.backend = backend or os.environ.get("RFGPT_LLM_BACKEND", "dry-run")

    def analyze_capture(self, capture_id: str, question: str | None = None) -> dict:
        """Classify a registered capture and produce an LLM analysis of it."""
        result = classify_capture_tool(self.ctx, capture_id=capture_id)
        recent = list_recent_detections(self.ctx, window_s=None)

        # Ground the top class in the knowledge base.
        kb = {}
        if result["signals"]:
            top = max(result["signals"], key=lambda s: s["confidence"])
            kb = query_rf_knowledge(self.ctx, f"What is {top['class']} and how is it used?")

        context = {
            "detections": result["signals"],
            "model_version": result["model_version"],
            "recent_total": recent["total"],
            "knowledge": kb,
            "operator_question": question or "Summarize the current RF picture.",
        }
        prompt = self._compose_prompt(context)
        answer = self._run_llm(prompt)
        return {"analysis": answer, "context": context}

    def explain_signal(self, signal_id: str) -> dict:
        meta = query_signal_metadata(self.ctx, signal_id)
        prompt = self._compose_prompt({"signal_metadata": meta,
                                       "operator_question": f"Explain signal {signal_id}."})
        return {"analysis": self._run_llm(prompt), "metadata": meta}

    # --- prompt + backend ---

    def _compose_prompt(self, context: dict) -> list[dict]:
        return [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": json.dumps(context, indent=2)},
        ]

    def _run_llm(self, messages: list[dict]) -> str:
        if self.backend == "dry-run":
            return ("[dry-run] No LLM backend configured. The model would receive the "
                    "system prompt and this structured context:\n"
                    + messages[-1]["content"])
        if self.backend == "openai":
            return self._run_openai(messages)
        raise ValueError(f"unknown LLM backend: {self.backend}")

    def _run_openai(self, messages: list[dict]) -> str:  # pragma: no cover - needs endpoint
        import httpx

        url = os.environ.get("RFGPT_LLM_URL", "https://api.openai.com/v1/chat/completions")
        key = os.environ.get("RFGPT_LLM_KEY", "")
        model = os.environ.get("RFGPT_LLM_MODEL", "gpt-4o-mini")
        resp = httpx.post(
            url,
            headers={"Authorization": f"Bearer {key}"},
            json={"model": model, "messages": messages, "temperature": 0.2},
            timeout=60,
        )
        resp.raise_for_status()
        return resp.json()["choices"][0]["message"]["content"]
