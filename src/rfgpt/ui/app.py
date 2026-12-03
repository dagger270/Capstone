"""Minimal operator console (Streamlit).

Run:  streamlit run src/rfgpt/ui/app.py

Shows the detection list and an LLM analyst pane. The prosecution panel from the
paper is intentionally absent in this repository (electronic attack is out of
scope; see docs/safety.md).
"""
from __future__ import annotations

import os


def main() -> None:
    try:
        import streamlit as st
    except ImportError:
        raise SystemExit("Install the UI extra: pip install 'streamlit>=1.30'")

    from rfgpt.classifier.infer import Classifier
    from rfgpt.knowledge.rag import KnowledgeBase
    from rfgpt.llm.orchestrator import Orchestrator
    from rfgpt.mcp_server.tools import ToolContext, register_capture

    st.set_page_config(page_title="RF-GPT operator console", layout="wide")
    st.title("RF-GPT operator console")
    st.caption("Capture -> classify -> reason. No transmit/jamming in this build.")

    if "ctx" not in st.session_state:
        st.session_state.ctx = ToolContext(
            classifier=Classifier(weights_path=os.environ.get("RFGPT_WEIGHTS", "model_weights/resnet1d.pt")),
            knowledge=KnowledgeBase.from_directory("docs"),
        )
    ctx = st.session_state.ctx

    with st.sidebar:
        st.header("Register a capture")
        cap_id = st.text_input("capture_id", "cap1")
        path = st.text_input("IQ file (.cf32)", "data/captures/demo.cf32")
        fs = st.number_input("sample rate (Hz)", value=20_000_000.0, step=1e6, format="%.0f")
        fc = st.number_input("center freq (Hz)", value=2_400_000_000.0, step=1e6, format="%.0f")
        if st.button("Register + classify"):
            try:
                register_capture(ctx, cap_id, path, fs, fc)
                Orchestrator(ctx).analyze_capture(cap_id)
                st.success(f"classified {cap_id}")
            except Exception as exc:  # noqa: BLE001
                st.error(str(exc))

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Detections")
        st.dataframe(ctx.recent[-100:] or [{"info": "no detections yet"}])
    with col2:
        st.subheader("LLM analyst")
        q = st.text_input("Ask about the current picture", "Summarize what is present.")
        if st.button("Analyze") and ctx.captures:
            last = list(ctx.captures)[-1]
            out = Orchestrator(ctx).analyze_capture(last, question=q)
            st.write(out["analysis"])


if __name__ == "__main__":
    main()
