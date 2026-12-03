# Architecture

This document mirrors Section III of the paper and maps each stage to the code.

## The two-path principle

The system separates a **real-time signal path** from a **latency-tolerant reasoning
path**. No language model sits in the real-time loop: the classifier emits structured
detections, and the LLM reasons over those detections through the MCP server.

```
RF Source / SDR  ->  Preprocess + Classifier  ->  MCP Server  ->  LLM Interface  ->  Operator (gated)
     (HackRF)        (STFT spectrogram, 1D CNN)   (typed tools)    (reasoning)       (recommendation only)
   |________________ real-time path, no LLM _________________|   |____ decision-support, human timescale ____|
```

## Stage to module map

| Stage | Module | Notes |
| --- | --- | --- |
| RF source / SDR | `rfgpt.capture.hackrf_capture`, `rfgpt.capture.iq_io` | Receive only |
| Preprocess | `rfgpt.preprocess.normalize`, `rfgpt.preprocess.spectrogram` | numpy/scipy only |
| Classifier (fast path) | `rfgpt.classifier.model` (1D-ResNet) | IQ in, class out |
| Classifier training | `rfgpt.classifier.train`, `rfgpt.classifier.dataset` | RadioML 2018.01A |
| Inference | `rfgpt.classifier.infer` | stub until trained |
| MCP server | `rfgpt.mcp_server.server`, `rfgpt.mcp_server.tools` | typed tools |
| Knowledge base (RAG) | `rfgpt.knowledge.rag` | grounds the LLM |
| LLM interface | `rfgpt.llm.orchestrator` | dry-run or OpenAI-compatible |
| Operator console | `rfgpt.ui.app` | Streamlit stub |
| Electronic attack | — | out of scope (see safety.md) |

## Tool surface (MCP)

Covers the paper's Section III-C schemas, minus any transmit action:

- `register_capture(capture_id, path, fs, center_freq_hz)`
- `classify_capture(capture_id)` -> `{ signals: [...], model_version }`
- `query_signal_metadata(signal_id)` -> protocol / emitter / threat info
- `scan_spectrum(freq_start_hz, freq_stop_hz)` -> occupancy summary
- `list_recent_detections(window_s)` -> rolling detection log
- `query_rf_knowledge(question)` -> grounded answer + citations
- `recommend_response(signal_id, rationale)` -> operator recommendation, `transmit: false`

## Rich path (optional, future)

The paper's spectrogram vision-language model (RF-GPT proper) is the "rich path."
This repo ships the fast 1D-CNN path and the spectrogram front end it would use; the
VLM fine-tuning is left as the reproduction exercise described in the paper's
Section III-E.
