# RF-GPT

A reference implementation of an RF sensing-and-reasoning pipeline: capture radio
with a software-defined radio (SDR), classify signals with a machine-learning model,
expose the results to a large language model (LLM) through a Model Context Protocol
(MCP) server, and present an operator with AI-assisted analysis and a **human-gated**
electronic-attack recommendation.

This repository accompanies the paper *RF-GPT: System Architecture and Methodology*
and implements the components described in its Section III. It is a **capstone
reference scaffold**, not a finished weapon system: the real-time receive and
classification path is functional, and the transmit ("prosecution") path is a
deliberately non-transmitting, safety-gated stub (see `docs/safety.md`).

> ⚠️ **Read `docs/safety.md` before doing anything with a transmitter.** Transmitting
> or jamming on live spectrum without authorization is illegal. The transmit path in
> this repo does not emit and must only be enabled under an approved spectrum
> authorization inside a conducted or enclosed (anechoic/Faraday) test environment.

## Architecture

```
RF Source / SDR  ->  Preprocess + Classifier  ->  MCP Server  ->  LLM Interface  ->  Operator (gated)
     (HackRF)        (STFT spectrogram, 1D CNN)   (typed tools)    (reasoning)       (authorizes action)
   |________________ real-time path, no LLM _________________|   |____ decision-support, human timescale ____|
```

The central design rule: **the LLM is never in the real-time signal loop.** The fast
path (capture + classify) runs on millisecond timescales and emits structured
detections. The LLM consumes those detections through the MCP server and reasons at
human timescales. Any prosecution action is staged and requires explicit operator
authorization.

## Repository layout

```
src/rfgpt/
  capture/       SDR capture (HackRF via SoapySDR) and IQ file I/O
  preprocess/    per-frame IQ normalization and STFT spectrograms
  classifier/    1D-ResNet model, RadioML dataset loader, training, inference
  mcp_server/    MCP server exposing the paper's tool schemas
  llm/           minimal LLM orchestration loop over the MCP tools
  knowledge/     RAG stub over the RF knowledge base in docs/
  prosecution/   SAFETY-GATED controller (stages only; never transmits)
  ui/            minimal operator console
scripts/         runnable demos (capture, spectrogram, serve)
tests/           unit tests for the dependency-light parts
config/          example configuration
data/            datasets are NOT committed; see "Datasets" below
docs/            architecture notes and the safety policy
```

## Quick start

```bash
# 1. Create an environment (Python 3.10+)
python -m venv .venv && source .venv/bin/activate
pip install -e .            # installs the package and core deps

# 2. Make a spectrogram from a synthetic signal (no hardware, no GPU)
python scripts/make_spectrogram.py --demo

# 3. Start the MCP server (serves the typed tools; uses a stub classifier
#    until you train a real one)
python scripts/run_mcp_server.py
```

SDR capture (step with hardware) and classifier training (step with a GPU) are
optional and gated behind extra dependencies — see `pyproject`/`requirements.txt`
extras `[sdr]` and `[ml]`.

## Build order (recommended)

Build and verify one stage before adding the next:

1. **Capture** — get the HackRF to record a signal you generate yourself and save it
   to an IQ file (`scripts/capture_demo.py`). Proves you can receive.
2. **Preprocess** — turn a capture into a spectrogram and look at it
   (`scripts/make_spectrogram.py`).
3. **Classify** — train the 1D-ResNet on RadioML offline and classify a capture
   (`rfgpt.classifier.train`, then `rfgpt.classifier.infer`).
4. **MCP** — expose the classifier through the MCP server so the LLM can call it.
5. **LLM** — connect the orchestrator so the model reasons over detections.
6. **Prosecution** — only in an authorized, enclosed setup, and only after the above
   work end-to-end.

## Datasets

Datasets are not stored in git. Download them separately:

- **RadioML 2018.01A** — modulation-recognition IQ frames. Register and download from
  DeepSig, then point `config/config.yaml: data.radioml_path` at the `.hdf5` file.
- **TorchSig** — synthetic wideband scenes. Install the `torchsig` package and use its
  generators (see `src/rfgpt/classifier/dataset.py` for the expected format).
- **Your own captures** — record with `scripts/capture_demo.py` into `data/captures/`.

## Status of each component

| Component | State |
| --- | --- |
| IQ file I/O, normalization, STFT spectrogram | Functional (numpy/scipy) |
| 1D-ResNet model + training + inference | Functional (needs PyTorch + data) |
| RadioML loader + stratified split | Functional (needs the dataset) |
| HackRF capture | Functional (needs hardware + SoapySDR) |
| MCP server + tool schemas | Functional (stub classifier until trained) |
| LLM orchestrator | Functional (pluggable; needs an LLM endpoint) |
| RAG knowledge base | Minimal stub |
| Prosecution / transmit | **Non-transmitting safety stub by design** |
| Operator UI | Minimal stub |

## License

MIT — see `LICENSE`. The authors of the original RF-GPT paper (Zou et al., 2026,
arXiv:2602.14833) released no code; this is an independent reimplementation of the
architecture they describe.
