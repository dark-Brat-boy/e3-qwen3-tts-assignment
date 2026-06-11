# Qwen3-TTS Integration

Integration of [Qwen3-TTS](https://github.com/QwenLM/Qwen3-TTS) with a pluggable Talker decoder backend, streaming audio synthesis, and a local Pipecat voice pipeline. This repository extends the stock Qwen3-TTS inference path to support optional CUDA megakernel acceleration and real-time audio chunk emission.

---

## Repository Structure

Main submission repository:

- https://github.com/dark-Brat-boy/e3-qwen3-tts-assignment

Modified Qwen3-TTS fork:

- https://github.com/dark-Brat-boy/Qwen3-TTS

Modified qwen_megakernel fork:

- https://github.com/dark-Brat-boy/qwen_megakernel

Notes:

- The main repository contains design documentation, integration notes, and project structure.
- The Qwen3-TTS fork contains the streaming TTS, Pipecat integration, and decoder backend abstraction work.
- The qwen_megakernel fork contains the megakernel integration and talker decoder backend implementation.

## 1. Project Overview

This project implements the e3/Contrario take-home assignment: replace the Qwen3-TTS Talker decoder inference hot path with a CUDA megakernel backend, add streaming TTS, and wire the result into a local Pipecat voice assistant.

**Goals:**

- **Decoder backend abstraction** — Swap the Talker decoder between a stock PyTorch layer loop and a CUDA megakernel without changing sub-talker, vocoder, or API surfaces.
- **Streaming TTS** — Emit PCM audio incrementally as codec frames are generated, rather than waiting for full utterance completion.
- **Pipecat integration** — Run an end-to-end local voice pipeline: microphone → STT → LLM → TTS → speaker.
- **Megakernel integration path** — Wire weight loading, KV-cache synchronization, and continuous-embedding decode into the Talker generation loop (hardware validation pending).

**Repository layout:**

| Path                           | Description                                                                       |
| ------------------------------ | --------------------------------------------------------------------------------- |
| `experiments/Qwen3-TTS/`       | Forked Qwen3-TTS package with decoder backend, streaming API, and frame callbacks |
| `experiments/qwen_megakernel/` | CUDA megakernel fork with Talker weight loading and `forward_embed` decode        |
| `scripts/`                     | Runnable demos: batch TTS, streaming TTS, Pipecat voice assistant                 |
| `docs/`                        | Architecture analysis and integration plan                                        |

---

## 2. Architecture

Qwen3-TTS is an end-to-end discrete multi-codebook language model. Text is converted to continuous embeddings, the Talker autoregressively predicts acoustic codec tokens, and the speech tokenizer vocoder reconstructs 24 kHz waveform.

```
Text → tokenizer → prompt embeddings
                        ↓
              Talker autoregressive loop
              ├── Sub-talker (codebooks 2–32)
              ├── Talker decoder (codebook 1)  ← decoder backend target
              └── codec_head
                        ↓
              multi-codebook frames (T × 32)
                        ↓
              Speech tokenizer vocoder → PCM @ 24 kHz
```

### Qwen3-TTS Components

The top-level model (`Qwen3TTSForConditionalGeneration`) contains three runtime subsystems:

| Subsystem            | Role                                  | Key file                                     |
| -------------------- | ------------------------------------- | -------------------------------------------- |
| **Talker**           | Autoregressive codec token generation | `qwen_tts/core/models/modeling_qwen3_tts.py` |
| **Speaker encoder**  | Voice conditioning (Base model only)  | same                                         |
| **Speech tokenizer** | Codec ↔ waveform encode/decode        | `qwen_tts/core/tokenizer_12hz/`              |

The user-facing API is `Qwen3TTSModel` in `qwen_tts/inference/qwen3_tts_model.py`.

### Talker Decoder

The Talker decoder (`Qwen3TTSTalkerModel`) is the autoregressive backbone responsible for predicting the first codec token of each acoustic frame. During generation it consumes continuous `inputs_embeds` (not discrete token IDs) and produces hidden states that are passed through `codec_head` for codebook-1 prediction.

Configuration verified from the `Qwen3-TTS-12Hz-0.6B-CustomVoice` checkpoint:

- 28 transformer layers
- Hidden size: 1024
- Intermediate size: 3072
- 16 attention heads
- 8 KV heads
- Head dimension: 128
- RoPE theta: 1e6

These dimensions match the tensor geometry used by the reference `qwen_megakernel` implementation, which motivated the decoder integration approach.

### Sub-talker

The sub-talker (`code_predictor`) is a separate 5-layer model that fills codebooks 2 through 32 for each frame. It runs on every generation step before the main Talker decoder forward pass. The megakernel integration replaces only the main Talker decoder; the sub-talker remains on PyTorch.

### Vocoder

The speech tokenizer decoder (`Qwen3TTSTokenizerV2Decoder`) is a ConvNeXt upsampling stack that converts multi-codebook acoustic tokens to float32 PCM at 24 kHz. Streaming reuses `speech_tokenizer.decode()` with a rolling left-context window (25 frames) for boundary fidelity.

### Decoder Backend Abstraction

A pluggable backend (`talker_decoder_backend.py`) sits between `Qwen3TTSTalkerForConditionalGeneration.forward()` and the underlying decoder implementation:

```
Qwen3TTSTalkerForConditionalGeneration.forward()
    ↓
TalkerDecoderBackend                    # "torch" | "megakernel"
    ↓
backend.last_hidden
    ↓
codec_head()
```

| Backend                          | Prefill                         | Single-token decode                          |
| -------------------------------- | ------------------------------- | -------------------------------------------- |
| `TorchTalkerDecoderBackend`      | `Qwen3TTSTalkerModel.forward()` | same (reference path)                        |
| `MegakernelTalkerDecoderBackend` | delegates to torch              | `Decoder.forward_embed()` via CUDA extension |

Selected at init via `config.talker_config.decoder_backend` (default: `"torch"`).

---

## 3. Work Completed

### Decoder Backend Integration

- **`decoder_backend` configuration** — Added `decoder_backend` field to `Qwen3TTSTalkerConfig` (`"torch"` default, `"megakernel"` optional).
- **`TorchTalkerDecoderBackend`** — Thin wrapper around the stock `Qwen3TTSTalkerModel.forward()`; used for local development and as the parity reference.
- **`MegakernelTalkerDecoderBackend` integration path** — Lazy-loads the CUDA megakernel, routes single-token decode through `forward_embed`, and keeps prefill on torch.
- **One-time KV cache synchronization** — After torch prefill, HF-format KV tensors are copied into the megakernel cache once via `import_kv_cache()` before the first megakernel decode step.
- **Continuous `inputs_embeds` decode path** — Megakernel `Decoder.forward_embed()` accepts a `(hidden_size,)` embedding vector per step; `last_hidden` is read post-final-norm for `codec_head`.

### Streaming TTS

- **Frame-level codec emission** — `_frame_callback` hook in `Qwen3TTSTalkerForConditionalGeneration.forward()` fires after each complete multi-codebook frame is generated.
- **Incremental vocoder decoding** — `generate_custom_voice_streaming()` buffers new codec frames and calls `speech_tokenizer.decode()` per chunk.
- **Rolling 25-frame context strategy** — Each vocoder call prepends the previous 25 frames as left context (matching `chunked_decode` `left_context_size=25`), then trims the PCM corresponding to context frames.
- **Streaming audio chunk generation** — Chunks are delivered via `on_audio_chunk(pcm, sr)` callback; `frames_per_chunk` controls latency vs. overhead.

### Pipecat Integration

- **Local Whisper STT** — `WhisperSTTService` (faster-whisper, no API key).
- **Ollama LLM** — `OLLamaLLMService` with `llama3.2`.
- **Streaming Qwen3-TTS service** — `Qwen3StreamingTTSService` bridges `generate_custom_voice_streaming()` to Pipecat `TTSAudioRawFrame`s.
- **Local audio transport** — `LocalAudioTransport` for microphone input and speaker output.
- **End-to-end voice pipeline** — `MicGateWhileBotSpeaks` prevents acoustic echo from re-transcribing TTS output.

Pipeline: **Microphone → VAD → Whisper → Ollama → Qwen3-TTS → Speaker**

---

## 4. Validation Performed

The following have been run and verified locally (torch backend, CPU/MPS):

| Test                                                                                  | Result   |
| ------------------------------------------------------------------------------------- | -------- |
| `scripts/hello_tts.py` generates `audio.wav`                                          | Verified |
| `scripts/streaming_tts.py` generates incremental audio chunks → `audio_streaming.wav` | Verified |
| Pipecat pipeline runs locally: Microphone → Whisper → Ollama → Qwen3-TTS → Speaker    | Verified |
| Torch backend end-to-end (batch + streaming + Pipecat)                                | Verified |

---

## 5. Hardware Used For Validation

Development and validation were performed on:

- Apple MacBook Pro (M4 Pro)
- macOS
- PyTorch MPS backend

Validated locally:

- Baseline Qwen3-TTS inference
- Torch decoder backend
- Streaming TTS generation
- Pipecat voice pipeline
- Ollama integration
- Whisper STT integration

Not validated:

- RTX 5090 execution
- CUDA megakernel extension build
- Torch vs. megakernel parity
- Megakernel performance benchmarks

## 6. Megakernel Status

### Implemented in Code (Pending RTX 5090 Validation)

| Component                                                    | Location                                                               |
| ------------------------------------------------------------ | ---------------------------------------------------------------------- |
| Weight loading path (`load_talker_weights`)                  | `experiments/qwen_megakernel/qwen_megakernel/model.py`                 |
| KV cache import (`import_kv_cache`)                          | same                                                                   |
| Continuous embedding decode (`forward_embed`, `last_hidden`) | same                                                                   |
| Backend wiring (`MegakernelTalkerDecoderBackend`)            | `experiments/Qwen3-TTS/qwen_tts/core/models/talker_decoder_backend.py` |

### Not yet validated

The following have **not** been tested on target hardware and should not be assumed to work:

- RTX 5090 execution
- CUDA extension build (`qwen_megakernel_C`)
- Torch vs. megakernel output parity
- Performance benchmarks

Megakernel decode requires CUDA, the compiled extension, and RTX 5090-class Blackwell hardware. Local development and validation were performed using the default `decoder_backend="torch"` path.

---

## 7. Known Limitations

- **Megakernel validation requires RTX 5090 hardware** — The CUDA megakernel targets Blackwell (RTX 5090); no execution has been confirmed on that platform.
- **No benchmark numbers collected yet** — Throughput and latency comparisons between torch and megakernel backends are pending.
- **No parity results available yet** — Codec token sequence equivalence between backends has not been verified.
- **MPS fp16 caveat** — On Apple Silicon, use `dtype=torch.float32`; fp16 causes NaN in sub-talker multinomial sampling.
- **Pipecat demo has no AEC** — Speaker output can feed back into the microphone; `MicGateWhileBotSpeaks` gates input while the bot is speaking as a simple workaround.

---

## 8. Running the Project

### Prerequisites

```bash
# Clone and enter the repository
cd e3-assing

# Create a virtual environment (Python 3.10+ recommended)
python -m venv .venv
source .venv/bin/activate

# Install the modified Qwen3-TTS package
pip install -e experiments/Qwen3-TTS

# Additional deps for the demo scripts
pip install numpy
```

The first run downloads `Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice` from Hugging Face (~1.2 GB).

### `hello_tts.py`

Batch TTS: synthesize a single utterance and write `audio.wav`.

```bash
python scripts/hello_tts.py
# Output: audio.wav (24 kHz PCM)
```

### `streaming_tts.py`

Streaming TTS: emit multiple PCM chunks during generation and concatenate to `audio_streaming.wav`.

```bash
python scripts/streaming_tts.py
# Output: audio_streaming.wav, chunk progress printed to stdout
```

### `pipecat_demo.py`

Local voice assistant: speak into the microphone, receive a spoken LLM reply.

```bash
# macOS: PortAudio for local mic/speaker I/O
brew install portaudio

# Pipecat with local STT, Ollama LLM, and audio transport
pip install "pipecat-ai[silero,whisper,ollama,local]"

# Ollama: pull the model and ensure the daemon is running
ollama pull llama3.2
ollama serve   # if not already running

# Run the demo
python scripts/pipecat_demo.py
```

Speak after the pipeline starts; VAD detects end of utterance, Whisper transcribes, Ollama responds, and Qwen3-TTS streams the reply to speakers.

### Megakernel backend (unvalidated)

To select the megakernel path (requires CUDA + RTX 5090 + built extension):

```python
from qwen_tts import Qwen3TTSModel

tts = Qwen3TTSModel.from_pretrained(
    "Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice",
    device_map="cuda",
    # Set before model init, or patch config.talker_config.decoder_backend = "megakernel"
)
```

Build the CUDA extension from `experiments/qwen_megakernel/` per that package's instructions. This path has not been validated in this submission.

---

## 9. Future Work

- **RTX 5090 validation** — Build and run the megakernel extension on target hardware.
- **Parity testing** — Compare codec token sequences between `decoder_backend="torch"` and `"megakernel"` with fixed sampling seeds.
- **Benchmark collection** — Measure tokens/sec and end-to-end latency for both backends.
- **Megakernel performance evaluation** — Quantify Talker decode speedup vs. the PyTorch reference loop.

---

## References

- [Qwen3-TTS](https://github.com/QwenLM/Qwen3-TTS) — Base TTS model
- [qwen_megakernel](https://github.com/AlpinDale/qwen_megakernel) — CUDA megakernel decoder
- [Pipecat](https://github.com/pipecat-ai/pipecat) — Voice agent framework
- `docs/qwen3-tts-analysis.md` — Detailed architecture analysis
- `docs/integration-plan.md` — Megakernel integration design
