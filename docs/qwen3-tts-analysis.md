# Qwen3-TTS Architecture Analysis

**Purpose:** Understand the Qwen3-TTS codebase to plan replacing the Talker Decoder inference backend with [AlpinDale/qwen_megakernel](https://github.com/AlpinDale/qwen_megakernel) and streaming audio through Pipecat.

**Repository analyzed:** `experiments/Qwen3-TTS/` (v0.1.1, cloned from [QwenLM/Qwen3-TTS](https://github.com/QwenLM/Qwen3-TTS))

**Date:** 2026-06-11

---

## Table of Contents

1. [High-Level Architecture](#1-high-level-architecture)
2. [End-to-End Speech Generation Flow](#2-end-to-end-speech-generation-flow)
3. [Talker Decoder Analysis](#3-talker-decoder-analysis)
4. [Files Involved in Speech Generation](#4-files-involved-in-speech-generation)
5. [Weight Loading Path](#5-weight-loading-path)
6. [Generation Entrypoint](#6-generation-entrypoint)
7. [Streaming Support](#7-streaming-support)
8. [Megakernel Integration Analysis](#8-megakernel-integration-analysis)
9. [Architecture Diagram](#9-architecture-diagram)
10. [Executive Summary](#10-executive-summary)

---

## 1. High-Level Architecture

### 1.1 System Overview

Qwen3-TTS is an **end-to-end discrete multi-codebook language model** over acoustic tokens produced by **Qwen3-TTS-Tokenizer-12Hz**. It bypasses the traditional LM + DiT cascade: a single Talker LM predicts codec tokens directly, and a lightweight speech tokenizer vocoder reconstructs waveform at 24 kHz.

The system has three major runtime subsystems:

| Subsystem | Role | Primary File |
|-----------|------|--------------|
| **User API** | High-level TTS entry points (custom voice, voice design, voice clone) | `qwen_tts/inference/qwen3_tts_model.py` |
| **Talker LM** | Autoregressive codec token generation (the megakernel target) | `qwen_tts/core/models/modeling_qwen3_tts.py` |
| **Speech Tokenizer** | Encode audio → codec tokens; decode codec tokens → waveform | `qwen_tts/core/tokenizer_12hz/modeling_qwen3_tts_tokenizer_v2.py` |

### 1.2 Major Components

```
┌─────────────────────────────────────────────────────────────────────┐
│                        Qwen3TTSModel (wrapper)                      │
│  generate_custom_voice / generate_voice_design / generate_voice_clone│
└───────────────────────────────┬─────────────────────────────────────┘
                                │
┌───────────────────────────────▼─────────────────────────────────────┐
│              Qwen3TTSForConditionalGeneration (top-level HF model)  │
│  ┌─────────────┐  ┌──────────────────┐  ┌────────────────────────┐ │
│  │ talker      │  │ speaker_encoder  │  │ speech_tokenizer (lazy) │ │
│  │ (all types) │  │ (Base only)      │  │ (loaded at from_pretrained)│
│  └─────────────┘  └──────────────────┘  └────────────────────────┘ │
└─────────────────────────────────────────────────────────────────────┘
```

### 1.3 Model Hierarchy

```
Qwen3TTSForConditionalGeneration
├── talker: Qwen3TTSTalkerForConditionalGeneration  [GenerationMixin]
│   ├── model: Qwen3TTSTalkerModel                  ★ TALKER DECODER BACKBONE
│   │   ├── codec_embedding: nn.Embedding(vocab_size, hidden_size)
│   │   ├── text_embedding: nn.Embedding(text_vocab_size, text_hidden_size)
│   │   ├── layers: ModuleList[Qwen3TTSTalkerDecoderLayer] × 20
│   │   ├── norm: Qwen3TTSRMSNorm
│   │   └── rotary_emb: Qwen3TTSTalkerRotaryEmbedding  (3D mRoPE)
│   ├── text_projection: Qwen3TTSTalkerResizeMLP
│   ├── codec_head: Linear(hidden_size, vocab_size)
│   └── code_predictor: Qwen3TTSTalkerCodePredictorModelForConditionalGeneration
│       ├── model: Qwen3TTSTalkerCodePredictorModel
│       │   └── layers: ModuleList[Qwen3TTSDecoderLayer] × 5
│       └── lm_head: ModuleList[Linear] × (num_code_groups - 1)
├── speaker_encoder: Qwen3TTSSpeakerEncoder  (ECAPA-TDNN, Base model only)
└── speech_tokenizer: Qwen3TTSTokenizer (wrapper)
    └── Qwen3TTSTokenizerV2Model
        ├── encoder (Mimi-style acoustic encoder)
        └── decoder: Qwen3TTSTokenizerV2Decoder  (NOT the Talker Decoder)
            ├── pre_transformer: Qwen3TTSTokenizerV2DecoderTransformerModel (8 layers)
            └── decoder: ConvNeXt upsampling stack → waveform
```

### 1.4 Model Variants (`tts_model_type`)

| Type | Checkpoint Examples | Extra Components |
|------|---------------------|------------------|
| `custom_voice` | `Qwen3-TTS-12Hz-{0.6B,1.7B}-CustomVoice` | Predefined speaker IDs in config |
| `voice_design` | `Qwen3-TTS-12Hz-1.7B-VoiceDesign` | Natural-language instruct conditioning |
| `base` | `Qwen3-TTS-12Hz-{0.6B,1.7B}-Base` | `speaker_encoder` + ICL voice clone |

### 1.5 Data Flow (Conceptual)

```
Text string
  → Qwen2Tokenizer (via Qwen3TTSProcessor)
  → input_ids (chat-template formatted)
  → prompt assembly (speaker, language, ICL, instruct embeds)
  → talker_input_embeds (continuous embeddings, not token IDs)
  → Talker autoregressive loop
      → per step: sub-talker fills codebooks 2..N
      → main talker decoder predicts codebook 1
  → multi-codebook tensor (T frames × 32 codebooks)
  → speech_tokenizer.decode()
  → float32 waveform @ 24 kHz
```

### 1.6 Config Hierarchy

| Config Class | File | Nesting |
|--------------|------|---------|
| `Qwen3TTSConfig` | `configuration_qwen3_tts.py` | Top-level; `model_type = "qwen3_tts"` |
| `Qwen3TTSTalkerConfig` | same | Nested as `talker_config` |
| `Qwen3TTSTalkerCodePredictorConfig` | same | Nested as `talker_config.code_predictor_config` |
| `Qwen3TTSSpeakerEncoderConfig` | same | Nested as `speaker_encoder_config` |
| `Qwen3TTSTokenizerV2Config` | `tokenizer_12hz/configuration_qwen3_tts_tokenizer_v2.py` | Separate checkpoint under `speech_tokenizer/` |

---

## 2. End-to-End Speech Generation Flow

### 2.1 Phase 1: Text Input

**Entry:** `Qwen3TTSModel.generate_*()` in `qwen3_tts_model.py`

1. User text is wrapped in a chat template via `_build_assistant_text()`:
   ```
   <|im_start|>assistant\n{text}\n<|im_start|>assistant\n
   ```
2. `Qwen3TTSProcessor` tokenizes via the underlying Qwen2 tokenizer.
3. For voice clone, reference text is separately tokenized via `_build_ref_text()`.
4. For voice design/custom voice, optional instruct text is tokenized via `_build_instruct_text()`.

### 2.2 Phase 2: Prompt Assembly → Continuous Embeddings

**Entry:** `Qwen3TTSForConditionalGeneration.generate()` (line 2022)

The Talker does **not** consume raw text token IDs during generation. Instead, `generate()` constructs `talker_input_embeds` — a sequence of pre-computed embedding vectors:

| Segment | Source | Purpose |
|---------|--------|---------|
| Role prefix | `text_embedding` + `text_projection` | `<|im_start|>assistant\n` |
| Codec prefill | `codec_embedding` | Language tag, speaker ID, BOS/PAD tokens |
| TTS BOS/PAD | `text_embedding` + `text_projection` | Structural delimiters |
| Target text | `text_embedding` + `text_projection` | The actual text to speak |
| ICL prompt (clone) | `generate_icl_prompt()` | Reference audio codes + reference text alignment |
| Instruct (design) | `text_embedding` + `text_projection` | Style/voice description |

**Dual-track text conditioning** (`non_streaming_mode` flag):
- `True`: All target text embedded upfront in the prefill sequence.
- `False`: Partial text in prefill; remaining text fed step-by-step via `trailing_text_hidden` during decode.

### 2.3 Phase 3: Speech Token Generation (Talker LM)

**Entry:** `self.talker.generate(inputs_embeds=..., trailing_text_hidden=...)` (line 2272)

Each autoregressive step produces one **frame** of multi-codebook tokens at 12.5 FPS (12 Hz tokenizer, 16 effective codebooks used per frame):

1. **Prefill** (`inputs_embeds.shape[1] > 1`): Process the entire prompt sequence in one forward pass. No sub-talker invocation.

2. **Decode** (one token per step):
   - Sample **codebook 1** token from main talker logits (`codec_head`).
   - Run **sub-talker** (`code_predictor.generate()`) to fill codebooks 2..31 (`num_code_groups - 1 = 31` tokens).
   - Sum all codebook embeddings → single hidden input for next talker step.
   - Inject `trailing_text_hidden[generation_step]` for dual-track text.
   - Run **main talker decoder** (`Qwen3TTSTalkerModel.forward()`) → logits → sample.

3. **Stop condition:** First codebook token == `codec_eos_token_id` (default 4198).

### 2.4 Phase 4: Intermediate Representation

Output of Talker generation is a list of tensors, each of shape `(T, num_code_groups)` where:
- `T` = number of generated frames (trimmed at EOS)
- `num_code_groups` = 32 (one primary + 31 residual codebooks)
- Frame rate: 12.5 tokens/second

These are **discrete codec indices**, not embeddings. They map directly to the speech tokenizer's codebook vocabulary.

### 2.5 Phase 5: Audio Generation (Speech Tokenizer Decode)

**Entry:** `self.model.speech_tokenizer.decode([{"audio_codes": c} for c in talker_codes_list])`

Path through the vocoder (`Qwen3TTSTokenizerV2Decoder`):
1. `pre_transformer`: 8-layer causal transformer over code embeddings
2. `decoder`: ConvNeXt residual blocks with progressive upsampling
3. Output: float32 numpy waveform at **24 kHz**

For voice clone, reference codes are prepended before decode, then the reference portion is trimmed from the output waveform.

---

## 3. Talker Decoder Analysis

> **Important naming distinction:** "Talker Decoder" refers to `Qwen3TTSTalkerModel` — the autoregressive transformer backbone. This is **not** `Qwen3TTSTokenizerV2Decoder`, which is the waveform vocoder.

### 3.1 File Location

| Component | File | Lines (approx.) |
|-----------|------|-----------------|
| Talker Decoder backbone | `qwen_tts/core/models/modeling_qwen3_tts.py` | 1427–1561 |
| Talker Decoder layer | same | 1348–1424 |
| Talker Attention | same | 727–805 |
| Talker mRoPE | same | 526–559, 660–724 |
| Talker config | `qwen_tts/core/models/configuration_qwen3_tts.py` | 259–449 |

### 3.2 Class Names

| Class | `base_model_prefix` | Role |
|-------|----------------------|------|
| `Qwen3TTSTalkerForConditionalGeneration` | `talker` | LM head + sub-talker orchestration; inherits `GenerationMixin` |
| `Qwen3TTSTalkerModel` | `talker.model` | **Decoder backbone** — the megakernel replacement target |
| `Qwen3TTSTalkerDecoderLayer` | — | Single transformer block |
| `Qwen3TTSTalkerAttention` | — | GQA self-attention with mRoPE |
| `Qwen3TTSTalkerTextMLP` | — | SwiGLU feed-forward |
| `Qwen3TTSTalkerRotaryEmbedding` | — | 3D multimodal RoPE |
| `Qwen3TTSRMSNorm` | — | RMSNorm (has HF hub kernel hook) |

### 3.3 Core Methods

#### `Qwen3TTSTalkerModel.forward()` (lines 1457–1561)

The hot path for transformer decoding:

```python
# Position handling (3D mRoPE)
position_ids = cache_position.view(1, 1, -1).expand(3, batch, -1)
position_embeddings = self.rotary_emb(hidden_states, position_ids)

# Decoder loop — PRIMARY MEGAKERNEL INSERTION POINT
for decoder_layer in self.layers:          # 20 iterations
    layer_outputs = decoder_layer(
        hidden_states,
        attention_mask=causal_mask,
        position_ids=text_position_ids,
        past_key_values=past_key_values,
        cache_position=cache_position,
        position_embeddings=position_embeddings,
        ...
    )
    hidden_states = layer_outputs[0]

hidden_states = self.norm(hidden_states)
return BaseModelOutputWithPast(last_hidden_state=hidden_states, past_key_values=...)
```

#### `Qwen3TTSTalkerDecoderLayer.forward()` (lines 1359–1424)

Standard pre-norm transformer block:

```
residual = hidden_states
hidden_states = input_layernorm(hidden_states)
hidden_states = self_attn(...) + residual
residual = hidden_states
hidden_states = post_attention_layernorm(hidden_states)
hidden_states = mlp(hidden_states) + residual
```

#### `Qwen3TTSTalkerForConditionalGeneration.forward()` (lines 1636–1744)

Orchestrates prefill vs. decode and sub-talker:

| Phase | Condition | Behavior |
|-------|-----------|----------|
| Prefill | `inputs_embeds.shape[1] > 1` | Direct embedding pass-through to `self.model()` |
| Decode | `inputs_embeds.shape[1] == 1` | Sub-talker → embed sum → trailing text injection → `self.model()` → `codec_head` |

#### `Qwen3TTSTalkerForConditionalGeneration._update_model_kwargs_for_generation()` (lines 1802–1810)

Custom state carried across generation steps:

- `past_hidden` — last hidden state for sub-talker conditioning
- `generation_step` — index into `trailing_text_hidden`
- `trailing_text_hidden` — remaining text embeddings (dual-track)
- `tts_pad_embed` — padding embedding when text is exhausted

### 3.4 Model Configuration (0.6B / 1.7B defaults from `Qwen3TTSTalkerConfig`)

| Parameter | Default | Notes |
|-----------|---------|-------|
| `vocab_size` | 3072 | Codec token vocabulary |
| `hidden_size` | 1024 | Talker hidden dimension |
| `intermediate_size` | 2048 | MLP inner dimension |
| `num_hidden_layers` | 20 | Decoder depth |
| `num_attention_heads` | 16 | |
| `num_key_value_heads` | 2 | GQA (8:1 grouping) |
| `head_dim` | 64 | `hidden_size / num_attention_heads` |
| `num_code_groups` | 32 | Multi-codebook frames |
| `text_hidden_size` | 2048 | Text embedding dimension |
| `hidden_act` | `"silu"` | SwiGLU activation |
| `rms_norm_eps` | 1e-6 | |
| `rope_theta` | 10000 | |
| `rope_scaling` | mRoPE config | Contains `mrope_section`, `interleaved` |
| `codec_eos_token_id` | 4198 | Generation stop token |
| `codec_bos_id` | 4197 | |
| `codec_pad_id` | 4196 | |

**Sub-talker config (`Qwen3TTSTalkerCodePredictorConfig`):**

| Parameter | Default |
|-----------|---------|
| `num_hidden_layers` | 5 |
| `hidden_size` | 1024 |
| `vocab_size` | 2048 |
| `num_attention_heads` | 16 |
| `num_key_value_heads` | 8 |
| `num_code_groups` | 32 |

### 3.5 Architecture Details

**Attention (`Qwen3TTSTalkerAttention`):**
- Grouped Query Attention (GQA): 16 query heads, 2 KV heads
- QK-Norm: RMSNorm applied on head dimension (not hidden dim)
- **Multimodal RoPE (mRoPE):** 3D position IDs (temporal, height, width) via `apply_multimodal_rotary_pos_emb()`
- Attention backends: `eager`, `sdpa`, `flash_attention_2` (via `ALL_ATTENTION_FUNCTIONS`)
- KV cache: `DynamicCache` with per-layer `cache_position` tracking

**MLP (`Qwen3TTSTalkerTextMLP`):**
- SwiGLU: `down_proj(silu(gate_proj(x)) * up_proj(x))`
- No bias on linear layers

**Embeddings:**
- `codec_embedding`: codec token → hidden_size (used for generation input)
- `text_embedding`: text token → text_hidden_size (used for prompt assembly)
- `text_projection`: text_hidden_size → hidden_size (bridges text and codec spaces)

**Weight key prefixes (HF state dict):**
```
talker.model.layers.{0..19}.*          # Decoder layers
talker.model.codec_embedding.*         # Codec embeddings
talker.model.text_embedding.*          # Text embeddings
talker.model.norm.*                    # Final norm
talker.model.rotary_emb.*              # RoPE buffers
talker.codec_head.*                    # LM head
talker.text_projection.*              # Text projection MLP
talker.code_predictor.*               # Sub-talker
```

---

## 4. Files Involved in Speech Generation

### 4.1 File Map

| File | Purpose |
|------|---------|
| `qwen_tts/inference/qwen3_tts_model.py` | User-facing API; tokenization, validation, calls `model.generate()` + `speech_tokenizer.decode()` |
| `qwen_tts/inference/qwen3_tts_tokenizer.py` | Speech tokenizer wrapper; `encode()` / `decode()` for codec ↔ waveform |
| `qwen_tts/core/models/modeling_qwen3_tts.py` | **All Talker logic** — prompt assembly, generation loop, decoder, sub-talker, speaker encoder |
| `qwen_tts/core/models/configuration_qwen3_tts.py` | Model configs (talker, sub-talker, speaker encoder) |
| `qwen_tts/core/models/processing_qwen3_tts.py` | `Qwen3TTSProcessor` — text tokenization + chat template |
| `qwen_tts/core/tokenizer_12hz/modeling_qwen3_tts_tokenizer_v2.py` | Speech codec model (encode/decode, vocoder transformer) |
| `qwen_tts/core/tokenizer_12hz/configuration_qwen3_tts_tokenizer_v2.py` | Tokenizer/vocoder config |
| `qwen_tts/cli/demo.py` | Gradio demo (calls `Qwen3TTSModel`) |
| `examples/test_model_12hz_*.py` | Integration test scripts per model type |

### 4.2 Call Hierarchy

```
Qwen3TTSModel.generate_custom_voice()          [qwen3_tts_model.py:732]
Qwen3TTSModel.generate_voice_design()            [qwen3_tts_model.py:637]
Qwen3TTSModel.generate_voice_clone()             [qwen3_tts_model.py:470]
│
├─ _tokenize_texts()                             [qwen3_tts_model.py]
├─ create_voice_clone_prompt()                   [qwen3_tts_model.py]  (clone only)
│   ├─ speech_tokenizer.encode()                 [qwen3_tts_tokenizer.py]
│   └─ model.extract_speaker_embedding()         [modeling_qwen3_tts.py:1941]
│
├─ _merge_generate_kwargs()                      [qwen3_tts_model.py:294]
│
└─ Qwen3TTSForConditionalGeneration.generate()  [modeling_qwen3_tts.py:2022]
    ├─ generate_speaker_prompt()                 [modeling_qwen3_tts.py:1957]  (clone)
    ├─ generate_icl_prompt()                     [modeling_qwen3_tts.py:1968]  (clone ICL)
    │
    └─ talker.generate()                           [HF GenerationMixin]
        └─ Qwen3TTSTalkerForConditionalGeneration.forward()  [modeling_qwen3_tts.py:1636]
            ├─ [decode] code_predictor.generate()              [sub-talker, 31 tokens/step]
            │   └─ Qwen3TTSTalkerCodePredictorModel.forward()  [modeling_qwen3_tts.py:1047]
            │       └─ Qwen3TTSDecoderLayer × 5
            │
            └─ Qwen3TTSTalkerModel.forward()                   [modeling_qwen3_tts.py:1457] ★
                └─ Qwen3TTSTalkerDecoderLayer × 20

[back in qwen3_tts_model.py]
└─ speech_tokenizer.decode()                     [qwen3_tts_tokenizer.py]
    └─ Qwen3TTSTokenizerV2Model.decode()          [tokenizer_v2.py:997]
        └─ Qwen3TTSTokenizerV2Decoder.chunked_decode()
            ├─ pre_transformer (8-layer transformer)
            └─ ConvNeXt upsampling decoder
```

---

## 5. Weight Loading Path

### 5.1 Entry Point

```python
# User code
model = Qwen3TTSModel.from_pretrained("Qwen/Qwen3-TTS-12Hz-0.6B-Base", device_map="auto", ...)
```

### 5.2 Loading Sequence

```
Qwen3TTSModel.from_pretrained()                    [qwen3_tts_model.py:83]
│
├─ 1. Register custom classes with HuggingFace Auto*:
│      AutoConfig.register("qwen3_tts", Qwen3TTSConfig)
│      AutoModel.register(Qwen3TTSConfig, Qwen3TTSForConditionalGeneration)
│      AutoProcessor.register(Qwen3TTSConfig, Qwen3TTSProcessor)
│
├─ 2. AutoModel.from_pretrained()
│      └─ Qwen3TTSForConditionalGeneration.from_pretrained()  [modeling_qwen3_tts.py:1856]
│          ├─ super().from_pretrained()  → loads talker + speaker_encoder weights
│          │   State dict keys: talker.*, speaker_encoder.*
│          │
│          ├─ snapshot_download(allow_patterns=["speech_tokenizer/*"])
│          │
│          ├─ Qwen3TTSTokenizer.from_pretrained(speech_tokenizer_dir)  [qwen3_tts_tokenizer.py:64]
│          │   ├─ AutoConfig.register("qwen3_tts_tokenizer_12hz", ...)
│          │   ├─ AutoModel.register(Qwen3TTSTokenizerV2Config, Qwen3TTSTokenizerV2Model)
│          │   └─ AutoFeatureExtractor.from_pretrained()
│          │
│          └─ Load generation_config.json → model.generate_config
│
├─ 3. AutoProcessor.from_pretrained()  → Qwen3TTSProcessor (text tokenizer)
│
└─ 4. Return Qwen3TTSModel(model, processor, generate_defaults)
```

### 5.3 Checkpoint Layout (HuggingFace Hub)

```
Qwen/Qwen3-TTS-12Hz-0.6B-Base/
├── config.json                    # Qwen3TTSConfig (talker_config nested)
├── model.safetensors              # talker.* + speaker_encoder.* weights
├── generation_config.json         # Default sampling parameters
├── speech_tokenizer/
│   ├── config.json                # Qwen3TTSTokenizerV2Config
│   ├── model.safetensors          # Encoder + vocoder weights
│   └── preprocessor_config.json   # Feature extractor config
└── tokenizer/                     # Qwen2 text tokenizer files
```

### 5.4 HuggingFace Integration Details

- **Custom model type:** `qwen3_tts` — not natively in transformers; registered at runtime
- **Generation:** Uses `transformers.GenerationMixin` inherited by `Qwen3TTSTalkerForConditionalGeneration`
- **Attention:** Supports `attn_implementation="flash_attention_2"` via transformers dispatch
- **KV Cache:** `DynamicCache` from `transformers.cache_utils`
- **Dependencies:** `transformers==4.57.3`, `accelerate==1.12.0` (pinned in `pyproject.toml`)
- **RMSNorm kernel:** `@use_kernel_forward_from_hub("RMSNorm")` on `Qwen3TTSRMSNorm` — optional HF hub kernel, not megakernel

---

## 6. Generation Entrypoint

### 6.1 Inference Methods (User → Model)

| Method | Model Type | Key Args |
|--------|------------|----------|
| `generate_custom_voice()` | `custom_voice` | `text`, `speaker`, `language`, `instruct?` |
| `generate_voice_design()` | `voice_design` | `text`, `instruct`, `language` |
| `generate_voice_clone()` | `base` | `text`, `ref_audio`, `ref_text`, `voice_clone_prompt?` |

All three converge on `Qwen3TTSForConditionalGeneration.generate()`.

### 6.2 Generation Loop Internals

The outer loop is HuggingFace `GenerationMixin.generate()` on the Talker. Each iteration calls `Qwen3TTSTalkerForConditionalGeneration.forward()`:

```
for step in range(max_new_tokens):
    # 1. Sub-talker (decode only): predict codebooks 2..31
    predictor_result = code_predictor.generate(
        inputs_embeds=cat(past_hidden, last_id_hidden),
        max_new_tokens=num_code_groups - 1,  # 31
    )

    # 2. Combine embeddings
    inputs_embeds = sum(all_codec_embeddings)

    # 3. Dual-track text injection
    inputs_embeds += trailing_text_hidden[generation_step]

    # 4. Main talker decoder forward (20 layers)  ★ MEGAKERNEL TARGET
    outputs = self.model(inputs_embeds=inputs_embeds, past_key_values=...)

    # 5. Sample first codebook
    logits = codec_head(outputs.last_hidden_state)
    next_token = sample(logits)

    # 6. Check EOS, update KV cache + custom state
    if next_token == codec_eos_token_id: break
```

### 6.3 Token Generation Logic

**Multi-codebook frame structure:**

Each generated "token" is actually a **frame** of 32 codebook indices:

| Codebook | Predictor | Vocab Size |
|----------|-----------|------------|
| 1 (primary) | Main talker `codec_head` | 3072 |
| 2..32 (residual) | Sub-talker `code_predictor` | 2048 each |

**Sampling parameters** (from `generation_config.json`, overridable):

| Parameter | Default | Scope |
|-----------|---------|-------|
| `do_sample` | `true` | Main talker |
| `top_k` | 50 | Main talker |
| `top_p` | 1.0 | Main talker |
| `temperature` | 0.9 | Main talker |
| `repetition_penalty` | 1.05 | Main talker |
| `subtalker_dosample` | `true` | Sub-talker |
| `subtalker_top_k` | 50 | Sub-talker |
| `subtalker_top_p` | 1.0 | Sub-talker |
| `subtalker_temperature` | 0.9 | Sub-talker |
| `max_new_tokens` | 4096 | Main talker (frames, not text tokens) |
| `eos_token_id` | 4198 | First codebook EOS |
| `suppress_tokens` | vocab[-1024:] except EOS | Prevents invalid codec tokens |

**Post-generation extraction** (lines 2280–2292):

```python
# hidden_states contains (layer_hidden_states, codec_ids) per step
talker_codes = stack([hid[-1] for hid in talker_result.hidden_states if hid[-1] is not None])
# Trim at EOS in first codebook
effective_lengths = argmax(first_codebook == codec_eos_token_id)
```

---

## 7. Streaming Support

### 7.1 Current State in This Codebase

**There is no true audio streaming API in the open-source Python package.** The README advertises streaming at the product level (DashScope API, 97ms first-packet latency), but the local `qwen_tts` inference code generates complete outputs synchronously.

Evidence from the code:

```python
# qwen3_tts_model.py — docstring on all three generate_* methods:
"non_streaming_mode: Using non-streaming text input, this option currently
only simulates streaming text input when set to false, rather than enabling
true streaming input or streaming generation."
```

### 7.2 What "Streaming" Means Here

| Feature | Implementation | Location |
|---------|----------------|----------|
| Dual-track text input | `non_streaming_mode=False` feeds text incrementally via `trailing_text_hidden` | `generate()` line 2022, `generate_icl_prompt()` line 1968 |
| Chunked vocoder decode | `Qwen3TTSTokenizerV2Decoder.chunked_decode()` for long sequences | `tokenizer_v2.py:1015` |
| Audio output streaming | **Not implemented** | — |
| Token-level streaming callback | **Not implemented** | — |

### 7.3 Dual-Track Text Streaming (Internal)

When `non_streaming_mode=False` (default for voice clone):

1. `generate_icl_prompt()` splits text into prefill and trailing portions
2. During decode, `trailing_text_hidden[generation_step]` injects one text token embedding per codec frame
3. After text is exhausted, `tts_pad_embed` is used as padding

This simulates incremental text arrival but still returns complete audio at the end.

### 7.4 Implications for Pipecat Integration

To stream audio through Pipecat, you would need to build:

1. **Incremental codec frame yield** — hook into the Talker generation loop to emit frames as they are generated
2. **Incremental vocoder decode** — decode each codec frame (or small batches) to PCM chunks
3. **Pipecat transport** — push PCM chunks into a `TTSService` or custom frame processor

The most natural hook point is after each `talker.generate()` step, before EOS, extracting the latest codec frame and passing it to `speech_tokenizer.decode()` incrementally.

---

## 8. Megakernel Integration Analysis

### 8.1 What qwen_megakernel Is

[AlpinDale/qwen_megakernel](https://github.com/AlpinDale/qwen_megakernel) is a fused CUDA megakernel that runs an entire Qwen3-0.6B decoder forward pass in a single persistent GPU launch. Benchmarked at ~1000 tok/s on RTX 5090 (vs ~123 tok/s PyTorch), using:

- Persistent thread blocks with custom atomic barriers
- L2 cache prefetching for weight loading
- Fused attention + MLP per layer
- bfloat16, CUDA 12.8+

**Critical constraint:** Currently tuned **only** for Qwen3-0.6B text LM shapes on RTX 5090. It is **not** a generic Qwen3 kernel.

### 8.2 Where Transformer Decoding Occurs

| Location | Class | Layers | When Called | Priority |
|----------|-------|--------|-------------|----------|
| **P0: Main Talker** | `Qwen3TTSTalkerModel.forward()` | 20 | Every codec frame (prefill + decode) | **Primary target** |
| **P1: Sub-talker** | `Qwen3TTSTalkerCodePredictorModel.forward()` | 5 | 31 inner generation steps per frame | Secondary |
| P2: Vocoder transformer | `Qwen3TTSTokenizerV2DecoderTransformerModel` | 8 | Once per decode call (batch) | Out of scope |
| Skip: Speaker encoder | `Qwen3TTSSpeakerEncoder` | CNN | Once per clone prompt | Not transformer |

### 8.3 Potential Insertion Points

#### Option A: Replace decoder layer loop (recommended first step)

**File:** `modeling_qwen3_tts.py`, `Qwen3TTSTalkerModel.forward()`, lines 1529–1545

Replace:
```python
for decoder_layer in self.layers:
    hidden_states = decoder_layer(...)[0]
```

With:
```python
hidden_states = qwen_megakernel_decode_step(
    hidden_states, past_key_values, position_embeddings,
    cache_position, causal_mask, weights=self.layers
)
```

**Pros:** Minimal changes to generation loop; preserves HF `GenerationMixin` orchestration.
**Cons:** Must handle mRoPE, GQA, and weight layout differences.

#### Option B: Replace at `Qwen3TTSTalkerForConditionalGeneration.forward()` level

Fuse sub-talker + main decoder into a single megakernel call per frame.

**Pros:** Maximum performance if sub-talker is also fused.
**Cons:** Complex; sub-talker uses standard RoPE (not mRoPE), different layer count.

#### Option C: Custom generation loop (bypass GenerationMixin)

Replace `talker.generate()` entirely with a hand-written loop calling the megakernel directly.

**Pros:** Full control for streaming; can yield frames incrementally.
**Cons:** Must reimplement sampling, KV cache management, EOS detection, and `trailing_text_hidden` injection.

### 8.4 Required Model Compatibility Assumptions

| Qwen3-TTS Talker Property | qwen_megakernel Expectation | Compatible? |
|---------------------------|----------------------------|-------------|
| Model size | Qwen3-0.6B (hidden=1024, layers=28) | **Partial** — Talker 0.6B has 20 layers, hidden=1024 |
| hidden_size | 1024 (0.6B) | Yes for 0.6B variant |
| num_hidden_layers | 28 (text LM) vs 20 (Talker) | **No** — different depth |
| num_attention_heads | 16 | Likely yes |
| num_key_value_heads | 2 (Talker) vs 8 (Qwen3-0.6B text) | **No** — different GQA ratio |
| RoPE type | mRoPE (3D) | **No** — megakernel uses standard RoPE |
| QK-Norm | RMSNorm on head_dim | Unknown — needs verification |
| MLP | SwiGLU | Yes (same architecture family) |
| Weight layout | `model.layers.{i}.*` | Different prefix (`talker.model.layers.{i}.*`) |
| dtype | bfloat16 | Yes |
| GPU | RTX 5090 | **Hard requirement** per upstream |

### 8.5 Risks and Unknowns

| Risk | Severity | Detail |
|------|----------|--------|
| **Architecture mismatch** | High | Talker is not Qwen3-0.6B text LM; layer count, GQA ratio, and mRoPE differ |
| **mRoPE support** | High | Talker uses 3D multimodal RoPE; megakernel likely implements 1D RoPE only |
| **Sub-talker overhead** | Medium | 31 sub-talker generation steps per frame may dominate latency even if main decoder is fast |
| **Multi-codebook sampling** | Medium | Megakernel does argmax; TTS requires sampled multi-codebook output with separate vocabs |
| **Prefill vs decode** | Medium | Megakernel optimized for single-token decode; prefill handles long sequences differently |
| **Weight remapping** | Medium | State dict keys and tensor shapes must be mapped from `talker.model.layers.*` to megakernel's expected layout |
| **GPU lock-in** | High | RTX 5090 + CUDA 12.8 only; no Apple Silicon / other GPU support |
| **No streaming API** | Medium | Must build streaming layer from scratch for Pipecat |
| **1.7B model** | High | Megakernel is 0.6B only; 1.7B Talker (same 20 layers but potentially different dims) not supported |
| **Dual-track text** | Low | `trailing_text_hidden` injection is outside the decoder; should be unaffected |

### 8.6 Realistic Integration Path

Given the architectural differences, a practical approach:

1. **Start with 0.6B-Base model** — smallest, best chance of shape compatibility
2. **Profile first** — measure whether main talker or sub-talker dominates per-frame latency
3. **Adapt megakernel** — extend to support 20 layers, 2 KV heads, and potentially mRoPE (or verify mRoPE degrades to 1D for pure-text sequences)
4. **Keep GenerationMixin** — wrap megakernel inside `Qwen3TTSTalkerModel.forward()` to minimize disruption
5. **Build streaming adapter** — custom generation loop that yields codec frames → incremental vocoder → Pipecat frames

---

## 9. Architecture Diagram

### 9.1 End-to-End Pipeline

```mermaid
flowchart TD
    A[Text Input] --> B[Qwen3TTSProcessor<br/>Qwen2Tokenizer]
    B --> C[input_ids<br/>chat-template tokens]

    C --> D[Prompt Assembly<br/>generate method]
    D --> E[talker_input_embeds<br/>continuous embeddings]
    D --> F[trailing_text_hidden<br/>dual-track text]

    E --> G[Talker Prefill<br/>Qwen3TTSTalkerModel ×1]
    G --> H{Generation Loop<br/>GenerationMixin}

    H --> I[Sub-Talker<br/>code_predictor.generate<br/>31 tokens]
    I --> J[Embed Sum + Text Inject]
    J --> K[Talker Decoder ★<br/>Qwen3TTSTalkerModel<br/>20 layers]
    K --> L[codec_head<br/>sample codebook 1]
    L --> M{EOS?}
    M -->|No| H
    M -->|Yes| N[Multi-codebook tensor<br/>T × 32 codebooks]

    N --> O[Speech Tokenizer Decode<br/>Qwen3TTSTokenizerV2Decoder]
    O --> P[pre_transformer<br/>8-layer transformer]
    P --> Q[ConvNeXt Upsampler]
    Q --> R[Waveform @ 24kHz]

    style K fill:#ff6b6b,stroke:#333,color:#fff
    style H fill:#ffd93d,stroke:#333
```

### 9.2 Talker Decoder Internal Architecture

```mermaid
flowchart TD
    subgraph Input
        A[inputs_embeds<br/>B × 1 × 1024]
        B[position_ids<br/>3 × B × 1]
        C[past_key_values<br/>DynamicCache]
    end

    subgraph Qwen3TTSTalkerModel
        D[rotary_emb<br/>3D mRoPE] --> E[Layer 0..19]

        subgraph Layer["Qwen3TTSTalkerDecoderLayer"]
            F[input_layernorm<br/>RMSNorm] --> G[self_attn<br/>GQA 16h/2kv<br/>mRoPE]
            G --> H[+ residual]
            H --> I[post_attn_layernorm] --> J[MLP<br/>SwiGLU 1024→2048→1024]
            J --> K[+ residual]
        end

        E --> Layer
        Layer --> L[norm<br/>RMSNorm]
    end

    A --> D
    B --> D
    C --> G
    L --> M[codec_head<br/>Linear 1024→3072]
    M --> N[Sample token]

    style Layer fill:#ff6b6b,stroke:#333,color:#fff
```

### 9.3 Text → Talker → Audio (Simplified)

```
Text ──→ Tokenizer ──→ Prompt Embeddings ──→ Talker Decoder ──→ Codec Tokens ──→ Vocoder ──→ Audio
         (Qwen2)        (multi-modal embed       (20L transformer,  ★ MEGAKERNEL    (12Hz codec
                         assembly)                autoregressive)     TARGET          → 24kHz wav)
```

---

## 10. Executive Summary

### What to Investigate First (Priority Order)

| Priority | File | Why |
|----------|------|-----|
| **1** | `qwen_tts/core/models/modeling_qwen3_tts.py` | Contains the entire Talker: `Qwen3TTSTalkerModel.forward()` (line 1457), the 20-layer decoder loop (line 1529), `Qwen3TTSTalkerForConditionalGeneration.forward()` (line 1636) with sub-talker orchestration, and `Qwen3TTSForConditionalGeneration.generate()` (line 2022) with prompt assembly. This single file is 2300 lines and is the critical path for both megakernel insertion and streaming. |
| **2** | `qwen_tts/core/models/configuration_qwen3_tts.py` | Defines exact Talker dimensions (hidden=1024, layers=20, GQA 16/2, mRoPE config) needed to assess megakernel compatibility and plan weight remapping. |
| **3** | `qwen_tts/inference/qwen3_tts_model.py` | The Pipecat integration surface — all three `generate_*()` methods, the `_merge_generate_kwargs()` defaults, and the final `speech_tokenizer.decode()` call. This is where you would add a streaming variant that yields audio chunks. |
| **4** | [AlpinDale/qwen_megakernel](https://github.com/AlpinDale/qwen_megakernel) | Understand the kernel's expected weight layout, RoPE implementation, layer count, and GQA configuration. Determine what modifications are needed for Talker shapes vs. Qwen3-0.6B text LM. |
| **5** | `qwen_tts/core/tokenizer_12hz/modeling_qwen3_tts_tokenizer_v2.py` | For streaming: the vocoder decode path (`chunked_decode()`) that converts codec frames to PCM. Needed to emit audio incrementally to Pipecat. |

### Key Takeaways

1. **The Talker Decoder is `Qwen3TTSTalkerModel`** — a 20-layer transformer with mRoPE, GQA, and SwiGLU MLP. It is distinct from the speech tokenizer vocoder also named "decoder."

2. **Generation is multi-stage per frame** — each output frame requires 1 main talker decode + 31 sub-talker decodes. Optimizing only the main decoder may not be sufficient.

3. **No streaming exists locally** — building Pipecat integration requires a custom generation loop that yields codec frames incrementally and decodes them to PCM chunks.

4. **Megakernel compatibility is uncertain** — qwen_megakernel targets Qwen3-0.6B text LM (28 layers, 8 KV heads, 1D RoPE), while the Talker has 20 layers, 2 KV heads, and 3D mRoPE. Direct drop-in is unlikely; adaptation is required.

5. **The generation loop is HuggingFace GenerationMixin** — wrapping the megakernel inside `Qwen3TTSTalkerModel.forward()` preserves all existing sampling, KV cache, and dual-track text logic with minimal code changes.

6. **Start with 0.6B-Base** — smallest model, fewest compatibility concerns, and the megakernel's native target size.
