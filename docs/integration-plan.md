# Talker Megakernel Integration Plan

**Integration point:** `Qwen3TTSTalkerForConditionalGeneration.forward()`  
**Scope:** Replace main Talker decode only. Sub-talker (`code_predictor`) unchanged.  
**Assumption:** Megakernel `Decoder` exposes `last_hidden` after a forward step.

---

## Current vs Target

```
Current:
  Qwen3TTSTalkerForConditionalGeneration.forward()
      ↓
  Qwen3TTSTalkerModel.forward()          # 20-layer torch loop
      ↓
  outputs.last_hidden_state
      ↓
  codec_head()

Target:
  Qwen3TTSTalkerForConditionalGeneration.forward()
      ↓
  TalkerDecoderBackend                     # torch | megakernel
      ↓
  backend.last_hidden
      ↓
  codec_head()
```

---

## Step-by-Step Plan

### Step 0 — Prerequisites (megakernel fork, out of Qwen3-TTS tree)

Extend `experiments/qwen_megakernel/qwen_megakernel/model.py` so `Decoder` supports Talker shapes and continuous inputs:

| Talker property | Megakernel today | Required |
|-----------------|------------------|----------|
| `num_hidden_layers` | 28 | **20** |
| `num_key_value_heads` | 8 | **2** |
| `head_dim` | 128 | **64** |
| `intermediate_size` | 3072 | **2048** |
| RoPE | 1D | **mRoPE** (or verify 1D-equivalent for TTS sequences) |
| Input | `token_id` → embed lookup | **`inputs_embeds` (B×1×1024)** |

Add to `Decoder`:

```python
@property
def last_hidden(self) -> torch.Tensor:  # shape (HIDDEN_SIZE,) or (1, 1, H)
    return self._norm_out  # post-final-norm, pre-lm_head

def forward_embed(self, inputs_embeds: torch.Tensor, position: int) -> torch.Tensor:
    """Single decode step from continuous embedding. Updates internal KV cache."""
    ...
```

Weight loader: remap `talker.model.layers.{i}.*` from a Qwen3-TTS checkpoint (not Qwen3-0.6B LM).

---

### Step 1 — Add backend adapter (1 new file)

**File:** `qwen_tts/core/models/talker_decoder_backend.py` (~80 lines)

Single abstraction; two implementations selected at init:

```python
class TalkerDecoderBackend(abc.ABC):
  @abstractmethod
  def prefill(self, inputs_embeds, position_ids, past_key_values, cache_position, **kwargs) -> BackendOutput: ...

  @abstractmethod
  def decode_step(self, inputs_embeds, position_ids, cache_position, **kwargs) -> BackendOutput: ...

@dataclass
class BackendOutput:
  last_hidden: torch.Tensor       # (B, 1, hidden_size)
  past_key_values: Any | None     # torch path only; megakernel manages its own cache
```

| Class | Role |
|-------|------|
| `TorchTalkerDecoderBackend` | Thin wrapper around existing `Qwen3TTSTalkerModel.forward()` |
| `MegakernelTalkerDecoderBackend` | Calls `Decoder.forward_embed()`; reads `decoder.last_hidden` |

`TorchTalkerDecoderBackend` is the **local-dev fallback** — no CUDA extension, no RTX 5090.

Factory:

```python
def build_talker_decoder_backend(config, talker_model: Qwen3TTSTalkerModel) -> TalkerDecoderBackend:
  if config.decoder_backend == "megakernel":
    return MegakernelTalkerDecoderBackend.from_talker(talker_model, config)
  return TorchTalkerDecoderBackend(talker_model)
```

---

### Step 2 — Config flag (1 field)

**File:** `qwen_tts/core/models/configuration_qwen3_tts.py`

Add to `Qwen3TTSTalkerConfig`:

```python
decoder_backend: str = "torch"  # "torch" | "megakernel"
```

Default `"torch"` so existing installs and Mac/local dev work unchanged.

---

### Step 3 — Wire backend in Talker `__init__` (3 lines)

**File:** `qwen_tts/core/models/modeling_qwen3_tts.py` — `Qwen3TTSTalkerForConditionalGeneration.__init__`

After `self.model = Qwen3TTSTalkerModel(config)`:

```python
from .talker_decoder_backend import build_talker_decoder_backend
self._decoder_backend = build_talker_decoder_backend(config, self.model)
```

Keep `self.model` alive — torch backend delegates to it; megakernel uses its weights at load time.

---

### Step 4 — Swap decode call in `forward()` (the only hot-path edit)

**File:** `modeling_qwen3_tts.py` — `Qwen3TTSTalkerForConditionalGeneration.forward()` (~lines 1713–1727)

**Leave unchanged:**
- Prefill branch (`inputs_embeds.shape[1] > 1`) — lines 1664–1667
- Sub-talker block — lines 1669–1692
- `get_rope_index` / `rope_deltas` — lines 1693–1711
- `codec_head`, loss, return tuple — lines 1726–1744

**Replace** the unconditional `self.model(...)` block:

```python
# BEFORE (lines 1713–1724)
outputs = self.model(input_ids=None, attention_mask=..., inputs_embeds=inputs_embeds, ...)
hidden_states = outputs.last_hidden_state

# AFTER
is_prefill = inputs_embeds is not None and inputs_embeds.shape[1] > 1
if is_prefill:
    out = self._decoder_backend.prefill(
        inputs_embeds=inputs_embeds,
        position_ids=position_ids,
        past_key_values=past_key_values,
        cache_position=cache_position,
        attention_mask=attention_mask,
        use_cache=use_cache,
        **kwargs,
    )
else:
    out = self._decoder_backend.decode_step(
        inputs_embeds=inputs_embeds,
        position_ids=position_ids,
        cache_position=cache_position,
        **kwargs,
    )
hidden_states = out.last_hidden
past_key_values = out.past_key_values if out.past_key_values is not None else past_key_values
```

**Routing rule:**

| Phase | Condition | Backend |
|-------|-----------|---------|
| Prefill | `inputs_embeds.shape[1] > 1` | Always **torch** (megakernel is single-token) |
| Decode | `inputs_embeds.shape[1] == 1` | **megakernel** if configured, else torch |

Implement this inside the backend classes so `forward()` stays a single dispatch.

---

### Step 5 — KV cache handoff (prefill → decode)

After prefill completes, megakernel must see the same KV state as torch.

**Option A (smallest, recommended first):** Megakernel backend on first `decode_step` copies KV from HF `DynamicCache` into its `_k_cache`/`_v_cache` and sets `_position = cache_position[-1] + 1`. One-time sync in `MegakernelTalkerDecoderBackend.decode_step` when `not self._synced`.

**Option B:** Run prefill through megakernel too (loop `forward_embed` per prompt token). Slower prefill, simpler cache story. Defer until Option A is validated.

Torch fallback: `past_key_values` flows through unchanged via `GenerationMixin`.

---

### Step 6 — Enable megakernel at load time (optional API surface)

**File:** `qwen_tts/inference/qwen3_tts_model.py` (optional, 5 lines)

Pass through env or kwarg:

```python
model = Qwen3TTSModel.from_pretrained(..., talker_decoder_backend="megakernel")
```

Or set `config.talker_config.decoder_backend = "megakernel"` before model init.

No change required for local dev — default stays `"torch"`.

---

### Step 7 — Validation

1. **Parity:** Same prompt, `decoder_backend="torch"` vs `"megakernel"` → identical codec token sequences (within sampling seed).
2. **Sub-talker isolation:** Breakpoint in `code_predictor.generate` — must fire identically for both backends.
3. **Prefill:** Long prompt (`inputs_embeds.shape[1] > 50`) — torch path only, no megakernel call.
4. **Local dev:** Import and `generate_*()` on CPU/MPS with `decoder_backend="torch"` — no `qwen_megakernel_C` import.

---

## Smallest Code Change Summary

| # | File | Change | Lines (est.) |
|---|------|--------|--------------|
| 0 | `qwen_megakernel/model.py` + CUDA | Talker dims, `forward_embed`, `last_hidden` | upstream |
| 1 | **NEW** `talker_decoder_backend.py` | Backend ABC + torch/megakernel impl | ~80 |
| 2 | `configuration_qwen3_tts.py` | `decoder_backend` field | ~3 |
| 3 | `modeling_qwen3_tts.py` `__init__` | Build backend | ~3 |
| 4 | `modeling_qwen3_tts.py` `forward()` | Replace `self.model()` dispatch | ~15 |
| 5 | `talker_decoder_backend.py` | KV sync after prefill | ~20 |
| 6 | `qwen3_tts_model.py` | Optional kwarg passthrough | ~5 (optional) |

**Total in Qwen3-TTS tree: ~1 new file, ~40 lines touched across 2 existing files.**

Sub-talker (`code_predictor`), `codec_head`, `GenerationMixin`, prompt assembly, and vocoder decode are **untouched**.

---

## What We Deliberately Do Not Change

- `Qwen3TTSTalkerModel.forward()` layer loop — stays as torch implementation used by `TorchTalkerDecoderBackend`
- `code_predictor.generate()` — 31 tokens/step, unchanged
- `_update_model_kwargs_for_generation()` — `past_hidden`, `trailing_text_hidden` flow unchanged
- `Qwen3TTSForConditionalGeneration.generate()` — prompt assembly unchanged
- Speech tokenizer / Pipecat — separate streaming work

---

## Risk Checklist

| Risk | Mitigation |
|------|------------|
| mRoPE mismatch | Validate position_ids from existing `get_rope_index`; add parity test |
| GQA 2 vs 8 KV heads | Megakernel fork; don't share Qwen3-0.6B LM weights |
| Continuous embeds vs token lookup | `forward_embed` bypasses `embed_weight` for decode input |
| Megakernel unavailable | `decoder_backend="torch"` default; lazy import in megakernel backend |
| Prefill/decode cache drift | Explicit KV copy at first decode step (Step 5) |
