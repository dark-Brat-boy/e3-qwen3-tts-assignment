import numpy as np
import soundfile as sf
import torch
from qwen_tts import Qwen3TTSModel

tts = Qwen3TTSModel.from_pretrained(
    "Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice",
    device_map="mps" if torch.backends.mps.is_available() else "cpu",
    dtype=torch.float32,  # fp16 on MPS breaks subtalker sampling (multinomial NaN)
)

chunks = []


def on_audio_chunk(pcm, sr):
    chunks.append(pcm)
    print(f"chunk {len(chunks):>3}: {pcm.shape[0]:>6} samples ({pcm.shape[0] / sr:.3f}s) @ {sr} Hz")


sr = tts.generate_custom_voice_streaming(
    text="Hello there, this is a streaming text to speech test.",
    language="English",
    speaker="Ryan",
    frames_per_chunk=12,
    on_audio_chunk=on_audio_chunk,
)

assert len(chunks) > 1, f"expected multiple chunks, got {len(chunks)}"
audio = np.concatenate(chunks)
assert audio.shape[0] > 0, "concatenated audio is empty"

sf.write("audio_streaming.wav", audio, sr)
print(f"\nOK: {len(chunks)} chunks, {audio.shape[0]} total samples "
      f"({audio.shape[0] / sr:.2f}s) -> audio_streaming.wav")
