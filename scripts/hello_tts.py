import soundfile as sf
import torch
from qwen_tts import Qwen3TTSModel

tts = Qwen3TTSModel.from_pretrained(
    "Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice",
    device_map="mps" if torch.backends.mps.is_available() else "cpu",
    dtype=torch.float32,  # fp16 on MPS breaks subtalker sampling (multinomial NaN)
)
wavs, sr = tts.generate_custom_voice(text="Hello", language="English", speaker="Ryan")
sf.write("audio.wav", wavs[0], sr)
