"""Smallest possible Pipecat voice demo: mic -> Whisper STT -> Ollama LLM -> Qwen3-TTS -> speakers.

Single user, local only. No server, no auth, no persistence.

Run:
    # 1. portaudio (macOS):           brew install portaudio
    # 2. deps:                        pip install "pipecat-ai[silero,whisper,ollama,local]"
    # 3. local LLM:                   ollama pull llama3.2   (and have `ollama` running)
    # 4. go:                          python scripts/pipecat_demo.py
"""

import asyncio
import os
import threading

import numpy as np
import soundfile as sf
import torch
from loguru import logger
from qwen_tts import Qwen3TTSModel

from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.frames.frames import (
    BotStartedSpeakingFrame,
    BotStoppedSpeakingFrame,
    Frame,
    InputAudioRawFrame,
    TTSAudioRawFrame,
)
from pipecat.observers.loggers.llm_log_observer import LLMLogObserver
from pipecat.observers.loggers.transcription_log_observer import TranscriptionLogObserver
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.runner import PipelineRunner
from pipecat.pipeline.task import PipelineParams, PipelineTask
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import LLMContextAggregatorPair
from pipecat.processors.audio.vad_processor import VADProcessor
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.services.ollama.llm import OLLamaLLMService
from pipecat.services.tts_service import TTSService
from pipecat.services.whisper.stt import WhisperSTTService
from pipecat.transports.local.audio import LocalAudioTransport, LocalAudioTransportParams

TTS_SAMPLE_RATE = 24000  # Qwen3-TTS output rate


class MicGateWhileBotSpeaks(FrameProcessor):
    """Drops mic audio while the bot is speaking so TTS output can't be re-transcribed.

    There is no acoustic echo cancellation in this local demo, so the mic would otherwise
    pick up the speakers and feed the bot's own speech back into STT -> LLM (a self-loop).
    The output transport emits Bot{Started,Stopped}SpeakingFrame upstream; we use them to
    gate the downstream InputAudioRawFrames before they reach VAD/STT.
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._bot_speaking = False

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        if isinstance(frame, BotStartedSpeakingFrame):
            self._bot_speaking = True
        elif isinstance(frame, BotStoppedSpeakingFrame):
            self._bot_speaking = False
        if self._bot_speaking and isinstance(frame, InputAudioRawFrame):
            return  # drop echo; do not forward to VAD/STT
        await self.push_frame(frame, direction)


class Qwen3StreamingTTSService(TTSService):
    """Bridges the blocking, callback-based generate_custom_voice_streaming() to Pipecat frames."""

    def __init__(self, tts: Qwen3TTSModel, speaker: str, language: str = "English",
                 frames_per_chunk: int = 12, **kwargs):
        super().__init__(sample_rate=TTS_SAMPLE_RATE, **kwargs)
        self._tts = tts
        self._speaker = speaker
        self._language = language
        self._frames_per_chunk = frames_per_chunk

    def can_generate_metrics(self) -> bool:
        return True

    async def run_tts(self, text: str, context_id: str):
        logger.debug(f"{self}: TTS run_tts invoked, text=[{text}]")
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue = asyncio.Queue()
        chunk_index = {"n": 0}  # TEMP debug

        def on_audio_chunk(pcm: np.ndarray, sr: int):
            # --- TEMP debug: characterize raw float pcm BEFORE int16 conversion ---
            i = chunk_index["n"]
            logger.info(
                f"[TTS-DEBUG] chunk={i} len={len(pcm)} sr={sr} dtype={pcm.dtype} "
                f"min={float(pcm.min()):.6f} max={float(pcm.max()):.6f} "
                f"mean_abs={float(np.abs(pcm).mean()):.6f}"
            )
            if i == 0:
                out = os.path.abspath("streamed_chunk.wav")
                sf.write(out, pcm, sr)  # float, identical format to baseline audio.wav
                logger.info(f"[TTS-DEBUG] wrote first streamed chunk (pre-int16) -> {out}")
            chunk_index["n"] += 1
            # --- end TEMP debug ---
            # float32 [-1, 1] @ 24kHz  ->  int16 PCM bytes (what TTSAudioRawFrame expects)
            pcm_i16 = (np.clip(pcm, -1.0, 1.0) * 32767.0).astype(np.int16).tobytes()
            loop.call_soon_threadsafe(queue.put_nowait, pcm_i16)

        def _generate():
            try:
                self._tts.generate_custom_voice_streaming(
                    text=text,
                    speaker=self._speaker,
                    language=self._language,
                    frames_per_chunk=self._frames_per_chunk,
                    on_audio_chunk=on_audio_chunk,
                )
            finally:
                loop.call_soon_threadsafe(queue.put_nowait, None)  # sentinel = done

        await self.start_ttfb_metrics()
        gen_future = loop.run_in_executor(None, _generate)

        first = True
        while True:
            chunk = await queue.get()
            if chunk is None:
                break
            if first:
                await self.stop_ttfb_metrics()
                first = False
            yield TTSAudioRawFrame(audio=chunk, sample_rate=self.sample_rate, num_channels=1)

        await gen_future


async def main():
    tts_model = Qwen3TTSModel.from_pretrained(
        "Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice",
        device_map="mps" if torch.backends.mps.is_available() else "cpu",
        dtype=torch.float32,
    )

    transport = LocalAudioTransport(
        LocalAudioTransportParams(
            audio_in_enabled=True,
            audio_out_enabled=True,
            audio_in_sample_rate=16000,    # Whisper input rate
            audio_out_sample_rate=TTS_SAMPLE_RATE,
        )
    )

    # Pipecat 1.3: VAD runs as its own processor, NOT inside the transport.
    # Without this, no VADUser*SpeakingFrame is produced and the segmented STT never transcribes.
    vad = VADProcessor(vad_analyzer=SileroVADAnalyzer())

    stt = WhisperSTTService()                       # local faster-whisper, no key
    llm = OLLamaLLMService(model="llama3.2")         # local Ollama, no key
    tts = Qwen3StreamingTTSService(tts_model, speaker="Ryan", language="English")

    context = LLMContext(
        [{"role": "system", "content": "You are a helpful voice assistant. Keep replies short."}]
    )
    aggregator = LLMContextAggregatorPair(context)

    pipeline = Pipeline([
        transport.input(),         # mic
        MicGateWhileBotSpeaks(),   # drop mic audio while bot speaks -> no self-conversation loop
        vad,                       # detect speech -> emit VADUser*SpeakingFrame (required by STT)
        stt,                       # speech -> text
        aggregator.user(),         # add user turn to context
        llm,                       # text -> response
        tts,                       # response -> audio (Qwen3-TTS streaming)
        transport.output(),        # speakers
        aggregator.assistant(),    # add assistant turn to context
    ])

    task = PipelineTask(
        pipeline,
        params=PipelineParams(allow_interruptions=True),
        observers=[TranscriptionLogObserver(), LLMLogObserver()],
    )
    await PipelineRunner().run(task)


if __name__ == "__main__":
    asyncio.run(main())
