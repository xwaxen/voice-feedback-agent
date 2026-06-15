"""Shared Rehnuma/Piper TTS engine with buffered and streaming playback."""

import os
from pathlib import Path
import queue
import re
import sys
import threading

import numpy as np
import sounddevice as sd
from piper import PiperVoice


if os.name == "nt":
    # Ensure ONNX Runtime can find CUDA/cuDNN DLLs packaged with torch wheels.
    torch_lib_dir = Path(sys.prefix) / "Lib" / "site-packages" / "torch" / "lib"
    if torch_lib_dir.exists():
        os.environ["PATH"] = f"{torch_lib_dir}{os.pathsep}" + os.environ.get("PATH", "")
        try:
            os.add_dll_directory(str(torch_lib_dir))
        except (AttributeError, OSError):
            pass

# GPU toggle for Piper/Rehnuma TTS in this file.
USE_GPU_TTS = True


DEFAULT_EN_MODEL = (
    Path(__file__).parent
    / "rehnuma"
    / "default-voices"
    / "en_US-ryan-low"
    / "en_US-ryan-low.onnx"
)

DEFAULT_URDU_MODEL = (
    Path(__file__).parent
    / "rehnuma"
    / "default-voices"
    / "ur_ma-rehnuma_shahid-low"
    / "ur_ma-rehnuma_shahid-low.onnx"
)


class RehnumaTTS:
    SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")

    def __init__(self, model_path=None, sentence_pause_seconds=0.08, use_gpu=None):
        resolved_model_path = Path(model_path) if model_path else DEFAULT_EN_MODEL
        if not resolved_model_path.exists():
            raise FileNotFoundError(f"Rehnuma model not found: {resolved_model_path}")

        if use_gpu is None:
            use_gpu = USE_GPU_TTS

        self.model_path = str(resolved_model_path)
        self.use_gpu = bool(use_gpu)

        # Gracefully fall back to CPU if CUDA backend is unavailable.
        try:
            self.voice = PiperVoice.load(self.model_path, use_cuda=self.use_gpu)
        except Exception:
            self.voice = PiperVoice.load(self.model_path, use_cuda=False)
            self.use_gpu = False

        self.sampling_rate = self.voice.config.sample_rate
        self.sentence_pause_seconds = sentence_pause_seconds

    @staticmethod
    def _normalize_text(text):
        return " ".join((text or "").split())

    def split_sentences(self, text):
        normalized = self._normalize_text(text)
        if not normalized:
            return []
        parts = self.SENTENCE_SPLIT_RE.split(normalized)
        return [part.strip() for part in parts if part.strip()]

    def synthesize_sentence(self, sentence):
        pcm_chunks = []
        for audio_chunk in self.voice.synthesize(sentence):
            pcm = np.frombuffer(audio_chunk.audio_int16_bytes, dtype=np.int16)
            if pcm.size:
                pcm_chunks.append(pcm)

        if not pcm_chunks:
            return np.array([], dtype=np.float32)

        merged_pcm = np.concatenate(pcm_chunks)
        return np.clip(merged_pcm.astype(np.float32) / 32768.0, -1.0, 1.0)

    def synthesize(self, text):
        sentences = self.split_sentences(text)
        if not sentences:
            return np.array([], dtype=np.float32)

        pause_samples = int(self.sentence_pause_seconds * self.sampling_rate)
        pause = np.zeros(pause_samples, dtype=np.float32)

        stitched_audio = []
        for idx, sentence in enumerate(sentences):
            sentence_audio = self.synthesize_sentence(sentence)
            if sentence_audio.size == 0:
                continue
            stitched_audio.append(sentence_audio)
            if idx < len(sentences) - 1 and pause_samples > 0:
                stitched_audio.append(pause)

        if not stitched_audio:
            return np.array([], dtype=np.float32)

        return np.concatenate(stitched_audio)

    def speak(self, text, language="en", play_immediately=True):
        del language
        audio_data = self.synthesize(text)
        if play_immediately and audio_data.size:
            sd.play(audio_data, self.sampling_rate)
            sd.wait()
            return None
        return audio_data


class RehnumaUrduTTS(RehnumaTTS):
    """Backward-compatible Urdu class using the shared RehnumaTTS base."""

    def __init__(self, model_path=None, use_gpu=None):
        super().__init__(model_path=model_path or DEFAULT_URDU_MODEL, use_gpu=use_gpu)

    def speak_and_play(self, text, output_file=None):
        """
        Keep old API shape for callers.
        output_file is intentionally ignored (no file output).
        """
        self.speak(text, play_immediately=True)
        return output_file or ""


class StreamingTTS:
    """Pipelined sentence streaming: play current sentence while synthesizing next."""

    def __init__(self, tts_engine, inter_sentence_pause_seconds=0.08, queue_size=2):
        self.tts = tts_engine
        self.sampling_rate = tts_engine.sampling_rate
        self.inter_sentence_pause_seconds = inter_sentence_pause_seconds
        self.queue_size = queue_size

    def speak_streaming(self, text):
        sentences = self.tts.split_sentences(text)
        if not sentences:
            return

        audio_queue = queue.Queue(maxsize=self.queue_size)
        producer_error = {"exception": None}

        pause_samples = int(self.inter_sentence_pause_seconds * self.sampling_rate)
        pause = np.zeros(pause_samples, dtype=np.float32) if pause_samples > 0 else None

        def producer():
            try:
                for sentence in sentences:
                    sentence_audio = self.tts.synthesize_sentence(sentence)
                    if sentence_audio.size:
                        audio_queue.put(sentence_audio)
            except Exception as exc:
                producer_error["exception"] = exc
            finally:
                audio_queue.put(None)

        producer_thread = threading.Thread(target=producer, daemon=True)
        producer_thread.start()

        while True:
            chunk = audio_queue.get()
            if chunk is None:
                break

            if pause is not None and pause.size:
                play_chunk = np.concatenate((chunk, pause))
            else:
                play_chunk = chunk

            sd.play(play_chunk, self.sampling_rate)
            sd.wait()

        producer_thread.join(timeout=1.0)

        if producer_error["exception"] is not None:
            raise producer_error["exception"]


class XTTSV2(RehnumaTTS):
    """Backward-compatible alias for existing imports."""

    def __init__(self, speaker_embedding_path=None, use_gpu=USE_GPU_TTS, model_path=None):
        del speaker_embedding_path
        super().__init__(model_path=model_path, use_gpu=use_gpu)
