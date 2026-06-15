import warnings
warnings.filterwarnings('ignore', category=FutureWarning)
warnings.filterwarnings('ignore', category=UserWarning)

from faster_whisper import WhisperModel
import sounddevice as sd
import numpy as np
import torch
import time
from typing import Any, Tuple, cast

# GPU toggle for STT in this file.
USE_GPU_STT = True

# Single source of truth for STT model size across the project.
# Change only this value to switch STT model globally.
STT_MODEL_SIZE = "small"

class SpeechToText:
    def __init__(self, model_size=None, use_gpu=None):
        selected_model_size = (model_size or STT_MODEL_SIZE).lower()

        if use_gpu is None:
            use_gpu = USE_GPU_STT

        device = "cuda" if use_gpu and torch.cuda.is_available() else "cpu"
        compute_type = "float16" if device == "cuda" else "int8"
        self.whisper = WhisperModel(selected_model_size, device=device, compute_type=compute_type)

        load_result = cast(Tuple[Any, Any], torch.hub.load(
            repo_or_dir='snakers4/silero-vad',
            model='silero_vad',
            force_reload=False,
            onnx=False
        ))
        self.vad_model, utils = load_result
        self.get_speech_timestamps = utils[0] if isinstance(utils, (list, tuple)) and utils else None
        
        self.sample_rate = 16000
        self.silence_duration = 1.5
        self.speech_threshold = 0.7
        self.min_audio_duration = 0.3
        self.no_speech_timeout = 5
    
    def listen(self, timeout=30, language="en", task="transcribe"):
        audio_buffer = []
        silence_chunks = 0
        speech_started = False
        
        vad_samples = 512
        chunk_size = vad_samples
        max_silence_chunks = int(self.silence_duration / (vad_samples / self.sample_rate))
        
        def audio_callback(indata, *_):
            audio_buffer.append(indata.copy())
        
        # Record with sounddevice using VAD-compatible chunk size
        with sd.InputStream(
            callback=audio_callback,
            channels=1,
            samplerate=self.sample_rate,
            blocksize=chunk_size
        ):
            start_time = time.time()
            
            while time.time() - start_time < timeout:
                time.sleep(0.032)  # 32ms = 512 samples at 16kHz
                
                if len(audio_buffer) == 0:
                    continue
                
                # Get latest chunk for VAD analysis
                latest_chunk = audio_buffer[-1].flatten()
                
                # Ensure exactly 512 samples
                if len(latest_chunk) != vad_samples:
                    continue
                
                chunk_tensor = torch.from_numpy(latest_chunk)
                
                speech_prob = self.vad_model(chunk_tensor, self.sample_rate).item()
                
                if speech_prob > self.speech_threshold:
                    if not speech_started:
                        speech_started = True
                    silence_chunks = 0
                else:
                    if speech_started:
                        silence_chunks += 1
                        if silence_chunks >= max_silence_chunks:
                            break
                
                if time.time() - start_time > self.no_speech_timeout and not speech_started:
                    return ""
        
        # Convert buffer to audio array
        if len(audio_buffer) == 0 or not speech_started:
            return ""
        
        audio = np.concatenate(audio_buffer, axis=0).flatten()
        
        if len(audio) < self.sample_rate * self.min_audio_duration:
            return ""
        
        transcribe_kwargs = {
            "audio": audio,
            "beam_size": 5,
            "temperature": 0.0,
            "condition_on_previous_text": False,
            "no_speech_threshold": 0.6,
            "log_prob_threshold": -1.0,
            "vad_filter": True,
            "vad_parameters": dict(min_silence_duration_ms=500),
            "task": task,
        }

        if language:
            transcribe_kwargs["language"] = "en" if language == "en" else language

        segments, info = self.whisper.transcribe(**transcribe_kwargs)
        
        text = " ".join([segment.text.strip() for segment in segments])
        return text.strip()
