"""Twilio Media Streams bridge for the full SIEHS voice pipeline.

This server uses your existing project stack end-to-end on Twilio calls:
- STT: faster-whisper (SpeechToText)
- Logic: classification + main chain + RAG
- TTS: Rehnuma (Piper)
- Translation: NLLB (for Urdu mode)

No Twilio <Say>, no Twilio <Gather>, and no keypad input.
"""

from __future__ import annotations

import argparse
import asyncio
import audioop
import base64
import contextlib
import json
import os
import re
import time
import traceback
from dataclasses import dataclass, field
from datetime import datetime
from difflib import SequenceMatcher
from typing import Any, Callable, Dict, List, Optional
from urllib.parse import parse_qs

import numpy as np
from fastapi import FastAPI, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import PlainTextResponse, Response
import uvicorn

from classification import (
    classify_consent_response,
    classify_feedback_response,
    classify_intent_response,
    classify_language_preference,
    llm as classification_llm,
    load_questions,
)
from main import (
    SessionMemory,
    chain,
    clean_response,
    get_helpful_context,
    llm as main_llm,
    prepare_text_for_tts,
)
from stt import STT_MODEL_SIZE, SpeechToText
from translation import NLLBTranslator
from tts import RehnumaTTS, RehnumaUrduTTS


LANGUAGE_ENGLISH = "ENGLISH"
LANGUAGE_URDU = "URDU"
WEBHOOK_VERSION = "3.4"
USE_INTERRUPTION = True

TWILIO_MULAW_RATE = 8000
TWILIO_CHUNK_BYTES = 160  # 20ms @ 8kHz, 8-bit mulaw
RMS_SPEECH_THRESHOLD = 180
BARGE_IN_RMS_THRESHOLD = 180
BARGE_IN_REQUIRED_FRAMES = 8
NO_SPEECH_TIMEOUT_SECONDS = 10.0
END_SILENCE_SECONDS = 0.8
MIN_UTTERANCE_SECONDS = 0.35
OLLAMA_RETRY_ATTEMPTS = 1
OLLAMA_RETRY_DELAY_SECONDS = 0.6

URDU_LANGUAGE_PROMPT_SCRIPT = (
    "آپ نے ہماری ایمبولینس سروس استعمال کی تھی، اسی لیے میں آپ سے فیڈبیک لینے کے لیے کال کر رہا ہوں۔ "
    "آپ فیڈبیک انگلش میں دینا چاہیں گے یا اردو میں؟"
)


@dataclass
class PipelineResources:
    stt: SpeechToText
    tts_en: RehnumaTTS
    tts_ur: RehnumaUrduTTS
    questions: List[Dict[str, object]]
    translator: NLLBTranslator


@dataclass
class CallRuntime:
    call_sid: str
    stream_sid: str = ""
    language_mode: str = LANGUAGE_ENGLISH
    translator: Optional[NLLBTranslator] = None
    memory: SessionMemory = field(default_factory=SessionMemory)
    question_index: int = 0
    responses: Dict[int, Dict[str, str]] = field(default_factory=dict)
    inbound_pcm_queue: asyncio.Queue[bytes] = field(
        default_factory=lambda: asyncio.Queue(maxsize=2000)
    )
    stream_started: asyncio.Event = field(default_factory=asyncio.Event)
    stop_requested: asyncio.Event = field(default_factory=asyncio.Event)
    barge_in_event: asyncio.Event = field(default_factory=asyncio.Event)
    barge_in_frames: int = 0
    started_at_utc: str = field(default_factory=lambda: datetime.utcnow().isoformat())
    feedback_saved: bool = False
    last_feedback_file: str = ""
    stt_empty_count: int = 0
    unclear_answer_count: int = 0
    consent_attempts: int = 0
    barge_in_count: int = 0
    last_agent_text: str = ""


app = FastAPI()
PIPELINE: Optional[PipelineResources] = None

URDU_DIGIT_WORDS = {
    "0": "صفر",
    "1": "ایک",
    "2": "دو",
    "3": "تین",
    "4": "چار",
    "5": "پانچ",
    "6": "چھ",
    "7": "سات",
    "8": "آٹھ",
    "9": "نو",
    "۰": "صفر",
    "۱": "ایک",
    "۲": "دو",
    "۳": "تین",
    "۴": "چار",
    "۵": "پانچ",
    "۶": "چھ",
    "۷": "سات",
    "۸": "آٹھ",
    "۹": "نو",
}


def _ensure_pipeline() -> PipelineResources:
    if PIPELINE is None:
        raise RuntimeError("Pipeline is not initialized.")
    return PIPELINE


def _normalize_text(text: str) -> str:
    return " ".join((text or "").split())


def _normalize_urdu_tts_text(text: str) -> str:
    if not text:
        return ""

    converted = []
    for ch in text:
        if ch in URDU_DIGIT_WORDS:
            converted.append(" " + URDU_DIGIT_WORDS[ch] + " ")
        else:
            converted.append(ch)

    return re.sub(r"\s+", " ", "".join(converted)).strip()


def _contains_urdu_script(text: str) -> bool:
    return bool(re.search(r"[\u0600-\u06FF]", text or ""))


def normalize_user_input_for_logic(
    user_input: str,
    language_mode: str,
    translator: Optional[NLLBTranslator],
) -> str:
    clean_text = _normalize_text(user_input)
    if not clean_text:
        return ""

    if language_mode == LANGUAGE_URDU and translator is not None:
        return translator.maybe_translate_to_english(clean_text)

    return clean_text


def convert_agent_output(
    text_en: str,
    language_mode: str,
    translator: Optional[NLLBTranslator],
) -> str:
    if language_mode == LANGUAGE_URDU and translator is not None:
        return translator.english_to_urdu(text_en)
    return text_en


def prepare_agent_tts_text(text: str, language_mode: str) -> str:
    if language_mode == LANGUAGE_URDU:
        return text
    return prepare_text_for_tts(text)


def _build_conversation_context(memory: SessionMemory) -> str:
    return memory.get_recent_context()


async def _call_blocking_with_retry(
    func: Callable[..., Any],
    *args: Any,
    fallback: Any = None,
    label: str = "operation",
    **kwargs: Any,
) -> Any:
    attempts = OLLAMA_RETRY_ATTEMPTS + 1
    for idx in range(attempts):
        try:
            return await asyncio.to_thread(func, *args, **kwargs)
        except Exception as exc:
            attempt_num = idx + 1
            print(
                f"{label} failed (attempt {attempt_num}/{attempts}): {exc}"
            )
            if idx < attempts - 1:
                await asyncio.sleep(OLLAMA_RETRY_DELAY_SECONDS)

    if fallback is not None:
        print(f"{label}: using fallback value -> {fallback}")
        return fallback

    raise RuntimeError(f"{label} failed and no fallback was provided")


def _filter_stt_artifacts(runtime: CallRuntime, text: str) -> str:
    normalized = _normalize_text(text).lower()
    if not normalized:
        return ""

    if runtime.last_agent_text:
        similarity = SequenceMatcher(
            None,
            normalized,
            runtime.last_agent_text,
        ).ratio()
        if len(normalized.split()) <= 4 and similarity >= 0.72:
            print(f"[{runtime.call_sid}] STT likely playback overlap filtered.")
            return ""

    return text.strip()


def _float_audio_to_mulaw(audio: np.ndarray, source_rate: int) -> bytes:
    clipped = np.clip(audio.astype(np.float32), -1.0, 1.0)
    pcm16 = (clipped * 32767.0).astype(np.int16).tobytes()

    if source_rate != TWILIO_MULAW_RATE:
        pcm16, _ = audioop.ratecv(
            pcm16,
            2,
            1,
            source_rate,
            TWILIO_MULAW_RATE,
            None,
        )

    return audioop.lin2ulaw(pcm16, 2)


def _pcm8k_to_float16k(pcm8k: bytes) -> np.ndarray:
    pcm16k, _ = audioop.ratecv(
        pcm8k,
        2,
        1,
        TWILIO_MULAW_RATE,
        16000,
        None,
    )
    arr = np.frombuffer(pcm16k, dtype=np.int16).astype(np.float32)
    return np.clip(arr / 32768.0, -1.0, 1.0)


async def _send_mulaw_payload(
    websocket: WebSocket,
    stream_sid: str,
    mulaw_audio: bytes,
    runtime: Optional[CallRuntime] = None,
    allow_barge_in: bool = True,
) -> bool:
    if not stream_sid:
        raise RuntimeError("Missing stream SID before sending audio.")

    total = len(mulaw_audio)
    cursor = 0

    while cursor < total:
        if allow_barge_in and runtime is not None and runtime.barge_in_event.is_set():
            return True

        chunk = mulaw_audio[cursor : cursor + TWILIO_CHUNK_BYTES]
        cursor += TWILIO_CHUNK_BYTES

        if len(chunk) < TWILIO_CHUNK_BYTES:
            chunk += b"\xff" * (TWILIO_CHUNK_BYTES - len(chunk))

        payload = base64.b64encode(chunk).decode("ascii")
        message = {
            "event": "media",
            "streamSid": stream_sid,
            "media": {"payload": payload},
        }
        await websocket.send_text(json.dumps(message))
        await asyncio.sleep(0.02)

    return False


async def _send_text_with_rehnuma(
    websocket: WebSocket,
    runtime: CallRuntime,
    text: str,
) -> bool:
    pipeline = _ensure_pipeline()
    is_urdu_text = _contains_urdu_script(text)

    if is_urdu_text:
        tts_engine = pipeline.tts_ur
        tts_text = _normalize_urdu_tts_text(text)
    else:
        tts_engine = pipeline.tts_en
        tts_text = prepare_agent_tts_text(text, LANGUAGE_ENGLISH)

    print(
        f"[{runtime.call_sid}] Agent (mode={runtime.language_mode}, "
        f"tts={'URDU' if is_urdu_text else 'ENGLISH'}) -> "
        f"{_normalize_text(text)[:180]}"
    )
    runtime.last_agent_text = _normalize_text(text).lower()
    runtime.barge_in_event.clear()
    runtime.barge_in_frames = 0
    sentences = tts_engine.split_sentences(tts_text)

    for sentence in sentences:
        if runtime.stop_requested.is_set():
            return False

        audio = await asyncio.to_thread(tts_engine.synthesize_sentence, sentence)
        if audio.size == 0:
            continue

        mulaw = _float_audio_to_mulaw(audio, tts_engine.sampling_rate)
        interrupted = await _send_mulaw_payload(
            websocket,
            runtime.stream_sid,
            mulaw,
            runtime=runtime,
            allow_barge_in=USE_INTERRUPTION,
        )
        if interrupted:
            runtime.barge_in_count += 1
            print(f"[{runtime.call_sid}] Barge-in detected; stopping agent playback.")
            return True

        # Short pause between sentences for call clarity.
        pause_samples = int(0.08 * TWILIO_MULAW_RATE)
        if pause_samples > 0:
            interrupted = await _send_mulaw_payload(
                websocket,
                runtime.stream_sid,
                b"\xff" * pause_samples,
                runtime=runtime,
                allow_barge_in=USE_INTERRUPTION,
            )
            if interrupted:
                runtime.barge_in_count += 1
                print(f"[{runtime.call_sid}] Barge-in detected during pause; stopping playback.")
                return True

    return False


def _drain_inbound_queue(runtime: CallRuntime) -> None:
    while True:
        try:
            runtime.inbound_pcm_queue.get_nowait()
        except asyncio.QueueEmpty:
            break


async def _listen_user_utterance(
    runtime: CallRuntime,
    task: str,
    language: str,
    preserve_buffer: bool = False,
) -> str:
    pipeline = _ensure_pipeline()

    if not preserve_buffer:
        _drain_inbound_queue(runtime)

    speech_started = False
    collected = bytearray()
    silence_chunks = 0
    start_time = time.perf_counter()
    max_silence_chunks = max(1, int(END_SILENCE_SECONDS / 0.02))

    while not runtime.stop_requested.is_set():
        elapsed = time.perf_counter() - start_time

        if not speech_started and elapsed >= NO_SPEECH_TIMEOUT_SECONDS:
            print(f"[{runtime.call_sid}] No speech detected within timeout.")
            runtime.stt_empty_count += 1
            return ""

        try:
            chunk = await asyncio.wait_for(runtime.inbound_pcm_queue.get(), timeout=0.4)
        except asyncio.TimeoutError:
            if speech_started and silence_chunks >= max_silence_chunks:
                break
            continue

        rms = audioop.rms(chunk, 2)

        if rms >= RMS_SPEECH_THRESHOLD:
            speech_started = True
            silence_chunks = 0
            collected.extend(chunk)
            continue

        if speech_started:
            collected.extend(chunk)
            silence_chunks += 1
            if silence_chunks >= max_silence_chunks:
                break

    if not speech_started:
        print(f"[{runtime.call_sid}] No speech start detected.")
        runtime.stt_empty_count += 1
        return ""

    min_bytes = int(MIN_UTTERANCE_SECONDS * TWILIO_MULAW_RATE * 2)
    if len(collected) < min_bytes:
        runtime.stt_empty_count += 1
        return ""

    audio_float = _pcm8k_to_float16k(bytes(collected))

    transcribe_kwargs = {
        "audio": audio_float,
        "beam_size": 5,
        "temperature": 0.0,
        "condition_on_previous_text": False,
        "no_speech_threshold": 0.6,
        "log_prob_threshold": -1.0,
        "task": task,
    }
    if language:
        transcribe_kwargs["language"] = language

    segments, _ = await asyncio.to_thread(
        pipeline.stt.whisper.transcribe,
        **transcribe_kwargs,
    )
    text = " ".join(segment.text.strip() for segment in segments)
    final_text = _filter_stt_artifacts(runtime, text)
    if not final_text:
        runtime.stt_empty_count += 1
    print(
        f"[{runtime.call_sid}] STT ({task}/{language or 'auto'}) -> "
        f"{final_text or '<empty>'}"
    )
    return final_text


async def _receiver_loop(websocket: WebSocket, runtime: CallRuntime) -> None:
    while not runtime.stop_requested.is_set():
        try:
            raw = await websocket.receive_text()
        except WebSocketDisconnect:
            runtime.stop_requested.set()
            break

        event = json.loads(raw)
        event_type = event.get("event", "")

        if event_type == "start":
            start_data = event.get("start", {})
            runtime.stream_sid = start_data.get("streamSid", runtime.stream_sid)
            runtime.call_sid = start_data.get("callSid", runtime.call_sid)
            print(f"[{runtime.call_sid}] Media stream started: {runtime.stream_sid}")
            runtime.stream_started.set()
            continue

        if event_type == "media":
            media_data = event.get("media", {})
            payload = media_data.get("payload", "")
            if not payload:
                continue

            mulaw = base64.b64decode(payload)
            pcm16 = audioop.ulaw2lin(mulaw, 2)

            if USE_INTERRUPTION:
                rms = audioop.rms(pcm16, 2)
                if rms >= BARGE_IN_RMS_THRESHOLD:
                    runtime.barge_in_frames += 1
                    if runtime.barge_in_frames >= BARGE_IN_REQUIRED_FRAMES:
                        runtime.barge_in_event.set()
                else:
                    runtime.barge_in_frames = 0
            else:
                runtime.barge_in_frames = 0
                runtime.barge_in_event.clear()

            if runtime.inbound_pcm_queue.full():
                with contextlib.suppress(asyncio.QueueEmpty):
                    runtime.inbound_pcm_queue.get_nowait()

            with contextlib.suppress(asyncio.QueueFull):
                runtime.inbound_pcm_queue.put_nowait(pcm16)
            continue

        if event_type == "stop":
            print(f"[{runtime.call_sid}] Media stream stop received from Twilio.")
            runtime.stop_requested.set()
            break


async def _handle_user_question(memory: SessionMemory, user_input: str) -> str:
    try:
        context = await asyncio.to_thread(get_helpful_context, user_input)
        conversation_history = _build_conversation_context(memory)

        response = await _call_blocking_with_retry(
            chain,
            {
                "context": context,
                "conversation_history": conversation_history,
                "question": user_input,
            },
            label="main chain response",
        )
        return clean_response(response)
    except Exception as exc:
        print(f"main chain response failed after retries: {exc}")
        return (
            "I am having a temporary system issue. "
            "Please continue with the feedback questions."
        )


def _save_feedback(
    runtime: CallRuntime,
    questions: List[Dict[str, object]],
    *,
    partial: bool = False,
    completion_reason: str = "completed",
) -> str:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    suffix = runtime.call_sid[-6:] if len(runtime.call_sid) >= 6 else runtime.call_sid
    filename = f"feedbacks/feedback_twilio_stream_{timestamp}_{suffix}.json"

    os.makedirs("feedbacks", exist_ok=True)

    ended_at_utc = datetime.utcnow().isoformat()
    duration_seconds: float | None = None
    try:
        duration_seconds = (
            datetime.fromisoformat(ended_at_utc) - datetime.fromisoformat(runtime.started_at_utc)
        ).total_seconds()
        if duration_seconds < 0:
            duration_seconds = 0.0
    except Exception:
        duration_seconds = None

    pipeline = _ensure_pipeline()

    structured = [
        {
            "question_index": i,
            "question": q["Q"],
            "user_answer": runtime.responses.get(i, {}).get("user_input", ""),
            "classified_answer": runtime.responses.get(i, {}).get("classified", ""),
        }
        for i, q in enumerate(questions)
        if i in runtime.responses
    ]

    payload = {
        "schema_version": "2.0",
        "source": "twilio_media_stream",
        "pipeline_version": WEBHOOK_VERSION,
        "timestamp": datetime.now().isoformat(),
        "call_sid": runtime.call_sid,
        "call_metadata": {
            "call_sid": runtime.call_sid,
            "stream_sid": runtime.stream_sid,
            "started_at_utc": runtime.started_at_utc,
            "ended_at_utc": ended_at_utc,
            "duration_seconds": duration_seconds,
            "completion_reason": completion_reason,
            "partial": partial,
        },
        "runtime_metadata": {
            "language_mode": runtime.language_mode,
            "consent_attempts": runtime.consent_attempts,
            "barge_in_count": runtime.barge_in_count,
            "stt_empty_count": runtime.stt_empty_count,
            "unclear_answer_count": runtime.unclear_answer_count,
        },
        "model_metadata": {
            "stt": {
                "engine": "faster-whisper",
                "model_size": STT_MODEL_SIZE,
            },
            "tts": {
                "engine": "rehnuma_piper",
                "english_model": getattr(pipeline.tts_en, "model_path", ""),
                "urdu_model": getattr(pipeline.tts_ur, "model_path", ""),
            },
            "llm": {
                "main_model": getattr(main_llm, "model", "llama3.1:latest"),
                "classifier_model": getattr(classification_llm, "model", "llama3.1:latest"),
            },
            "translator": {
                "engine": "nllb-200",
                "model_name": getattr(pipeline.translator, "model_name", ""),
            },
        },
        "question_set": {
            "count": len(questions),
            "questions": [q.get("Q", "") for q in questions],
        },
        "conversation_history": runtime.memory.conversation_history,
        "structured_responses": structured,
        "total_questions": len(questions),
        "completed_questions": len(runtime.responses),
    }

    with open(filename, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)

    runtime.feedback_saved = True
    runtime.last_feedback_file = filename

    return filename


async def _run_pipeline(websocket: WebSocket, runtime: CallRuntime) -> None:
    pipeline = _ensure_pipeline()

    runtime.memory.reset()
    runtime.language_mode = LANGUAGE_ENGLISH

    pending_interrupt_audio = False

    # Language selection (Urdu-first prompt)
    pending_interrupt_audio = await _send_text_with_rehnuma(
        websocket,
        runtime,
        URDU_LANGUAGE_PROMPT_SCRIPT,
    )

    while True:
        language_choice_input = await _listen_user_utterance(
            runtime,
            task="translate",
            language="",
            preserve_buffer=pending_interrupt_audio,
        )
        pending_interrupt_audio = False
        language_choice_logic = _normalize_text(language_choice_input)

        if not language_choice_logic:
            clarify = "براہ کرم صرف ایک زبان بتائیں: English یا Urdu۔"
            pending_interrupt_audio = await _send_text_with_rehnuma(websocket, runtime, clarify)
            continue

        language_choice = await _call_blocking_with_retry(
            classify_language_preference,
            language_choice_logic,
            classification_llm,
            fallback="UNCLEAR",
            label="language classification",
        )
        print(
            f"[{runtime.call_sid}] Language classification -> {language_choice} "
            f"(input: {language_choice_logic})"
        )

        if language_choice == "UNCLEAR":
            clarify = "براہ کرم صرف ایک زبان بتائیں: English یا Urdu۔"
            pending_interrupt_audio = await _send_text_with_rehnuma(websocket, runtime, clarify)
            continue

        runtime.language_mode = language_choice
        break

    if runtime.language_mode == LANGUAGE_URDU:
        runtime.translator = pipeline.translator

    mode_confirmation_en = (
        "Thank you. We will continue in Urdu."
        if runtime.language_mode == LANGUAGE_URDU
        else "Thank you. We will continue in English."
    )
    mode_confirmation_out = convert_agent_output(
        mode_confirmation_en,
        runtime.language_mode,
        runtime.translator,
    )

    mode_confirmation_interrupted = await _send_text_with_rehnuma(
        websocket,
        runtime,
        mode_confirmation_out,
    )
    runtime.memory.add_exchange(language_choice_logic, mode_confirmation_en)

    # Greeting + consent
    greeting_en = (
        "Assalamu alaikum. You recently used our emergency ambulance service, "
        "so I am calling to collect your feedback. "
        "Do you consent to provide the feedback? It will only take 5 to 8 minutes."
    )
    greeting_out = convert_agent_output(
        greeting_en,
        runtime.language_mode,
        runtime.translator,
    )

    greeting_interrupted = await _send_text_with_rehnuma(websocket, runtime, greeting_out)
    runtime.memory.add_exchange("", greeting_en)

    consent_question_en = "Do you consent to provide the feedback? It will only take 5 to 8 minutes."

    async def listen_with_mode(preserve_buffer: bool = False) -> str:
        if runtime.language_mode == LANGUAGE_URDU:
            return await _listen_user_utterance(
                runtime,
                task="translate",
                language="",
                preserve_buffer=preserve_buffer,
            )
        return await _listen_user_utterance(
            runtime,
            task="transcribe",
            language="en",
            preserve_buffer=preserve_buffer,
        )

    if greeting_interrupted:
        user_input = await listen_with_mode(preserve_buffer=True)
    elif mode_confirmation_interrupted:
        user_input = await listen_with_mode(preserve_buffer=True)
    else:
        user_input = await listen_with_mode()

    while True:
        if not user_input:
            user_input = await listen_with_mode()
            continue

        user_input_logic = normalize_user_input_for_logic(
            user_input,
            runtime.language_mode,
            runtime.translator,
        )

        result = await _call_blocking_with_retry(
            classify_consent_response,
            user_input_logic,
            classification_llm,
            fallback="UNCLEAR",
            label="consent classification",
        )
        runtime.consent_attempts += 1
        print(
            f"[{runtime.call_sid}] Consent classification -> {result} "
            f"(input: {user_input_logic})"
        )

        if result == "GIVEN":
            break

        if result == "DENIED":
            farewell_en = "I understand. Thank you for your time. Have a great day!"
            farewell_out = convert_agent_output(
                farewell_en,
                runtime.language_mode,
                runtime.translator,
            )
            await _send_text_with_rehnuma(websocket, runtime, farewell_out)
            runtime.memory.add_exchange(user_input_logic, farewell_en)
            _save_feedback(
                runtime,
                pipeline.questions,
                partial=True,
                completion_reason="consent_denied",
            )
            return

        unclear_intent = await _call_blocking_with_retry(
            classify_intent_response,
            user_input_logic,
            consent_question_en,
            classification_llm,
            fallback="NONANSWER",
            label="consent intent routing",
        )
        if unclear_intent != "QUESTION":
            reprompt_en = (
                "Please tell me if you consent to provide feedback now. "
                "You can say yes or no."
            )
            reprompt_out = convert_agent_output(
                reprompt_en,
                runtime.language_mode,
                runtime.translator,
            )
            reprompt_interrupted = await _send_text_with_rehnuma(
                websocket,
                runtime,
                reprompt_out,
            )
            runtime.memory.add_exchange(user_input_logic, reprompt_en)
            user_input = await listen_with_mode(preserve_buffer=reprompt_interrupted)
            continue

        response_en = await _handle_user_question(runtime.memory, user_input_logic)
        response_with_consent_en = response_en
        if consent_question_en.lower() not in response_en.lower():
            response_with_consent_en = f"{response_en} {consent_question_en}"

        response_out = convert_agent_output(
            response_with_consent_en,
            runtime.language_mode,
            runtime.translator,
        )

        consent_interrupted = await _send_text_with_rehnuma(websocket, runtime, response_out)
        runtime.memory.add_exchange(user_input_logic, response_with_consent_en)
        user_input = await listen_with_mode(preserve_buffer=consent_interrupted)

    transition_en = "Thank you! Let's begin with the feedback."
    transition_out = convert_agent_output(
        transition_en,
        runtime.language_mode,
        runtime.translator,
    )
    transition_interrupted = await _send_text_with_rehnuma(websocket, runtime, transition_out)
    runtime.memory.add_exchange("consent_given", transition_en)

    questions = pipeline.questions
    if not questions:
        raise RuntimeError("Questions list is empty. Cannot continue feedback flow.")

    pending_structured_user_input = ""
    if transition_interrupted:
        pending_structured_user_input = await listen_with_mode(preserve_buffer=True)

    while runtime.question_index < len(questions):
        question_data = questions[runtime.question_index]
        question = str(question_data["Q"])
        question_out = convert_agent_output(
            question,
            runtime.language_mode,
            runtime.translator,
        )

        if pending_structured_user_input:
            user_input = pending_structured_user_input
            pending_structured_user_input = ""
        else:
            question_interrupted = await _send_text_with_rehnuma(websocket, runtime, question_out)
            user_input = await listen_with_mode(preserve_buffer=question_interrupted)

        user_input_logic = normalize_user_input_for_logic(
            user_input,
            runtime.language_mode,
            runtime.translator,
        )
        runtime.memory.add_exchange("", question)

        if not user_input_logic:
            prompt_msg_en = "Please provide a response."
            prompt_msg_out = convert_agent_output(
                prompt_msg_en,
                runtime.language_mode,
                runtime.translator,
            )
            prompt_interrupted = await _send_text_with_rehnuma(websocket, runtime, prompt_msg_out)
            if prompt_interrupted:
                pending_structured_user_input = await listen_with_mode(preserve_buffer=True)
            continue

        intent = await _call_blocking_with_retry(
            classify_intent_response,
            user_input_logic,
            question,
            classification_llm,
            fallback="NONANSWER",
            label="intent classification",
        )
        print(
            f"[{runtime.call_sid}] Intent classification -> {intent} "
            f"(question_idx: {runtime.question_index})"
        )

        if intent == "QUESTION":
            response_en = await _handle_user_question(runtime.memory, user_input_logic)
            response_out = convert_agent_output(
                response_en,
                runtime.language_mode,
                runtime.translator,
            )
            response_interrupted = await _send_text_with_rehnuma(websocket, runtime, response_out)
            interrupted_from_answer = ""
            if response_interrupted:
                interrupted_from_answer = await listen_with_mode(preserve_buffer=True)
            runtime.memory.add_exchange(user_input_logic, response_en)

            continue_msg_en = "Let's continue with the feedback."
            continue_msg_out = convert_agent_output(
                continue_msg_en,
                runtime.language_mode,
                runtime.translator,
            )
            continue_interrupted = await _send_text_with_rehnuma(
                websocket,
                runtime,
                continue_msg_out,
            )
            interrupted_from_continue = ""
            if continue_interrupted:
                interrupted_from_continue = await listen_with_mode(preserve_buffer=True)
            pending_structured_user_input = interrupted_from_continue or interrupted_from_answer
            continue

        if intent == "NONANSWER":
            options = question_data.get("O", [])
            if options:
                prompt_en = (
                    "Please answer the current feedback question directly. "
                    f"You can reply with: {', '.join(options)}."
                )
            else:
                prompt_en = "Please answer the current feedback question directly."

            prompt_out = convert_agent_output(
                prompt_en,
                runtime.language_mode,
                runtime.translator,
            )
            prompt_interrupted = await _send_text_with_rehnuma(websocket, runtime, prompt_out)
            if prompt_interrupted:
                pending_structured_user_input = await listen_with_mode(preserve_buffer=True)
            runtime.memory.add_exchange(user_input_logic, prompt_en)
            continue

        classified = await _call_blocking_with_retry(
            classify_feedback_response,
            user_input_logic,
            question_data,
            classification_llm,
            fallback="UNCLEAR",
            label="feedback mapping",
        )
        print(
            f"[{runtime.call_sid}] Feedback mapping -> {classified} "
            f"(question_idx: {runtime.question_index})"
        )

        if classified == "UNCLEAR":
            runtime.unclear_answer_count += 1
            clarify_en = (
                "I didn't quite understand your response. "
                "Could you please answer the question more clearly?"
            )
            clarify_out = convert_agent_output(
                clarify_en,
                runtime.language_mode,
                runtime.translator,
            )
            clarify_interrupted = await _send_text_with_rehnuma(websocket, runtime, clarify_out)
            if clarify_interrupted:
                pending_structured_user_input = await listen_with_mode(preserve_buffer=True)
            runtime.memory.add_exchange(user_input_logic, clarify_en)
            continue

        runtime.responses[runtime.question_index] = {
            "user_input": user_input_logic,
            "classified": classified,
        }
        runtime.question_index += 1

        thank_you_en = "Thank you!"
        thank_you_out = convert_agent_output(
            thank_you_en,
            runtime.language_mode,
            runtime.translator,
        )
        thank_you_interrupted = await _send_text_with_rehnuma(websocket, runtime, thank_you_out)
        if thank_you_interrupted:
            pending_structured_user_input = await listen_with_mode(preserve_buffer=True)
        runtime.memory.add_exchange(user_input_logic, thank_you_en)

    _save_feedback(runtime, questions)

    final_en = (
        "Thank you for your valuable feedback about our ambulance service! "
        "It helps us improve and serve you better. "
        "Remember: one one two two for emergency ambulance. "
        "If you need medical consultation, you can also reach Tele-Tabeeb at one one two three. "
        "Have a wonderful day!"
    )
    final_out = convert_agent_output(
        final_en,
        runtime.language_mode,
        runtime.translator,
    )
    await _send_text_with_rehnuma(websocket, runtime, final_out)
    runtime.memory.add_exchange("", final_en)


@app.get("/health")
async def health() -> PlainTextResponse:
    return PlainTextResponse("ok")


@app.post("/twilio/voice")
async def twilio_voice(request: Request) -> Response:
    raw_body = (await request.body()).decode("utf-8", errors="replace")
    params = parse_qs(raw_body)
    call_sid = (params.get("CallSid") or [""])[0]

    host = request.headers.get("x-forwarded-host") or request.headers.get("host")
    if not host:
        raise RuntimeError("Missing host header in Twilio request.")

    stream_url = f"wss://{host}/twilio/media"
    if call_sid:
        stream_url = f"{stream_url}?callSid={call_sid}"

    twiml = (
        "<?xml version=\"1.0\" encoding=\"UTF-8\"?>"
        "<Response>"
        "<Connect>"
        f"<Stream url=\"{stream_url}\" />"
        "</Connect>"
        "</Response>"
    )
    return Response(content=twiml, media_type="text/xml")


@app.websocket("/twilio/media")
async def twilio_media(websocket: WebSocket) -> None:
    await websocket.accept()

    query_call_sid = websocket.query_params.get("callSid", "")
    runtime = CallRuntime(call_sid=query_call_sid or "UNKNOWN_CALL")

    receiver_task = asyncio.create_task(_receiver_loop(websocket, runtime))

    try:
        await asyncio.wait_for(runtime.stream_started.wait(), timeout=12)
        await _run_pipeline(websocket, runtime)
    except (asyncio.TimeoutError, WebSocketDisconnect):
        print(f"[{runtime.call_sid}] Media pipeline ended by timeout/disconnect.")
    except Exception as exc:
        print(f"[{runtime.call_sid}] Media pipeline exception: {exc}")
        traceback.print_exc()
    finally:
        runtime.stop_requested.set()
        receiver_task.cancel()
        with contextlib.suppress(asyncio.CancelledError, Exception):
            await receiver_task
        with contextlib.suppress(Exception):
            await websocket.close()

        if not runtime.feedback_saved and (
            runtime.memory.conversation_history or runtime.responses
        ):
            with contextlib.suppress(Exception):
                pipeline = _ensure_pipeline()
                _save_feedback(
                    runtime,
                    pipeline.questions,
                    partial=True,
                    completion_reason="disconnected_or_interrupted",
                )


def _verify_ollama_and_models() -> None:
    print("Preflight: verifying Ollama LLM connectivity...")
    _ = classification_llm.invoke("Reply with exactly: OK")
    _ = main_llm.invoke("Reply with exactly: OK")

    print("Preflight: loading STT/TTS/translation models...")
    stt = SpeechToText()
    tts_en = RehnumaTTS()
    tts_ur = RehnumaUrduTTS()
    translator = NLLBTranslator()

    questions = load_questions()
    if not questions:
        raise RuntimeError("No questions loaded from questions.txt")

    print("Preflight: verifying RAG context path...")
    _ = get_helpful_context("SIEHS ambulance 1122")

    global PIPELINE
    PIPELINE = PipelineResources(
        stt=stt,
        tts_en=tts_en,
        tts_ur=tts_ur,
        questions=questions,
        translator=translator,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Twilio Media Streams SIEHS server")
    parser.add_argument("--host", default="0.0.0.0", help="Host to bind (default: 0.0.0.0)")
    parser.add_argument("--port", type=int, default=5000, help="Port to bind (default: 5000)")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    _verify_ollama_and_models()

    print(f"Twilio webhook server started (v{WEBHOOK_VERSION})")
    print(f"Listening on http://{args.host}:{args.port}")
    print("Voice webhook path: /twilio/voice")
    print("Media websocket path: /twilio/media")
    print("Health check path: /health")
    print("Pipeline mode: strict (no Twilio Say/Gather, no keypad)")
    print(f"Interruption mode: {'enabled' if USE_INTERRUPTION else 'disabled'}")
    print(
        "Backends: STT=faster-whisper, TTS=Rehnuma(Piper), "
        "LLM=Ollama llama3.1, Classifier=Ollama llama3.1, Translator=NLLB"
    )

    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
