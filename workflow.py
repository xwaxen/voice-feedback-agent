import os
import warnings
os.environ['TRANSFORMERS_VERBOSITY'] = 'error'
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'
warnings.filterwarnings('ignore', category=FutureWarning)
warnings.filterwarnings('ignore', category=UserWarning)
import logging
logging.getLogger('transformers').setLevel(logging.ERROR)
import json
from collections import deque
from datetime import datetime
from difflib import SequenceMatcher

USE_STT = True  
USE_TTS = True
USE_INTERRUPTION = True 

from main import session_memory, chain, get_helpful_context, clean_response, prepare_text_for_tts
from classification import (
    load_questions,
    llm as classification_llm,
    classify_intent_response,
    classify_feedback_response,
    classify_consent_response,
    classify_language_preference,
)
from tts import RehnumaTTS, RehnumaUrduTTS, StreamingTTS
from stt import SpeechToText
from translation import NLLBTranslator
import sounddevice as sd
import numpy as np
import torch
import time


LANGUAGE_ENGLISH = "ENGLISH"
LANGUAGE_URDU = "URDU"

URDU_LANGUAGE_PROMPT_SCRIPT = (
    "آپ نے ہماری ایمبولینس سروس استعمال کی تھی، اسی لیے میں آپ سے فیڈبیک لینے کے لیے کال کر رہا ہوں۔ "
    "آپ فیڈبیک انگلش میں دینا چاہیں گے یا اردو میں؟"
)


class FeedbackState:
    CONSENT = "consent"
    FEEDBACK = "feedback"
    COMPLETE = "complete"
    
    def __init__(self):
        self.state = self.CONSENT
        self.questions = []
        self.current_question_idx = 0
        self.responses = {}
    
    def initialize_questions(self):
        self.questions = load_questions()
        return len(self.questions) > 0
    
    def get_current_question(self):
        if self.current_question_idx < len(self.questions):
            return self.questions[self.current_question_idx]['Q']
        return None
    
    def get_current_question_data(self):
        if self.current_question_idx < len(self.questions):
            return self.questions[self.current_question_idx]
    
    def save_feedback(self, conversation_history):
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"feedbacks/feedback_{timestamp}.json"
        
        feedback_data = {
            "timestamp": datetime.now().isoformat(),
            "conversation_history": [
                {"user": ex["user"], "agent": ex["agent"]}
                for ex in conversation_history
            ],
            "structured_responses": [
                {
                    "question": q["Q"],
                    "user_answer": self.responses.get(i, {}).get("user_input", ""),
                    "classified_answer": self.responses.get(i, {}).get("classified", "")
                }
                for i, q in enumerate(self.questions)
                if i in self.responses
            ],
            "total_questions": len(self.questions),
            "completed_questions": len(self.responses)
        }
        
        os.makedirs("feedbacks", exist_ok=True)
        with open(filename, "w", encoding="utf-8") as f:
            json.dump(feedback_data, f, indent=2, ensure_ascii=False)
        
        print(f"\n✓ Feedback saved: {filename}")
        return None
    
    def save_response(self, user_input, classified_input):
        self.responses[self.current_question_idx] = {
            'raw': user_input,
            'classified': classified_input
        }
        self.current_question_idx += 1
        
        if self.current_question_idx >= len(self.questions):
            self.state = self.COMPLETE
    
    def is_complete(self):
        return self.state == self.COMPLETE


class VoiceAgent:
    def __init__(self, tts=None, stt=None):
        self.tts = None
        self.streaming_tts = None
        self.stt = stt
        self.is_speaking = False
        self.interrupted = False
        self.last_spoken_text = ""
        self.set_tts(tts)

    def set_tts(self, tts):
        self.tts = tts
        self.streaming_tts = StreamingTTS(tts) if tts else None
    
    def speak_streaming(self, text):
        """Fast streaming TTS - prints immediately, plays sentence-by-sentence"""
        self.last_spoken_text = " ".join((text or "").split()).lower()
        if not USE_TTS or self.tts is None:
            return True, []

        # If interruption is enabled, use the interruption-aware path.
        if USE_INTERRUPTION and USE_STT and self.stt is not None:
            return self.speak_with_interruption(text)

        print(f"Agent: {text}\n")
        if self.streaming_tts is None:
            self.tts.speak(text, language="en", play_immediately=True)
            return True, []
        
        self.streaming_tts.speak_streaming(text)
        return True, []
    
    def speak_with_interruption(self, text, language="en"):
        self.last_spoken_text = " ".join((text or "").split()).lower()
        print(f"Agent: {text}\n")
        
        if not USE_TTS or self.tts is None:
            return True, []

        if not USE_INTERRUPTION or not USE_STT or self.stt is None:
            if self.streaming_tts is not None:
                self.streaming_tts.speak_streaming(text)
                return True, []

            self.tts.speak(text, language=language, play_immediately=True)
            return True, []
        
        audio_data = self.tts.speak(text, language=language, play_immediately=False)
        if audio_data is None:
            return False, []
        
        if not isinstance(audio_data, np.ndarray):
            audio_data = np.array(audio_data, dtype=np.float32)
        
        if len(audio_data.shape) == 1:
            audio_data = audio_data.reshape(-1, 1)
        
        # Interruption enabled
        stt = self.stt
        self.is_speaking = True
        self.interrupted = False
        monitoring_input = True
        interrupt_audio = []
        
        vad_chunk_size = 512
        speech_threshold = max(0.45, min(0.7, stt.speech_threshold + 0.05))
        speech_frames = 0
        required_speech_frames = 3
        # Keep pre-roll short to avoid dragging assistant playback into user interrupt audio.
        pre_speech_buffer = deque(maxlen=6)
        capturing_interrupt = False
        silence_after_interrupt = 0
        max_silence_after_interrupt = 20  # ~0.64s
        capture_deadline = None
        
        def audio_callback(indata, frames, time_info, status):
            nonlocal speech_frames, monitoring_input, capturing_interrupt
            nonlocal silence_after_interrupt, capture_deadline

            if not monitoring_input:
                return

            if self.interrupted and capture_deadline is not None and time.time() >= capture_deadline:
                monitoring_input = False
                return

            chunk = indata.copy()
            pre_speech_buffer.append(chunk)
            flat = chunk.flatten()

            if len(flat) != vad_chunk_size:
                return

            speech_prob = stt.vad_model(torch.from_numpy(flat), stt.sample_rate).item()

            if speech_prob > speech_threshold:
                speech_frames += 1
                silence_after_interrupt = 0

                if not capturing_interrupt:
                    capturing_interrupt = True
                    interrupt_audio.extend(list(pre_speech_buffer))
                else:
                    interrupt_audio.append(chunk)

                if speech_frames >= required_speech_frames and not self.interrupted:
                    self.interrupted = True
                    self.is_speaking = False
                    capture_deadline = time.time() + 2.5
            else:
                speech_frames = 0
                if capturing_interrupt:
                    interrupt_audio.append(chunk)
                    silence_after_interrupt += 1
                    if self.interrupted and silence_after_interrupt >= max_silence_after_interrupt:
                        monitoring_input = False
        
        input_stream = sd.InputStream(
            callback=audio_callback,
            channels=1,
            samplerate=16000,
            blocksize=vad_chunk_size
        )
        
        try:
            input_stream.start()
            sample_rate = self.tts.sampling_rate
            total_samples = len(audio_data)
            chunk_size = 1024
            current_sample = 0
            
            with sd.OutputStream(samplerate=sample_rate, channels=1) as stream:
                while current_sample < total_samples and self.is_speaking:
                    end_sample = min(current_sample + chunk_size, total_samples)
                    chunk = audio_data[current_sample:end_sample]
                    stream.write(chunk)
                    current_sample = end_sample
                    time.sleep(0.01)
                
                if self.interrupted:
                    if capture_deadline is None:
                        capture_deadline = time.time() + 2.5

                    while monitoring_input and time.time() < capture_deadline:
                        time.sleep(0.01)

                    monitoring_input = False
                    return False, interrupt_audio
                else:
                    monitoring_input = False
                    return True, []
        finally:
            monitoring_input = False
            input_stream.stop()
            input_stream.close()
            self.is_speaking = False
    
    def listen(self, timeout=30, interrupt_audio=None, language="en", task="transcribe"):
        
        # Text-only mode (no STT)
        if not USE_STT or self.stt is None:
            user_input = input("You: ").strip()
            return user_input
        
        if interrupt_audio and len(interrupt_audio) > 0:
            audio = np.concatenate(interrupt_audio, axis=0).flatten()
            if len(audio) >= self.stt.sample_rate * 0.15:
                transcribe_kwargs = {
                    "audio": audio,
                    "beam_size": 5,
                    "temperature": 0.0,
                    "condition_on_previous_text": False,
                    "no_speech_threshold": 0.6,
                    "log_prob_threshold": -1.0,
                    "task": task,
                }
                if language:
                    transcribe_kwargs["language"] = "en" if language == "en" else language

                segments, info = self.stt.whisper.transcribe(**transcribe_kwargs)
                text = " ".join([segment.text.strip() for segment in segments])
                normalized_text = " ".join(text.strip().lower().split())
                if normalized_text:
                    if self.last_spoken_text:
                        similarity = SequenceMatcher(
                            None,
                            normalized_text,
                            self.last_spoken_text,
                        ).ratio()
                        if len(normalized_text.split()) <= 4 and similarity >= 0.72:
                            print("STT: ignored likely playback overlap.")
                            return ""

                    print(f"You: {text.strip()}")
                    return text.strip()
        
        print(" Listening...")
        result = self.stt.listen(timeout=timeout, language=language, task=task)
        if result:
            print(f"You: {result}")
        return result


def classify_intent(user_input, current_question):
    return classify_intent_response(user_input, current_question, model=classification_llm)


def handle_user_question(user_input):
    start = time.time()
    context = get_helpful_context(user_input)
    rag_time = time.time() - start
    
    conversation_history = session_memory.get_recent_context()
    
    llm_start = time.time()
    response = chain({
        "context": context,
        "conversation_history": conversation_history,
        "question": user_input
    })
    llm_time = time.time() - llm_start
    
    print(f" RAG: {rag_time:.2f}s | LLM: {llm_time:.2f}s")
    
    return clean_response(response)


def classify_answer(user_input, question_data):
    # Classify user's answer using classification.py logic
    if not question_data.get('O'):
        return user_input

    result = classify_feedback_response(user_input, question_data, model=classification_llm)
    print(f"\n[Classification] User said: \"{user_input}\"")
    print(f"[Classification] Mapped to : \"{result}\"\n")
    return result


def normalize_user_input_for_logic(user_input, language_mode, translator):
    clean_text = " ".join((user_input or "").split())
    if not clean_text:
        return ""

    if language_mode == LANGUAGE_URDU and translator is not None:
        return translator.maybe_translate_to_english(clean_text)

    return clean_text


def convert_agent_output(text_en, language_mode, translator):
    if language_mode == LANGUAGE_URDU and translator is not None:
        try:
            return translator.english_to_urdu(text_en)
        except Exception:
            return text_en
    return text_en


def prepare_agent_tts_text(text, language_mode):
    if language_mode == LANGUAGE_URDU:
        return text
    return prepare_text_for_tts(text)



def workflow():
    # Main feedback workflow with voice interaction
    state = FeedbackState()
    session_memory.reset()
    
    classification_llm.invoke("hi")  
    
    # Initialize TTS and STT based on configuration
    tts_en = None
    tts_ur = None
    stt = None
    
    if USE_TTS:
        # Urdu prompt is spoken first; keep Urdu voice ready.
        tts_ur = RehnumaUrduTTS()
    
    if USE_STT:
        stt = SpeechToText()
    
    voice_agent = VoiceAgent(tts_ur if USE_TTS else None, stt)

    language_mode = LANGUAGE_ENGLISH
    translator = None

    def ensure_tts_for_language(target_language):
        nonlocal tts_en, tts_ur
        if not USE_TTS:
            return

        if target_language == LANGUAGE_URDU:
            if tts_ur is None:
                tts_ur = RehnumaUrduTTS()
            voice_agent.set_tts(tts_ur)
            return

        if tts_en is None:
            tts_en = RehnumaTTS()
        voice_agent.set_tts(tts_en)

    def listen_with_mode(timeout=30, interrupt_audio=None, prompt="\nYour response: "):
        if USE_STT:
            if language_mode == LANGUAGE_URDU:
                return voice_agent.listen(
                    timeout=timeout,
                    interrupt_audio=interrupt_audio,
                    language="",
                    task="translate",
                )
            return voice_agent.listen(
                timeout=timeout,
                interrupt_audio=interrupt_audio,
                language="en",
                task="transcribe",
            )

        return input(prompt).strip()

    def listen_for_language_choice(timeout=30, interrupt_audio=None, prompt="\nYour response: "):
        if USE_STT:
            # Use translation task here so Urdu speech is mapped to English text,
            # making language-intent classification more robust.
            return voice_agent.listen(
                timeout=timeout,
                interrupt_audio=interrupt_audio,
                language="",
                task="translate",
            )

        return input(prompt).strip()

    def speak_and_capture_user_input(text, streaming=False, timeout=30):
        if USE_TTS:
            if streaming:
                completed, interrupt_audio = voice_agent.speak_streaming(
                    prepare_agent_tts_text(text, language_mode)
                )
            else:
                completed, interrupt_audio = voice_agent.speak_with_interruption(text)

            if not completed:
                return listen_with_mode(timeout=timeout, interrupt_audio=interrupt_audio)
            return ""

        print(f"Agent: {text}\n")
        return ""

    # Language selection prompt (Urdu-first)
    pending_language_interrupt_audio = None
    if USE_TTS:
        completed, pending_language_interrupt_audio = voice_agent.speak_with_interruption(URDU_LANGUAGE_PROMPT_SCRIPT)
        if completed:
            pending_language_interrupt_audio = None
    else:
        print(f"Agent: {URDU_LANGUAGE_PROMPT_SCRIPT}\n")

    while True:
        language_choice_input = listen_for_language_choice(
            timeout=30,
            interrupt_audio=pending_language_interrupt_audio,
        )
        pending_language_interrupt_audio = None
        language_choice_logic = " ".join((language_choice_input or "").split())

        if not language_choice_logic:
            clarify_choice = "براہ کرم صرف ایک زبان بتائیں: English یا Urdu۔"
            if USE_TTS:
                completed, interrupt_audio = voice_agent.speak_streaming(clarify_choice)
                pending_language_interrupt_audio = interrupt_audio if not completed else None
            else:
                print(f"Agent: {clarify_choice}\n")
            continue

        language_choice = classify_language_preference(language_choice_logic, model=classification_llm)

        if language_choice == "UNCLEAR":
            clarify_choice = "براہ کرم صرف ایک زبان بتائیں: English یا Urdu۔"
            if USE_TTS:
                completed, interrupt_audio = voice_agent.speak_streaming(clarify_choice)
                pending_language_interrupt_audio = interrupt_audio if not completed else None
            else:
                print(f"Agent: {clarify_choice}\n")
            continue

        language_mode = language_choice
        break

    ensure_tts_for_language(language_mode)

    if language_mode == LANGUAGE_URDU:
        try:
            translator = NLLBTranslator()
        except Exception as exc:
            fallback = f"Urdu translation unavailable right now ({exc}). Continuing in English."
            print(f"Agent: {fallback}\n")
            language_mode = LANGUAGE_ENGLISH
            translator = None
            ensure_tts_for_language(language_mode)

    mode_confirmation_en = (
        "Thank you. We will continue in Urdu."
        if language_mode == LANGUAGE_URDU
        else "Thank you. We will continue in English."
    )
    mode_confirmation_out = convert_agent_output(mode_confirmation_en, language_mode, translator)

    pending_pre_greeting_user_input = ""
    if USE_TTS:
        pending_pre_greeting_user_input = speak_and_capture_user_input(
            mode_confirmation_out,
            streaming=True,
        )
    else:
        print(f"Agent: {mode_confirmation_out}\n")
    session_memory.add_exchange(language_choice_logic, mode_confirmation_en)
    
    # Welcome with consent question
    greeting_en = (
        "Assalamu alaikum. You recently used our emergency ambulance service, "
        "so I am calling to collect your feedback. "
        "Do you consent to provide the feedback? It will only take 5 to 8 minutes."
    )
    greeting_out = convert_agent_output(greeting_en, language_mode, translator)
    
    if USE_TTS:
        completed, interrupt_audio = voice_agent.speak_with_interruption(
            prepare_agent_tts_text(greeting_out, language_mode)
        )
        if completed:
            if pending_pre_greeting_user_input:
                user_input = pending_pre_greeting_user_input
                pending_pre_greeting_user_input = ""
            else:
                user_input = listen_with_mode(timeout=30)
        else:
            user_input = listen_with_mode(timeout=30, interrupt_audio=interrupt_audio)
    else:
        print(f"Agent: {greeting_out}\n")
        user_input = listen_with_mode(timeout=30)
    
    session_memory.add_exchange("", greeting_en)
    
    # Consent question to append
    consent_question_en = "Do you consent to provide the feedback? It will only take 5 to 8 minutes."
    
    while True:
        if not user_input:
            user_input = listen_with_mode(timeout=30)
            continue

        user_input_logic = normalize_user_input_for_logic(user_input, language_mode, translator)
        
        # Check consent FIRST (before full response generation for efficiency)
        result = classify_consent_response(user_input_logic, model=classification_llm)
        
        if result == "GIVEN":
            break
        if result == "DENIED":
            farewell_en = "I understand. Thank you for your time. Have a great day!"
            farewell_out = convert_agent_output(farewell_en, language_mode, translator)
            if USE_TTS:
                voice_agent.speak_with_interruption(farewell_out)
            else:
                print(f"Agent: {farewell_out}")
            session_memory.add_exchange(user_input_logic, farewell_en)
            return

        unclear_intent = classify_intent(user_input_logic, consent_question_en)
        if unclear_intent != "QUESTION":
            reprompt_en = "Please tell me if you consent to provide feedback now. You can say yes or no."
            reprompt_out = convert_agent_output(reprompt_en, language_mode, translator)
            if USE_TTS:
                completed, interrupt_audio = voice_agent.speak_streaming(
                    prepare_agent_tts_text(reprompt_out, language_mode)
                )
                if completed:
                    user_input = listen_with_mode(timeout=30)
                else:
                    user_input = listen_with_mode(timeout=30, interrupt_audio=interrupt_audio)
            else:
                print(f"\nAgent: {reprompt_out}\n")
                user_input = listen_with_mode(timeout=30)

            session_memory.add_exchange(user_input_logic, reprompt_en)
            continue
        
        # If UNCLEAR, answer the question with consent appended
        response_en = handle_user_question(user_input_logic)
        response_with_consent_en = response_en
        if consent_question_en.lower() not in response_en.lower():
            response_with_consent_en = f"{response_en} {consent_question_en}"

        response_out = convert_agent_output(response_with_consent_en, language_mode, translator)
        
        if USE_TTS:
            completed, interrupt_audio = voice_agent.speak_streaming(
                prepare_agent_tts_text(response_out, language_mode)
            )
            if completed:
                user_input = listen_with_mode(timeout=30)
            else:
                user_input = listen_with_mode(timeout=30, interrupt_audio=interrupt_audio)
        else:
            print(f"\nAgent: {response_out}\n")
            user_input = listen_with_mode(timeout=30)
        session_memory.add_exchange(user_input_logic, response_with_consent_en)

        # Next input already captured above.
    
    # Initialize feedback
    transition_en = "Thank you! Let's begin with the feedback."
    transition_out = convert_agent_output(transition_en, language_mode, translator)
    pending_structured_user_input = speak_and_capture_user_input(transition_out)
    session_memory.add_exchange("consent_given", transition_en)

    if not state.initialize_questions():
        print("Agent: Error loading questions. Please try again later.")
        return

    state.state = FeedbackState.FEEDBACK

    # Feedback loop
    while not state.is_complete():
        question = state.get_current_question()
        question_out = convert_agent_output(question, language_mode, translator)

        if pending_structured_user_input:
            user_input = pending_structured_user_input
            pending_structured_user_input = ""
        elif USE_TTS:
            completed, interrupt_audio = voice_agent.speak_with_interruption(question_out)
            if not completed:
                user_input = listen_with_mode(timeout=30, interrupt_audio=interrupt_audio)
            else:
                user_input = listen_with_mode(timeout=30)
        else:
            print(f"Agent: {question_out}")
            user_input = listen_with_mode(timeout=30, prompt="\nYou: ")

        user_input_logic = normalize_user_input_for_logic(user_input, language_mode, translator)

        session_memory.add_exchange("", question)

        if not user_input_logic:
            prompt_msg_en = "Please provide a response."
            prompt_msg_out = convert_agent_output(prompt_msg_en, language_mode, translator)
            interrupted_user_input = speak_and_capture_user_input(prompt_msg_out)
            if interrupted_user_input:
                pending_structured_user_input = interrupted_user_input
            continue

        # Classify intent using main.py chain (same as consent phase)
        intent = classify_intent(user_input_logic, question)

        if intent == "QUESTION":
            # Use main.py chain with RAG + memory (same as consent)
            response_en = handle_user_question(user_input_logic)
            response_out = convert_agent_output(response_en, language_mode, translator)
            interrupted_from_answer = speak_and_capture_user_input(response_out, streaming=True)
            session_memory.add_exchange(user_input_logic, response_en)

            continue_msg_en = "Let's continue with the feedback."
            continue_msg_out = convert_agent_output(continue_msg_en, language_mode, translator)
            interrupted_from_continue = speak_and_capture_user_input(continue_msg_out)
            pending_structured_user_input = interrupted_from_continue or interrupted_from_answer
            continue

        if intent == "NONANSWER":
            question_data = state.get_current_question_data()
            options = question_data.get("O", []) if question_data else []
            if options:
                prompt_en = (
                    "Please answer the current feedback question directly. "
                    f"You can reply with: {', '.join(options)}."
                )
            else:
                prompt_en = "Please answer the current feedback question directly."

            prompt_out = convert_agent_output(prompt_en, language_mode, translator)
            interrupted_user_input = speak_and_capture_user_input(prompt_out)
            if interrupted_user_input:
                pending_structured_user_input = interrupted_user_input

            session_memory.add_exchange(user_input_logic, prompt_en)
            continue

        else:  # ANSWER - use classification.py
            question_data = state.get_current_question_data()
            classified = classify_answer(user_input_logic, question_data)

            if classified == "UNCLEAR":
                clarify_en = "I didn't quite understand your response. Could you please answer the question more clearly?"
                clarify_out = convert_agent_output(clarify_en, language_mode, translator)
                interrupted_user_input = speak_and_capture_user_input(clarify_out)
                if interrupted_user_input:
                    pending_structured_user_input = interrupted_user_input
                session_memory.add_exchange(user_input_logic, clarify_en)
                continue

            state.save_response(user_input_logic, classified)
            thank_you_en = "Thank you!"
            thank_you_out = convert_agent_output(thank_you_en, language_mode, translator)
            session_memory.add_exchange(user_input_logic, thank_you_en)

            if USE_TTS:
                interrupted_user_input = speak_and_capture_user_input(thank_you_out)
                if interrupted_user_input:
                    pending_structured_user_input = interrupted_user_input
            else:
                print(f"Agent: {thank_you_out} (Mapped: {classified})\n")
    
    # Complete - Save feedback
    state.save_feedback(session_memory.conversation_history)
    
    final_en = "Thank you for your valuable feedback about our ambulance service! It helps us improve and serve you better. Remember: one one two two for emergency ambulance. If you need medical consultation, you can also reach Tele-Tabeeb at one one two three. Have a wonderful day!"
    final_out = convert_agent_output(final_en, language_mode, translator)
    if USE_TTS:
        voice_agent.speak_streaming(prepare_agent_tts_text(final_out, language_mode))
    else:
        print(f"Agent: {final_out}")
    session_memory.add_exchange("", final_en)


if __name__ == "__main__":
    workflow()