import sys
from langchain_ollama import OllamaLLM

MODEL_NAME = "llama3.1:latest"
USE_GPU_CLASSIFIER_LLM = True
CLASSIFIER_KEEP_ALIVE = "30m"

try:
    llm_kwargs = {
        "model": MODEL_NAME,
        "temperature": 0.0,
        "keep_alive": CLASSIFIER_KEEP_ALIVE,
    }
    if not USE_GPU_CLASSIFIER_LLM:
        llm_kwargs["num_gpu"] = 0
    llm = OllamaLLM(**llm_kwargs)
except Exception as e:
    print(f"Failed to connect: {e}")
    sys.exit(1)


def _extract_label(raw_text, allowed_labels):
    if not raw_text:
        return None

    text = raw_text.strip().upper()
    if text in allowed_labels:
        return text

    cleaned = (
        text.replace("\n", " ")
        .replace("{", " ")
        .replace("}", " ")
        .replace("[", " ")
        .replace("]", " ")
        .replace(":", " ")
        .replace(",", " ")
        .replace('"', " ")
        .replace("'", " ")
    )

    for token in cleaned.split():
        if token in allowed_labels:
            return token

    return None


def _extract_option(raw_text, options):
    if not raw_text:
        return None

    normalized_options = {opt.strip().lower(): opt for opt in options}
    lines = [line.strip() for line in raw_text.splitlines() if line.strip()]

    for line in lines:
        candidate = line
        if ":" in line:
            key, value = line.split(":", 1)
            if key.strip().lower() in {
                "option",
                "final_option",
                "mapped_option",
                "answer",
                "classification",
            }:
                candidate = value.strip()

        lower_candidate = candidate.lower()
        if lower_candidate in normalized_options:
            return normalized_options[lower_candidate]
        if candidate.upper() == "UNCLEAR":
            return "UNCLEAR"

    first_line = lines[0] if lines else ""
    first_lower = first_line.lower()
    if first_lower in normalized_options:
        return normalized_options[first_lower]
    if first_line.upper() == "UNCLEAR":
        return "UNCLEAR"

    return None


def _extract_confidence(raw_text):
    if not raw_text:
        return None

    allowed = {"HIGH", "MEDIUM", "LOW"}
    lines = [line.strip() for line in raw_text.splitlines() if line.strip()]

    for line in lines:
        upper_line = line.upper()
        if upper_line in allowed:
            return upper_line

        if ":" in line:
            key, value = line.split(":", 1)
            if key.strip().lower() in {"confidence", "certainty", "score"}:
                candidate = value.strip().upper()
                if candidate in allowed:
                    return candidate

        cleaned = (
            upper_line.replace("{", " ")
            .replace("}", " ")
            .replace("[", " ")
            .replace("]", " ")
            .replace(",", " ")
            .replace(";", " ")
        )
        for token in cleaned.split():
            if token in allowed:
                return token

    return None

def load_questions():
    questions = []
    try:
        with open("questions.txt", "r", encoding="utf-8") as f:
            lines = f.read().strip().split("\n")
        q, opts = None, []
        for line in lines:
            line = line.strip()
            if line.startswith("Q."):
                if q:
                    questions.append({"Q": q, "O": opts})
                q = line[2:].strip()
                opts = []
            elif line:
                opts.append(line)
        if q:
            questions.append({"Q": q, "O": opts})
        return questions
    except Exception as e:
        print("Error loading questions:", e)
        return []


def classify_consent_response(user_input, model=None):
    active_model = model or llm
    allowed = {"GIVEN", "DENIED", "UNCLEAR"}

    prompt = f"""
You are a strict consent classifier for a healthcare feedback call.

Labels:
- GIVEN: user agrees to start now (including reluctant consent)
- DENIED: user refuses, asks to call later, or says they are busy/unavailable
- UNCLEAR: user asks questions, chats, or gives no clear decision yet

Few-shot examples:
User: "yes, go ahead"
Label: GIVEN

User: "fine but make it quick"
Label: GIVEN

User: "call me later please"
Label: DENIED

User: "I'm busy right now"
Label: DENIED

User: "who are you?"
Label: UNCLEAR

User: "is this call recorded?"
Label: UNCLEAR

User: "thank you very much"
Label: UNCLEAR

User: "thanks"
Label: UNCLEAR

Return exactly one label only: GIVEN or DENIED or UNCLEAR.

User: {user_input}
Label:
"""

    raw = active_model.invoke(prompt).strip()
    parsed = _extract_label(raw, allowed)
    if parsed:
        return parsed

    fallback_prompt = f"""
Classify this response into exactly one label: GIVEN, DENIED, or UNCLEAR.
Return one word only.

User: {user_input}
Label:
"""
    fallback_raw = active_model.invoke(fallback_prompt).strip()
    return _extract_label(fallback_raw, allowed) or "UNCLEAR"


def classify_intent_response(user_input, current_question, model=None):
    active_model = model or llm
    allowed = {"ANSWER", "QUESTION", "NONANSWER"}

    prompt = f"""
You are an intent classifier for a survey call.
Classify the user message as ANSWER, QUESTION, or NONANSWER.

Current survey question:
{current_question}

Rules:
- ANSWER: user directly answers the current survey question
- QUESTION: user asks an information-seeking question (clarification or general question)
- NONANSWER: user gives a command/chitchat/acknowledgement/noise/empty style utterance that is
    neither a direct answer nor a real question
- If uncertain between ANSWER and NONANSWER, choose NONANSWER

Few-shot examples:
User: "they came in 10 minutes"
Label: ANSWER

User: "they were very rude"
Label: ANSWER

User: "Not at all"
Label: ANSWER

User: "what do you mean by timely?"
Label: QUESTION

User: "who are you?"
Label: QUESTION

User: "Stay calm. We're going to cut the introduction here. Yep."
Label: NONANSWER

User: "I don't have time. You can call me."
Label: NONANSWER

User: "thank you very much"
Label: NONANSWER

Return exactly one label only: ANSWER or QUESTION or NONANSWER.

User: {user_input}
Label:
"""

    raw = active_model.invoke(prompt).strip()
    parsed = _extract_label(raw, allowed)
    if parsed:
        return parsed

    fallback_prompt = f"""
Classify as ANSWER, QUESTION, or NONANSWER.
Return one word only.

Question: {current_question}
User: {user_input}
Label:
"""
    fallback_raw = active_model.invoke(fallback_prompt).strip()
    return _extract_label(fallback_raw, allowed) or "NONANSWER"


def classify_language_preference(user_input, model=None):
    active_model = model or llm
    allowed = {"ENGLISH", "URDU", "UNCLEAR"}

    prompt = f"""
You are a strict language-preference classifier for a feedback call.
Classify the user's preferred feedback language as ENGLISH, URDU, or UNCLEAR.

Labels:
- ENGLISH: user explicitly wants English
- URDU: user explicitly wants Urdu
- UNCLEAR: no explicit language choice, ambiguous text, or unrelated content

CRITICAL RULES:
- Do NOT choose ENGLISH just because the sentence itself is in English.
- Do NOT infer preference from topic content.
- Choose ENGLISH or URDU only when user clearly states language preference.
- If preference is not explicit, return UNCLEAR.

Few-shot examples:
User: "I want to give feedback in English"
Label: ENGLISH

User: "mujhe english mein dena hai"
Label: ENGLISH

User: "Urdu"
Label: URDU

User: "mujhe urdu mein baat karni hai"
Label: URDU

User: "Please continue in English"
Label: ENGLISH

User: "the ambulance came very late"
Label: UNCLEAR

User: "yes let's proceed"
Label: UNCLEAR

User: "and do my healing there"
Label: UNCLEAR

User: "hello"
Label: UNCLEAR

Return exactly one label only: ENGLISH or URDU or UNCLEAR.

User: {user_input}
Label:
"""

    raw = active_model.invoke(prompt).strip()
    parsed = _extract_label(raw, allowed)
    if parsed:
        return parsed

    fallback_prompt = f"""
Classify language preference as ENGLISH, URDU, or UNCLEAR.
Return one word only.

User: {user_input}
Label:
"""

    fallback_raw = active_model.invoke(fallback_prompt).strip()
    return _extract_label(fallback_raw, allowed) or "UNCLEAR"

system_prompt = """
You are an expert survey response mapper for post-ambulance feedback.
Given a survey Question, list of Options, and User response, map to the single best option.

Reason silently and carefully before choosing.

Core principles:
1) Understand what the question is asking (timeliness, understanding, confidence, behavior, etc.)
2) Interpret user meaning semantically, not by keyword matching
3) If response does not address the question clearly, return UNCLEAR
4) Never output an option that is not in the provided options
5) If a response mixes an unrelated statement with a short token like "yes" or "no",
   treat it as UNCLEAR unless it is clearly a direct answer

Few-shot examples:

Q: Was the ambulance dispatched and arrived in a timely manner?
Options: ['Within 10 minutes', '10–20 minutes', '20–30 minutes', 'More than 30 minutes', 'Ambulance did not arrive']
User: they came hours late
OPTION: More than 30 minutes

Q: Was the ambulance dispatched and arrived in a timely manner?
Options: ['Within 10 minutes', '10–20 minutes', '20–30 minutes', 'More than 30 minutes', 'Ambulance did not arrive']
User: they never came
OPTION: Ambulance did not arrive

Q: Did the call-taker/helpline agent understand your situation clearly?
Options: ['Yes', 'Maybe', 'No']
User: I had to repeat myself many times
OPTION: No

Q: Did the call-taker/helpline agent understand your situation clearly?
Options: ['Yes', 'Maybe', 'No']
User: they were quite confident
OPTION: UNCLEAR

Q: Did the call-taker/helpline agent understand your situation clearly?
Options: ['Yes', 'Maybe', 'No']
User: Stay calm. We're going to cut the introduction here. Yep.
OPTION: UNCLEAR

Q: Did the call-taker/helpline agent understand your situation clearly?
Options: ['Yes', 'Maybe', 'No']
User: I don't have time. You can call me.
OPTION: UNCLEAR

Q: Did the behavior/tone of the call-taker and ambulance staff instil confidence in you?
Options: ['Yes', 'Maybe', 'No']
User: they were quite intimidating
OPTION: No

Q: Did the behavior/tone of the call-taker and ambulance staff instil confidence in you?
Options: ['Yes', 'Maybe', 'No']
User: one was calm and another sounded rude
OPTION: Maybe

Q: Were you able to reach the Ambulance Helpline (1122/1123) easily when you needed it?
Options: ['Yes', 'Maybe', 'No']
User: line was busy at first but connected later
OPTION: Maybe

Q: Did the ambulance staff handle the patient with care and professionalism?
Options: ['Yes', 'Maybe', 'No']
User: they handled very gently and professionally
OPTION: Yes

Output format (exactly two lines):
OPTION: <exact option text OR UNCLEAR>
CONFIDENCE: <HIGH|MEDIUM|LOW>
"""


def classify_feedback_response(user_input, question_data, model=None):
    active_model = model or llm
    options = question_data.get("O", [])
    question = question_data.get("Q", "")

    if not options:
        return user_input

    prompt = f"""
{system_prompt}

Question: {question}
Options: {options}
User response: {user_input}
"""

    raw = active_model.invoke(prompt).strip()
    parsed = _extract_option(raw, options)
    confidence = _extract_confidence(raw)
    if parsed:
        if confidence == "LOW":
            return "UNCLEAR"
        return parsed

    strict_prompt = f"""
Map this user response to one exact option from the list or UNCLEAR.
Return exactly one line only with either an option text or UNCLEAR.

Question: {question}
Options: {options}
User response: {user_input}
"""

    strict_raw = active_model.invoke(strict_prompt).strip()
    strict_parsed = _extract_option(strict_raw, options)
    return strict_parsed or "UNCLEAR"

def classify():
    questions = load_questions()
    if not questions:
        print("No questions found.")
        return

    for qdata in questions:
        q = qdata["Q"]
        o = qdata["O"]
        user = input(f"\n{q}\nPatient: ")

        prompt = f"""{system_prompt}
Question: {q}
Options: {o}
User response: {user}
"""

        mapped = classify_feedback_response(user, {"Q": q, "O": o}, model=llm)
        print("Mapped option:", mapped)

if __name__ == "__main__":
    classify()

