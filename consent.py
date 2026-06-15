from langchain_ollama import OllamaLLM

MODEL_NAME = "llama3.1:latest"
USE_GPU_CONSENT_LLM = True
CONSENT_KEEP_ALIVE = "30m"

try:
    llm_kwargs = {
        "model": MODEL_NAME,
        "keep_alive": CONSENT_KEEP_ALIVE,
    }
    if not USE_GPU_CONSENT_LLM:
        llm_kwargs["num_gpu"] = 0
    llm = OllamaLLM(**llm_kwargs)
except Exception as e:
    print(f"Failed to connect: {e}")
    llm = None

SYSTEM_PROMPT = """
You are a consent classifier.
Classify the user's response as GIVEN, DENIED, or UNCLEAR.

GIVEN - User agrees, shows willingness, or is available:
- Direct agreement: "yes", "sure", "okay", "ok", "fine", "alright"
- Action consent: "let's start", "go ahead", "proceed", "continue"
- Willing but brief: "yeah", "yep", "k"
- Polite agreement: "certainly", "of course"

DENIED - User refuses, delays, or is unavailable:
- Direct refusal: "no", "nope", "not now"
- Delayed: "later", "maybe later", "another time"
- Busy/unavailable: "i'm busy", "don't have time", "not available"
- Disinterest: "not interested", "don't want to"

UNCLEAR - User is asking a question or chatting without a clear consent decision.

Examples:
- User: "sure, go ahead" → GIVEN
- User: "maybe later" → DENIED
- User: "who are you?" → UNCLEAR

Output must be exactly one word: GIVEN, DENIED, or UNCLEAR.
"""


def ask_for_consent():
    if llm is None:
        print("LLM is not initialized. Cannot ask for consent.")
        return False
    
    user_input = input("Do you consent to provide the feedback? It will only take 5-8 minutes:\n").strip()

    prompt = f"""
{SYSTEM_PROMPT}

User response: {user_input}
Classification:
"""
    result = llm.invoke(prompt).strip().upper()

    if "GIVEN" in result:
        return True
    if "DENIED" in result:
        return False
    print("Could not classify the response. Please answer clearly with yes/no.")
    return False
    
if __name__ == "__main__":
    consent = ask_for_consent()
    if consent:
        print("User has given consent.")
    else:
        print("User has denied consent.")