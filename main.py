import sys
import warnings
warnings.filterwarnings('ignore', category=FutureWarning)
warnings.filterwarnings('ignore', category=UserWarning)

from langchain_ollama import OllamaLLM
from vector import vectorstore, search_faqs
import re

def prepare_text_for_tts(text):
    replacements = {
        'SIEHS': 'S I E H S',
        'EMS': 'E M S',
        'BLS': 'B L S',
        'ALS': 'A L S',
        'CCT': 'C C T',
        'RTA': 'R T A',
        'FAQ': 'F A Q',
        'FAQs': 'F A Qs',
        '1122': 'one one two two',
        '1123': 'one one two three',
    }
    
    result = text
    for abbr, spelled in replacements.items():
        result = re.sub(r'\b' + re.escape(abbr) + r'\b', spelled, result, flags=re.IGNORECASE)
    
    return result

class SessionMemory:
    def __init__(self, history_window=12, max_history_size=100):
        self.conversation_history = []
        self.user_profile = {}
        self.history_window = history_window
        self.max_history_size = max_history_size

    def _extract_name(self, text):
        if not text:
            return None

        patterns = [
            r"\bmy name is\s+([A-Za-z][A-Za-z\s'\.-]{1,60})",
            r"\bi am\s+([A-Za-z][A-Za-z\s'\.-]{1,60})",
            r"\bthis is\s+([A-Za-z][A-Za-z\s'\.-]{1,60})",
            r"\bcall me\s+([A-Za-z][A-Za-z\s'\.-]{1,60})",
        ]

        for pattern in patterns:
            match = re.search(pattern, text, flags=re.IGNORECASE)
            if not match:
                continue

            candidate = " ".join(match.group(1).split()).strip(" .,!?:;")
            word_count = len(candidate.split())
            if 1 <= word_count <= 4:
                return candidate.title()

        return None

    def _update_user_profile(self, user_question):
        name = self._extract_name(user_question)
        if name:
            self.user_profile["name"] = name

    def reset(self):
        self.conversation_history.clear()
        self.user_profile.clear()
    
    def add_exchange(self, user_question, agent_response):
        if user_question:
            self._update_user_profile(user_question)

        self.conversation_history.append({
            "user": user_question,
            "agent": agent_response
        })
        if len(self.conversation_history) > self.max_history_size:
            self.conversation_history.pop(0)
    
    def get_recent_context(self):
        context_parts = []

        if self.user_profile:
            context_parts.append("Known customer facts (high-priority memory):")
            if self.user_profile.get("name"):
                context_parts.append(f"- Customer Name: {self.user_profile['name']}")
            context_parts.append("")

        recent_history = self.conversation_history[-self.history_window:]
        for exchange in recent_history:
            context_parts.append(f"Customer: {exchange['user']}")
            context_parts.append(f"Agent: {exchange['agent']}")
        
        return "\n".join(context_parts)

# Initialize session memory
session_memory = SessionMemory()

# Configuration
MODEL_NAME = "llama3.1:latest"
USE_GPU_LLM = True
LLM_KEEP_ALIVE = "30m"

# Initialize the LLM
try:
    llm_kwargs = {
        "model": MODEL_NAME,
        "keep_alive": LLM_KEEP_ALIVE,
    }
    if not USE_GPU_LLM:
        llm_kwargs["num_gpu"] = 0
    llm = OllamaLLM(**llm_kwargs)
except Exception as e:
    print(f"Failed to connect: {e}")
    sys.exit(1)

def chain(data):
    context = data.get("context", "")
    conversation_history = data.get("conversation_history", "")
    question = data.get("question", "")
    
    prompt = f"""You are a SIEHS feedback collection agent. Your role is to collect feedback from customers who recently used the SIEHS emergency ambulance service (1122).

CONVERSATION MEMORY (highest priority):
{conversation_history}

SIEHS KNOWLEDGE CONTEXT:
{context}

IMPORTANT GUIDELINES:
- You initiated this conversation to collect feedback about their recent experience with SIEHS ambulance service (1122)
- Be natural, concise, and conversational
- If you remember something from conversation memory, reference it naturally
- If memory contains the customer's name and they ask "what is my name", answer with the remembered name
- Never say you don't know personal details if that detail is explicitly present in memory
- Never invent personal details that are not present in memory
- For questions about SIEHS services (ambulance 1122, Tele-Tabeeb 1123, emergency services), answer helpfully using the provided context
- For non-SIEHS topics, politely decline and redirect: "I can only help with SIEHS-related questions."
- When asked about your identity, say "I'm a SIEHS agent collecting feedback about our ambulance service"
- DON'T say "Assalamu alaikum" again (you already greeted the customer at the start)
- Don't use placeholder text like [customer's name] or [agent's name]
- Keep responses brief and friendly
- IMPORTANT: Just answer the customer's question. DO NOT ask follow-up questions or try to continue the conversation.

Think silently. Do not show analysis, steps, or meta commentary. Reply with the final answer only.

Customer: {question}
Agent:"""
    
    return llm.invoke(prompt)

def should_end_conversation(response):
    return "[END_CONVERSATION]" in response

def clean_response(response):
    return response.replace("[END_CONVERSATION]", "").strip()

def get_helpful_context(user_question):
    try:
        # Get search results - let LLM decide relevance
        search_results = search_faqs(user_question, k=8, return_scores=True)
        
        if not search_results:
            return "No information available."
        
        context_items = []
        
        for i, (doc, score) in enumerate(search_results, 1):
            question = doc.metadata.get('question', 'Unknown')
            answer = doc.metadata.get('answer', doc.page_content)
            
            context_items.append(f"{i}. Q: {question}\n   A: {answer}")
        
        context = "\n\n".join(context_items)
        return context
        
    except Exception as e:
        return f"Error: {e}"

def generate_welcome_message():
    return "Assalamu alaikum I'm a SIEHS agent. I'm calling to collect some feedback about your recent experience with our emergency ambulance service (1122). Do you have a few minutes?"

def main():
    welcome_message = generate_welcome_message()
    print(f"Agent: {welcome_message}")
    
    # Add the welcome to session memory
    session_memory.add_exchange("", welcome_message)
    
    while True:
        try:
            user_input = input("\n You: ").strip()
            
            # Keep manual exit commands as backup
            if user_input.lower() in ['exit', 'quit', 'bye', 'goodbye']:
                print("\n Agent: Thank you for contacting SIEHS! Have a great day!")
                break
            
            if not user_input:
                print("Agent: I didn't catch that. Could you please ask me a question?")
                continue
            
            # Get context and conversation history
            context = get_helpful_context(user_input)
            conversation_history = session_memory.get_recent_context()
            
            # Generate response
            response = chain({
                "context": context,
                "conversation_history": conversation_history,
                "question": user_input
            })
            
            # Check if LLM wants to end conversation
            if should_end_conversation(response):
                clean_resp = clean_response(response)
                print(f"Agent: {clean_resp}")
                break
            else:
                print(f"Agent: {response}")
            
            # Add to session memory
            session_memory.add_exchange(user_input, response)
            
        except KeyboardInterrupt:
            print("\nAgent: Goodbye!")
            break
        except Exception as e:
            print(f"Agent: Error: {e}")

if __name__ == "__main__":
    if not vectorstore:
        print("Vector database not available.")
        sys.exit(1)
    main()