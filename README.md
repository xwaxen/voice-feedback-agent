# Voice-Based Feedback Agent — RAG & Knowledge Base Module

> **Final Year Design Project** — NED University of Engineering & Technology (2022–2026)  
> **Project Title:** Development of Voice Based Agent for Collecting Post-Ambulance Service Feedback  
> **Organization:** Sindh Integrated Emergency & Health Services (SIEHS)  
> **Group:** CS-22005 | **Contributor:** Shahzaib Ahmed (CT-22042)

---

## About the Project

SIEHS handles approximately **1.3 million follow-up calls per year** to collect patient feedback after ambulance services. This process was entirely manual — consuming thousands of hours of human agent time that could otherwise be spent on emergency response.

This project built a fully **offline, bilingual (English/Urdu) voice-based AI agent** to automate 70–80% of those follow-up calls, freeing human agents for life-critical emergencies.

The system integrates:
- **Faster-Whisper** — offline speech recognition (STT)
- **Rehnuma TTS / Rehnuma Urdu TTS** — natural voice output
- **LLaMA 3.1 8B via Ollama** — intent classification and response generation
- **ChromaDB + LangChain** — Retrieval-Augmented Generation (RAG) for knowledge base
- **NLLB-200** — bidirectional Urdu–English translation
- **Twilio Programmable Voice** — telephony integration

All AI inference runs **locally** — no patient data is ever sent to cloud APIs.

---

## My Contribution — RAG & Knowledge Base Module

As the team member responsible for the **Retrieval-Augmented Generation (RAG) system**, my work covered:

### RAG Pipeline Design & Implementation
- Built the full RAG module using **ChromaDB** as the vector database and **LangChain** for orchestration
- Implemented **semantic search** using the `mxbai-embed-large` embedding model (768-dimensional dense vectors)
- Designed document chunking strategy that preserves question-answer pairs as atomic retrieval units
- Configured **HNSW indexing** for fast approximate nearest-neighbor search across the knowledge base

### Intent Classification Logic
- Implemented the **intent response classification** function to distinguish between:
  - `ANSWER` — patient is responding to a feedback question
  - `QUESTION` — patient is asking something about SIEHS services
  - `NONANSWER` — unclear or off-topic input
- Used **zero-shot LLM prompting** (LLaMA 3.1 8B) with structured output constraints — no labeled training data required

### Knowledge Base Development
- Constructed the SIEHS knowledge base from official documents: service descriptions, FAQs, emergency contact information, and operational policies
- Designed and iterated document structure for optimal retrieval accuracy
- Validated retrieval performance by testing with typical patient queries and refining chunking strategy
- Evaluated alternative models (**Mistral 7B**) against LLaMA 3.1 8B for classification performance comparison

### Multilingual Knowledge Base Support
- Designed the knowledge base to support both **English and Urdu** query processing through the **NLLB translation pipeline**
- All internal RAG processing runs in English for maximum model accuracy; output is translated to Urdu for patients

### Testing & Validation
- Conducted exhaustive testing of the RAG system with both SIEHS-related and unrelated questions
- Validated retrieval performance and answer accuracy across 12 end-to-end test scenarios
- Coordinated all 9 project goals and documented performance metrics

---

## System Architecture (Overview)

```
Patient Call (Twilio)
        │
        ▼
  Speech I/O Layer (Faster-Whisper STT / Rehnuma TTS)
        │
        ▼
  Language Layer (NLLB Translation — Urdu ↔ English)
        │
        ▼
  Orchestration Layer (Session State Machine)
        │
   ┌────┴────┐
   ▼         ▼
Intelligence  Knowledge Layer
Layer (LLaMA) (ChromaDB + RAG)  ← Shahzaib's module
   │
   ▼
Feedback stored as JSON (local filesystem)
```

---

## RAG Flow

```
Patient asks a question during feedback
        │
        ▼
Intent Classification → QUESTION detected
        │
        ▼
Patient query embedded with mxbai-embed-large
        │
        ▼
ChromaDB semantic search → top-k relevant chunks retrieved
        │
        ▼
LLaMA 3.1 8B generates response with context + conversation history
        │
        ▼
[Urdu mode] → NLLB translates response to Urdu
        │
        ▼
Rehnuma TTS speaks response → feedback session resumes
```

---

## Tech Stack

| Component | Technology |
|---|---|
| RAG Framework | LangChain |
| Vector Database | ChromaDB |
| Embedding Model | mxbai-embed-large (768-dim) |
| Language Model | LLaMA 3.1 8B via Ollama |
| Speech Recognition | Faster-Whisper (CTranslate2) |
| Text-to-Speech | Rehnuma TTS / Rehnuma Urdu TTS |
| Translation | NLLB-200 (Meta) |
| Telephony | Twilio Programmable Voice |
| Language | Python 3.10+ |

---

## Key Results

| Metric | Target | Achieved |
|---|---|---|
| Response classification accuracy | ≥ 80% | **83%** (1000/1200 classifications) |
| ASR word error rate (Pakistani-English) | < 15% | **16–18%** |
| ASR transcription delay | < 2 seconds | **≈ 1.2–1.6s** |
| LLM classification time | < 3 seconds | **≈ 1.5–2.8s** |
| End-to-end test scenarios passed | 12/12 | **12/12 ✅** |

---

## Project Team

| Name | Role |
|---|---|
| Hasan Mohi Uddin (CT-22024) | Agent orchestration, conversation flow, consent handling |
| Kumel Ahmed (CT-22034) | LLaMA classification system, Urdu TTS (Rehnuma), VAD integration |
| Muhammad Azlan Asim (CT-22036) | Speech recognition (Faster-Whisper), interruption handling |
| **Shahzaib Ahmed (CT-22042)** | **RAG module, ChromaDB, intent classification, knowledge base** |

**Advisor:** Dr. Murk Marvi, Associate Professor, CSIT — NED University  
**Industrial Supervisor:** Mr. Yasir Hasnain, Manager ERP & Applications — SIEHS

---

## Alignment with UN Sustainable Development Goals

- **SDG 3** — Good Health and Well-Being: improves emergency healthcare service evaluation
- **SDG 9** — Industry, Innovation and Infrastructure: applies cutting-edge AI to healthcare
- **SDG 10** — Reduced Inequalities: extends quality healthcare services to underserved populations

---

## Academic Context

This repository contains the **RAG and knowledge base module** developed as part of the FYDP for NED University of Engineering & Technology (Batch 2022–2026), in collaboration with Sindh Integrated Emergency & Health Services (SIEHS), Karachi, Pakistan.

The full system report is available upon request.
