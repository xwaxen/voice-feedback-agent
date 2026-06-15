# Voice-Based AI Agent — Post-Ambulance Feedback Collection

> **Final Year Design Project** — NED University of Engineering & Technology (Batch 2022–2026)  
> **Organization:** Sindh Integrated Emergency & Health Services (SIEHS), Karachi  
> **Group:** CS-22005 | Shahzaib Ahmed (CT-22042) · Hasan Mohi Uddin · Kumel Ahmed · Muhammad Azlan Asim

---

## Problem

SIEHS handles **6.7 million calls annually**, including **1.3 million post-ambulance follow-up calls** for patient feedback — averaging 20,000 calls per day. This process was entirely manual, consuming emergency agent time that should be spent on life-critical response.

---

## Solution

A fully **offline, bilingual (English/Urdu) AI voice agent** that automates 70–80% of follow-up feedback calls, freeing human agents for emergencies. The system makes outbound calls, manages patient consent, collects structured feedback, answers patient queries via a knowledge base, and handles real-time speech interruptions — entirely on local hardware with no cloud AI dependency.

---

## System Architecture

```
Patient Phone (PSTN)
        │  Twilio Programmable Voice
        ▼
┌─────────────────────────────────────────┐
│           Local Server (SIEHS)          │
│                                         │
│  Speech I/O Layer                       │
│  ├── Faster-Whisper (STT, offline)      │
│  └── Rehnuma TTS / Rehnuma Urdu TTS    │
│                                         │
│  Language Layer                         │
│  └── NLLB-200 (Urdu ↔ English)         │
│                                         │
│  Orchestration Layer                    │
│  └── Session State Machine              │
│                                         │
│  Intelligence Layer                     │
│  ├── LLaMA 3.1 8B via Ollama           │
│  └── Intent / Consent Classification   │
│                                         │
│  Knowledge Layer                        │
│  ├── ChromaDB (Vector DB)               │
│  ├── LangChain (RAG pipeline)           │
│  └── mxbai-embed-large embeddings      │
│                                         │
│  Feedback stored as JSON (local)        │
└─────────────────────────────────────────┘
```

---

## Tech Stack

| Component | Technology |
|---|---|
| RAG Framework | LangChain |
| Vector Database | ChromaDB |
| Embedding Model | mxbai-embed-large (768-dim) |
| LLM | LLaMA 3.1 8B via Ollama |
| Speech Recognition (STT) | Faster-Whisper (CTranslate2) |
| Text-to-Speech (TTS) | Rehnuma TTS / Rehnuma Urdu TTS |
| Voice Activity Detection | Silero VAD |
| Translation | NLLB-200 (Meta) |
| Telephony | Twilio Programmable Voice |
| Language | Python 3.10+ |

---

## My Contributions (Shahzaib Ahmed — CT-22042)

**RAG System & Knowledge Base**
- Designed and implemented the full RAG pipeline using LangChain and ChromaDB for semantic retrieval of SIEHS service knowledge
- Implemented document chunking strategy preserving Q&A pairs as atomic retrieval units
- Configured mxbai-embed-large (768-dim) embeddings with HNSW indexing for fast approximate nearest-neighbor search
- Built and curated the SIEHS knowledge base from official documents (FAQs, service info, policies)

**Intent Classification**
- Implemented LLM-based intent classification to distinguish patient feedback answers from queries (`ANSWER / QUESTION / NONANSWER`)
- Used zero-shot prompting with LLaMA 3.1 8B — no labeled training data required
- Evaluated Mistral 7B vs LLaMA 3.1 8B for classification performance comparison

**Multilingual Knowledge Base**
- Designed knowledge base to support both English and Urdu query processing via the NLLB translation pipeline
- All RAG processing runs in English internally for accuracy; output translated to Urdu for patient-facing interaction

**System-Wide Contribution**
- Participated in system planning, architecture design, model selection, and full testing across all 12 end-to-end test scenarios
- Coordinated all 9 project objectives and documented performance metrics
- Completed internship at SIEHS to understand emergency workflows and organizational requirements

---

## Key Results

| Metric | Target | Achieved |
|---|---|---|
| Response classification accuracy | ≥ 80% | **83%** (1000/1200 classifications) |
| ASR word error rate (Pakistani-English) | < 15% | **16–18%** |
| ASR transcription delay | < 2 seconds | **≈ 1.2–1.6s** |
| LLM classification time | < 3 seconds | **≈ 1.5–2.8s** |
| End-to-end test scenarios | 12/12 | **12/12 ✅** |
| Data privacy | All local | **Zero external AI calls ✅** |

---

## Conversation Flow

```
Call Connected
      │
      ▼
Language Selection (English / Urdu)
      │
      ▼
Consent Acquisition
  ├── DENIED → Polite farewell, log and exit
  ├── QUESTION → RAG pipeline answers, re-ask consent
  └── GIVEN → Load feedback questions
      │
      ▼
Feedback Loop (per question)
  ├── ANSWER → Classify → Save to JSON → Next question
  ├── QUESTION → RAG retrieves context → LLM answers → Resume question
  └── NONANSWER → Reprompt
      │
      ▼
Session Complete → JSON persisted → Call ended
```

---

## Privacy & Offline-First Design

All AI inference runs locally — no patient data is ever transmitted to cloud APIs:

- LLaMA 3.1 8B runs via Ollama on local hardware
- Faster-Whisper transcribes audio locally (GPU/CPU)
- Rehnuma TTS synthesizes audio locally
- NLLB translates locally after one-time model download
- ChromaDB stored entirely on local disk
- Feedback JSON files written to local filesystem

The only external dependency is Twilio for call routing — it handles audio streaming only and never processes conversation content.

---

## UN Sustainable Development Goals

- **SDG 3** — Good Health and Well-Being
- **SDG 9** — Industry, Innovation and Infrastructure
- **SDG 10** — Reduced Inequalities

---

## Academic Context

Final Year Design Project, NED University of Engineering & Technology (CSIT Department), Batch 2022–2026.  
**Advisor:** Dr. Murk Marvi, Associate Professor  
**Industrial Supervisor:** Mr. Yasir Hasnain, Manager ERP & Applications — SIEHS
