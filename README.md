# Task 4 — AI Chatbot with Memory and Guardrails

**Internship:** Generative AI & LLM Applications Internship — Slash Mark IT Solutions (OPC) Pvt. Ltd.  
**Intern:** Neelam Venkata Durga Phaneendra (`SMI86997`)  
**Level / Marks:** Intermediate · 20 marks (`task-int-1`)

## Overview
A **TechGear Direct** customer-support chatbot built with **Streamlit** featuring:
1. A strict system prompt defining role, tone, capabilities, and refusal limits.
2. **Rolling conversation memory** that automatically summarizes older turns once history exceeds `max_recent_turns` (default 6).
3. **PII detection & redaction** (Luhn-validated credit cards, phone numbers, email addresses, 12-digit national IDs) **before** anything enters memory.
4. **Safety & scope guardrails** politely declining prompt injections, unsafe requests, and off-topic questions.

## Setup & Usage
```bash
pip install -r requirements.txt
python test_conversations.py
streamlit run app.py
```

## Test Log Summary
All **20 test conversations** (`10` normal/memory + `4` PII + `3` off-topic + `2` prompt injection + `1` unsafe) are logged in `results/test_conversation_log.csv` and charted in `screenshots/guardrails_summary.png`.
> **Transparency Note:** Bundled logs use `--provider mock` to verify guardrails, PII redaction, and rolling summarization deterministically. Set an API key in `.env` or use Ollama for live LLM chat replies.
