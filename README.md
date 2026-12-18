# 🤖 OpsAgent-LangGraph

**Stateful Agentic AI for Support & Operations Triage • Pydantic Routing • QA Self-Correction Loop**

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://opsagent-langgraph-achsh53vcrcgv4eyn6avam.streamlit.app)
![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![LangGraph](https://img.shields.io/badge/LangGraph-Agentic%20AI-green)
![Gemini](https://img.shields.io/badge/LLM-Gemini%203.5%20Flash%20Lite-orange)
![Pydantic](https://img.shields.io/badge/Validation-Pydantic%20v2-blueviolet)

**OpsAgent-LangGraph** is an end-to-end agentic workflow built with **LangGraph** and **Google Gemini** that autonomously triages incoming Support & Operations tickets, validates structured outputs with **Pydantic**, requests clarification on ambiguous tickets, drafts step-by-step resolution runbooks, and runs a **QA self-correction loop** before finalizing responses.

---


## ✨ Key Features

- **Structured Triage with Pydantic (`TriageOutput`):** Classifies every ticket into `category`, `priority` (`P1-Critical` to `P4-Low`), `confidence` (`0.0–1.0`), and a concise justification.
- **Conditional Routing (`clarify` vs. `resolve`):** Automatically detects vague or low-confidence tickets (`confidence < 0.65` or `ambiguous`) and asks targeted follow-up questions instead of guessing.
- **Runbook Drafting (`resolve_node`):** Generates structured operational runbooks covering *Likely Root Cause*, *Immediate Action Steps*, *Verification Check*, and *Escalation Criteria*.
- **Self-Correction QA Loop (`qa_review_node`):** Evaluates drafted runbooks for clarity, completeness, and safety using `QAReviewOutput`, automatically routing rejected drafts back to `resolve_node` for revision (up to 2 attempts).
- **Observability Trace Log:** Records node-level execution steps, decisions, retry counts, and per-node latency in an expandable trace viewer.

---

## 🏗️ Graph Architecture

```text
START
  │
  ▼
triage_node (Pydantic: category, priority, confidence)
  │
  ├── ambiguous / confidence < 0.65 ──► clarify_node ──► END
  │
  └── clear ──► resolve_node (draft runbook)
                     │
                     ▼
               qa_review_node (safety & completeness check)
                     │
                     ├── rejected (attempts < 2) ──► loops back to resolve_node
                     │
                     └── approved ──► END
```

## 🛠️ Tech Stack

Layer: Technology
Frontend: UI,Streamlit
Agent Orchestration: "LangGraph (StateGraph, conditional edges, shared TypedDict state)"
LLM Integration: "LangChain (langchain-core, langchain-google-genai)"
Language Model: Google Gemini (gemini-3.5-flash-lite)
Schema Validation: Pydantic (with_structured_output)
Deployment: Streamlit Cloud


## 📂 Project Structure

OpsAgent-LangGraph/
├── app.py              # Streamlit UI (ticket input, sample selector, metrics & trace viewer)
├── agent_graph.py      # LangGraph StateGraph, Pydantic schemas, nodes & routing logic
├── requirements.txt    # Python dependencies
└── README.md           # Project documentation


## 🚀 Run Locally

git clone [https://github.com/rkishorevlr4-26/OpsAgent-LangGraph.git](https://github.com/rkishorevlr4-26/OpsAgent-LangGraph.git)
cd OpsAgent-LangGraph

python -m venv venv
venv\Scripts\activate  
pip install -r requirements.txt

GOOGLE_API_KEY=your_gemini_api_key_here

streamlit run app.py


## 👤 Author
Kishore R
[LinkedIn](https://www.linkedin.com/in/kishore-r-937b43377/)
