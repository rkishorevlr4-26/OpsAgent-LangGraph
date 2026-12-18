import os
import streamlit as st
from dotenv import load_dotenv
from agent_graph import build_ops_agent

load_dotenv()

st.set_page_config(page_title="OpsAgent-LangGraph", page_icon="🤖", layout="wide")
st.title("🤖 OpsAgent-LangGraph")
st.caption("Stateful Agentic AI for Support & Operations Triage • Pydantic Routing • QA Self-Correction Loop")

with st.sidebar:
    st.header("Sample Tickets")
    samples = {
        "Custom Ticket": "",
        "P1 Production Outage": (
            "Production API Gateway is returning HTTP 502 Bad Gateway errors for ~40% "
            "of checkout requests since 10:15 AM IST after deployment v2.4.1. "
            "Customers cannot complete payments."
        ),
        "Ambiguous / Vague Ticket": "Something is broken and it's slow. Please fix it ASAP.",
        "Access / IAM Request": (
            "New DevOps intern joined today and gets 403 Forbidden when trying to access "
            "the staging Kubernetes cluster dashboard via SSO."
        ),
    }
    choice = st.selectbox("Load an example", list(samples.keys()))
    st.divider()
    st.markdown("**Graph Flow**")
    st.code("START -> triage\n  ├─ low conf -> clarify -> END\n  └─ clear -> resolve -> qa_review\n                ├─ reject (<2) -> resolve\n                └─ pass -> END")

default_text = samples[choice]
ticket = st.text_area("Enter Support / Operations Ticket", value=default_text, height=130, placeholder="Describe the incident, error code, impact, and timing...")

if st.button("Run OpsAgent", type="primary"):
    if not ticket.strip():
        st.warning("Please enter a ticket description first.")
    elif not os.environ.get("GOOGLE_API_KEY"):
        st.error("GOOGLE_API_KEY not found. Add it to Streamlit Cloud Secrets.")
    else:
        with st.spinner("Running LangGraph agent (triage → resolve/clarify → QA review)..."):
            agent = build_ops_agent()
            result = agent.invoke({
                "ticket": ticket.strip(),
                "retry_count": 0,
                "trace_log": [],
                "qa_approved": False,
                "qa_feedback": "",
            })

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Category", result.get("category", "-"))
        c2.metric("Priority", result.get("priority", "-"))
        c3.metric("Confidence", f"{result.get('confidence', 0.0):.2f}")
        qa_status = "Approved" if result.get("qa_approved") else ("Clarified" if result.get("category") == "ambiguous" or result.get("confidence", 0) < 0.65 else "Fallback")
        c4.metric("QA Status", qa_status)

        st.markdown(f"**Triage Reasoning:** {result.get('triage_reasoning', '')}")
        st.divider()
        st.subheader("Agent Output")
        st.markdown(result.get("final_output", ""))

        with st.expander("Execution Trace Log (Observability)", expanded=True):
            for step in result.get("trace_log", []):
                st.code(step, language="text")
