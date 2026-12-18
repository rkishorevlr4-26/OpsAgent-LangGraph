import time
from typing import Literal, TypedDict, List
from pydantic import BaseModel, Field
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langgraph.graph import StateGraph, START, END


class TriageOutput(BaseModel):
    category: Literal["incident", "access", "billing", "bug", "general", "ambiguous"] = Field(
        description="Primary category of the support/ops ticket."
    )
    priority: Literal["P1-Critical", "P2-High", "P3-Medium", "P4-Low"] = Field(
        description="Urgency level based on business impact."
    )
    confidence: float = Field(
        ge=0.0, le=1.0,
        description="Confidence score between 0 and 1 that the ticket has enough info to resolve."
    )
    reasoning: str = Field(description="Brief one-sentence justification.")


class QAReviewOutput(BaseModel):
    approved: bool = Field(
        description="True if the drafted resolution is clear, actionable, accurate, and safe."
    )
    feedback: str = Field(
        description="Specific improvement instructions if approved is False, else 'Looks good.'"
    )


class AgentState(TypedDict):
    ticket: str
    category: str
    priority: str
    confidence: float
    triage_reasoning: str
    draft_response: str
    qa_approved: bool
    qa_feedback: str
    retry_count: int
    trace_log: List[str]
    final_output: str


def build_ops_agent(model_name: str = "gemini-3.5-flash-lite", temperature: float = 0.1):
    llm = ChatGoogleGenerativeAI(model=model_name, temperature=temperature)

    def triage_node(state: AgentState) -> dict:
        t0 = time.time()
        structured_llm = llm.with_structured_output(TriageOutput)
        prompt = ChatPromptTemplate.from_messages([
            ("system", "You are an expert L1/L2 Support & Operations triage analyst. Classify the incoming ticket accurately."),
            ("human", "Ticket:\n{ticket}")
        ])
        result = (prompt | structured_llm).invoke({"ticket": state["ticket"]})
        elapsed = time.time() - t0
        return {
            "category": result.category,
            "priority": result.priority,
            "confidence": result.confidence,
            "triage_reasoning": result.reasoning,
            "trace_log": state.get("trace_log", []) + [
                f"triage_node ({elapsed:.2f}s) -> {result.category} | {result.priority} | conf={result.confidence:.2f}"
            ],
        }

    def clarify_node(state: AgentState) -> dict:
        msg = (
            f"Your ticket was classified as **{state['category']}** (confidence: {state['confidence']:.2f}), "
            "so we need a bit more detail before routing a fix:\n"
            "- What system, service, or error code is affected?\n"
            "- When did the issue start, and how many users are impacted?\n"
            "- What steps have you already tried?"
        )
        return {
            "final_output": msg,
            "trace_log": state.get("trace_log", []) + ["clarify_node -> requested missing info"],
        }

    def resolve_node(state: AgentState) -> dict:
        t0 = time.time()
        retry = state.get("retry_count", 0)
        feedback_note = (
            f"\nPrevious QA Feedback to fix: {state['qa_feedback']}"
            if state.get("qa_feedback") and retry > 0
            else ""
        )
        prompt = ChatPromptTemplate.from_messages([
            (
                "system",
                "You are a senior Operations Support Engineer. Draft a clear, concise, step-by-step "
                "resolution runbook for the ticket below.\n"
                "Include: (1) Likely Root Cause, (2) Immediate Action Steps, (3) Verification Check, "
                "and (4) Escalation Criteria. Never invent fake credentials or internal URLs."
            ),
            (
                "human",
                "Ticket: {ticket}\nCategory: {category} | Priority: {priority}{feedback_note}"
            )
        ])
        resp = (prompt | llm).invoke({
            "ticket": state["ticket"],
            "category": state["category"],
            "priority": state["priority"],
            "feedback_note": feedback_note,
        })
        content = resp.content
        text = "".join(b.get("text", "") for b in content if isinstance(b, dict)) if isinstance(content, list) else str(content)
        elapsed = time.time() - t0
        return {
            "draft_response": text,
            "retry_count": retry + 1,
            "trace_log": state.get("trace_log", []) + [
                f"resolve_node (attempt #{retry + 1}, {elapsed:.2f}s)"
            ],
        }

    def qa_review_node(state: AgentState) -> dict:
        t0 = time.time()
        structured_llm = llm.with_structured_output(QAReviewOutput)
        prompt = ChatPromptTemplate.from_messages([
            (
                "system",
                "You are a strict QA reviewer for Support Operations. Approve the draft ONLY if it "
                "has clear step-by-step actions, a verification check, escalation criteria, and no unsafe advice."
            ),
            ("human", "Ticket: {ticket}\n\nDraft Response:\n{draft_response}")
        ])
        result = (prompt | structured_llm).invoke({
            "ticket": state["ticket"],
            "draft_response": state["draft_response"],
        })
        elapsed = time.time() - t0
        updates = {
            "qa_approved": result.approved,
            "qa_feedback": result.feedback,
            "trace_log": state.get("trace_log", []) + [
                f"qa_review_node ({elapsed:.2f}s) -> approved={result.approved}"
            ],
        }
        if result.approved or state.get("retry_count", 0) >= 2:
            updates["final_output"] = state["draft_response"]
        return updates

    def route_after_triage(state: AgentState) -> Literal["clarify", "resolve"]:
        if state["category"] == "ambiguous" or state["confidence"] < 0.65:
            return "clarify"
        return "resolve"

    def route_after_qa(state: AgentState) -> Literal["resolve", "__end__"]:
        if not state.get("qa_approved", False) and state.get("retry_count", 0) < 2:
            return "resolve"
        return END

    workflow = StateGraph(AgentState)
    workflow.add_node("triage", triage_node)
    workflow.add_node("clarify", clarify_node)
    workflow.add_node("resolve", resolve_node)
    workflow.add_node("qa_review", qa_review_node)

    workflow.add_edge(START, "triage")
    workflow.add_conditional_edges(
        "triage",
        route_after_triage,
        {"clarify": "clarify", "resolve": "resolve"},
    )
    workflow.add_edge("clarify", END)
    workflow.add_edge("resolve", "qa_review")
    workflow.add_conditional_edges(
        "qa_review",
        route_after_qa,
        {"resolve": "resolve", END: END},
    )

    return workflow.compile()
