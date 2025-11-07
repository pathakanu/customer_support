import os
from typing import Dict, Literal, TypedDict

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, END
from pydantic import BaseModel


class State(TypedDict):
    query: str
    category: str
    sentiment: str
    response: str


class SupportRequest(BaseModel):
    query: str


class SupportResponse(BaseModel):
    category: str
    sentiment: Literal["Positive", "Neutral", "Negative"]
    response: str


def _categorize(state: State) -> Dict[str, str]:
    prompt = ChatPromptTemplate.from_template(
        "Categorize the following customer query into one of these categories: "
        "Technical, Billing, General. Query: {query}"
    )
    chain = prompt | ChatOpenAI(temperature=0)
    category = chain.invoke({"query": state["query"]}).content
    return {"category": category}


def _analyze_sentiment(state: State) -> Dict[str, str]:
    prompt = ChatPromptTemplate.from_template(
        "Analyze the sentiment of the following customer query. "
        "Respond with either 'Positive', 'Neutral', or 'Negative'. Query: {query}"
    )
    chain = prompt | ChatOpenAI(temperature=0)
    sentiment = chain.invoke({"query": state["query"]}).content
    return {"sentiment": sentiment}


def _handle_technical(state: State) -> Dict[str, str]:
    prompt = ChatPromptTemplate.from_template(
        "Provide a technical support response to the following query: {query}"
    )
    chain = prompt | ChatOpenAI(temperature=0)
    response = chain.invoke({"query": state["query"]}).content
    return {"response": response}


def _handle_billing(state: State) -> Dict[str, str]:
    prompt = ChatPromptTemplate.from_template(
        "Provide a billing support response to the following query: {query}"
    )
    chain = prompt | ChatOpenAI(temperature=0)
    response = chain.invoke({"query": state["query"]}).content
    return {"response": response}


def _handle_general(state: State) -> Dict[str, str]:
    prompt = ChatPromptTemplate.from_template(
        "Provide a general support response to the following query: {query}"
    )
    chain = prompt | ChatOpenAI(temperature=0)
    response = chain.invoke({"query": state["query"]}).content
    return {"response": response}


def _escalate(_: State) -> Dict[str, str]:
    return {
        "response": (
            "This query has been escalated to a human agent "
            "due to its negative sentiment."
        )
    }


def _route_query(state: State) -> str:
    if state["sentiment"] == "Negative":
        return "escalate"
    if state["category"] == "Technical":
        return "handle_technical"
    if state["category"] == "Billing":
        return "handle_billing"
    return "handle_general"


def _build_workflow() -> StateGraph:
    workflow = StateGraph(State)
    workflow.add_node("categorize", _categorize)
    workflow.add_node("analyze_sentiment", _analyze_sentiment)
    workflow.add_node("handle_technical", _handle_technical)
    workflow.add_node("handle_billing", _handle_billing)
    workflow.add_node("handle_general", _handle_general)
    workflow.add_node("escalate", _escalate)

    workflow.add_edge("categorize", "analyze_sentiment")
    workflow.add_conditional_edges(
        "analyze_sentiment",
        _route_query,
        {
            "handle_technical": "handle_technical",
            "handle_billing": "handle_billing",
            "handle_general": "handle_general",
            "escalate": "escalate",
        },
    )
    workflow.add_edge("handle_technical", END)
    workflow.add_edge("handle_billing", END)
    workflow.add_edge("handle_general", END)
    workflow.add_edge("escalate", END)
    workflow.set_entry_point("categorize")
    return workflow


def _ensure_openai_key() -> None:
    if not os.getenv("OPENAI_API_KEY"):
        raise RuntimeError(
            "OPENAI_API_KEY is not set. "
            "Ensure it is available in the environment or .env file."
        )


load_dotenv()
_ensure_openai_key()
_compiled_app = _build_workflow().compile()

api = FastAPI()


@api.get("/health")
def health() -> Dict[str, str]:
    return {"status": "ok"}


@api.post("/support", response_model=SupportResponse)
def run_customer_support(payload: SupportRequest) -> Dict[str, str]:
    state = {"query": payload.query}
    try:
        result = _compiled_app.invoke(state)
    except Exception as exc:  # pragma: no cover - FastAPI handles presentation
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    sentiment = result.get("sentiment", "Neutral")
    if sentiment not in {"Positive", "Neutral", "Negative"}:
        sentiment = "Neutral"

    return {
        "category": result.get("category", "General"),
        "sentiment": sentiment,
        "response": result.get("response", ""),
    }


def run() -> None:
    """Friendly entry-point for running with `python -m app.main`."""
    import uvicorn

    uvicorn.run("app.main:api", host="0.0.0.0", port=8000, reload=False)


if __name__ == "__main__":
    run()
