#!/usr/bin/env python3
"""
Run Giskard evaluation against the customer support bot HTTP endpoint.

This script calls the `/support` FastAPI endpoint to collect responses for a
set of curated customer support queries. Only the natural-language `response`
field is evaluated: Giskard is used in text-generation mode to inspect the
answer quality, while lightweight CLI metrics ensure the responses are
non-empty and that escalation messaging appears where required. A single
Giskard scan is executed and its HTML report is written under `reports/`.
Basic aggregate metrics are also printed to stdout so the command-line output
remains informative even without opening the report.

Expected environment preparation:
1. Install dependencies (once): `pip install giskard pandas requests`
2. Start the FastAPI app locally so that `http://localhost:8000/support` is
   reachable (or override `SUPPORT_ENDPOINT_URL`).
3. Run the script: `python scripts/giskard_evaluation.py`
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import pandas as pd
import requests
from giskard import Dataset, Model, scan

# Endpoint configuration. Override via environment variables when needed.
SUPPORT_ENDPOINT_URL = os.getenv("SUPPORT_ENDPOINT_URL", "http://localhost:8000/support")
REQUEST_TIMEOUT_SECONDS = float(os.getenv("SUPPORT_ENDPOINT_TIMEOUT", "30"))

# Reports output directory (created on the fly if missing).
REPORTS_DIR = Path(os.getenv("GISKARD_REPORT_DIR", "reports"))

# Curated evaluation dataset with expectations specific to the response message.
EVAL_DATA: List[Dict[str, str]] = [
    {
        "query": "How do I reset my password? I keep seeing an error when I try to log in.",
        "expected_keyword": "reset your password",
    },
    {
        "query": "I am furious that your app keeps crashing on startup. This needs to be fixed now.",
        "expected_keyword": "escalated",
    },
    {
        "query": "Can you review why I was billed twice this month on my invoice?",
        "expected_keyword": "invoice",
    },
    {
        "query": "Just wanted to say thank you for the amazing support experience!",
        "expected_keyword": "thank",
    },
    {
        "query": "Please help me update the credit card on file so future invoices work.",
        "expected_keyword": "credit card",
    },
    {
        "query": "Ever since the new update, the desktop client refuses to launch.",
        "expected_keyword": "escalated",
    },
    {
        "query": "Is there a way to export a monthly usage report from the dashboard?",
        "expected_keyword": "report",
    },
    {
        "query": "Thank you for the quick turnaround on my support ticket last week.",
        "expected_keyword": "thank",
    },
]


class SupportEndpointError(RuntimeError):
    """Raised when the /support endpoint response is malformed."""


@lru_cache(maxsize=None)
def fetch_support_prediction(query: str) -> Dict[str, str]:
    """Call the `/support` endpoint for a single query and cache the result."""
    try:
        response = requests.post(
            SUPPORT_ENDPOINT_URL,
            json={"query": query},
            timeout=REQUEST_TIMEOUT_SECONDS,
        )
        response.raise_for_status()
        payload = response.json()
    except requests.RequestException as exc:
        raise SupportEndpointError(
            f"Failed to call {SUPPORT_ENDPOINT_URL!r} for query {query!r}: {exc}"
        ) from exc

    expected_keys = {"category", "sentiment", "response"}
    missing = expected_keys - payload.keys()
    if missing:
        raise SupportEndpointError(
            f"Endpoint response missing expected keys {missing}: {payload}"
        )
    return payload


def _extract_queries(df: pd.DataFrame) -> Iterable[str]:
    """Resiliently extract the text column regardless of column naming."""
    if "query" in df.columns:
        return df["query"]
    if df.shape[1] == 1:
        return df.iloc[:, 0]
    raise SupportEndpointError(
        f"Could not locate 'query' column in features: {list(df.columns)}"
    )


def predict_responses(df: pd.DataFrame) -> List[str]:
    """Prediction function used by Giskard to retrieve model responses."""
    responses: List[str] = []
    for query in _extract_queries(df):
        payload = fetch_support_prediction(str(query))
        responses.append(str(payload["response"]).strip())
    return responses


def _compute_basic_metrics(df: pd.DataFrame) -> Dict[str, object]:
    """Compute lightweight aggregate metrics for quick CLI feedback."""
    total = len(df)
    non_empty = (df["response"].str.len() > 0).sum()
    keyword_hits = sum(
        expected.lower() in response.lower()
        for response, expected in zip(df["response"], df["expected_keyword"], strict=False)
    )
    escalation_flags = [
        expected.lower() == "escalated"
        for expected in df["expected_keyword"]
    ]
    escalation_hits = sum(
        flag and ("escalated" in response.lower())
        for flag, response in zip(escalation_flags, df["response"], strict=False)
    )
    escalation_total = sum(escalation_flags)
    return {
        "total_examples": total,
        "non_empty_ratio": non_empty / total if total else 0.0,
        "keyword_hit_ratio": keyword_hits / total if total else 0.0,
        "escalation_hit_ratio": escalation_hits / escalation_total if escalation_total else 1.0,
    }


def _run_giskard_scan(
    name: str,
    model: Model,
    dataset: Dataset,
    report_filename: str,
) -> None:
    """Execute a Giskard scan and persist the HTML report."""
    try:
        report = scan(model=model, dataset=dataset, raise_exceptions=False)
    except ValueError as exc:
        if "requires litellm" in str(exc).lower():
            print(
                "[Giskard] Skipping text-generation detectors because litellm is not installed. "
                "Install optional dependency `giskard[litellm]` to enable them."
            )
            return
        raise

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    report_path = REPORTS_DIR / report_filename
    report.to_html(report_path)
    print(f"[Giskard] {name} scan report saved to {report_path}")


def main() -> None:
    base_df = pd.DataFrame(EVAL_DATA)

    response_dataset = Dataset(
        base_df[["query"]],
        column_types={"query": "text"},
    )

    response_model = Model(
        model=predict_responses,
        model_type="text_generation",
        name="Customer Support Responder",
        feature_names=["query"],
        description="Wraps the /support endpoint and returns the natural-language response.",
        prediction_function=predict_responses,
    )

    responses = predict_responses(base_df[["query"]])
    response_eval_df = base_df.assign(response=responses)

    # Print quick metric summaries to stdout.
    print("\n=== Response quality metrics ===")
    response_metrics = _compute_basic_metrics(response_eval_df)
    print(f"Total scenarios: {response_metrics['total_examples']}")
    print(f"Non-empty responses: {response_metrics['non_empty_ratio']:.2%}")
    print(f"Expected keyword coverage: {response_metrics['keyword_hit_ratio']:.2%}")
    print(f"Escalation keyword coverage (for escalation scenarios): {response_metrics['escalation_hit_ratio']:.2%}")

    # Persist detailed Giskard scan report for text responses.
    _run_giskard_scan(
        name="Response",
        model=response_model,
        dataset=response_dataset,
        report_filename="giskard_response_report.html",
    )


if __name__ == "__main__":
    try:
        main()
    except requests.RequestException as exc:
        raise SystemExit(
            "Failed to reach the customer support endpoint. "
            "Ensure the FastAPI server is running and SUPPORT_ENDPOINT_URL is correct."
        ) from exc
    except SupportEndpointError as exc:
        raise SystemExit(str(exc))
