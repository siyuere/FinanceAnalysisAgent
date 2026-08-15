"""Evaluation harness: scores LLM extractions against XBRL ground truth and
Q&A answers against retrieved context, persisted as versioned run artifacts."""

from agent.eval.cases import EvalCase, bootstrap_from_xbrl, load_cases
from agent.eval.compare import compare, normalize_number
from agent.eval.faithfulness import (
    FaithfulnessReport,
    QACase,
    QAResult,
    run_faithfulness_eval,
)
from agent.eval.harness import CaseResult, EvalReport, run_eval
from agent.eval.runner import load_qa_cases, run_versioned_eval
from agent.eval.store import (
    EvalRunRecord,
    ExtractionMetrics,
    FaithfulnessMetrics,
    get_run,
    list_runs,
    save_run,
)

__all__ = [
    "EvalCase",
    "load_cases",
    "bootstrap_from_xbrl",
    "compare",
    "normalize_number",
    "run_eval",
    "EvalReport",
    "CaseResult",
    "QACase",
    "QAResult",
    "FaithfulnessReport",
    "run_faithfulness_eval",
    "run_versioned_eval",
    "load_qa_cases",
    "EvalRunRecord",
    "ExtractionMetrics",
    "FaithfulnessMetrics",
    "get_run",
    "list_runs",
    "save_run",
]
