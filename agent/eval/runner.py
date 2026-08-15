"""Assemble and persist a versioned eval run.

Ties the two harnesses together (extraction accuracy + Q&A faithfulness) into a
single immutable run artifact tagged with the config that produced it. This is
what turns a prompt or retrieval change into a dated point on the dashboard.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

from sqlalchemy.ext.asyncio import AsyncSession

from agent.config import settings
from agent.eval.cases import EvalCase
from agent.eval.faithfulness import QACase, run_faithfulness_eval
from agent.eval.harness import EvalReport, run_eval
from agent.eval.store import (
    EvalRunRecord,
    ExtractionMetrics,
    FaithfulnessMetrics,
    make_run_id,
    save_run,
)


def _extraction_metrics(report: EvalReport, tolerance: float) -> ExtractionMetrics:
    return ExtractionMetrics(
        scored=len(report.scored),
        total=report.total,
        exact_matches=report.exact_matches,
        tolerance_matches=report.tolerance_matches,
        exact_rate=round(report.exact_rate, 4),
        tolerance_rate=round(report.tolerance_rate, 4),
        tolerance=tolerance,
        cases=[
            {
                "metric": r.metric,
                "cik": r.cik,
                "fiscal_period": r.fiscal_period,
                "expected": r.expected,
                "actual": r.actual,
                "confidence": r.confidence,
                "match": r.match,
                "rel_err": r.rel_err,
                "status": r.status,
            }
            for r in report.results
        ],
    )


def _faithfulness_metrics(report) -> FaithfulnessMetrics:
    return FaithfulnessMetrics(
        scored=len(report.scored),
        total=report.total,
        faithfulness=round(report.mean_faithfulness, 4),
        relevance=round(report.mean_relevance, 4),
        supported_rate=round(report.supported_rate, 4),
        cases=[
            {
                "question": r.question,
                "faithfulness": r.faithfulness,
                "relevance": r.relevance,
                "supported": r.supported,
                "unsupported_claims": r.unsupported_claims,
                "rationale": r.rationale,
                "status": r.status,
            }
            for r in report.results
        ],
    )


async def run_versioned_eval(
    session: AsyncSession,
    llm_provider,
    version: str,
    label: str = "",
    extraction_cases: Optional[list[EvalCase]] = None,
    qa_cases: Optional[list[QACase]] = None,
    tolerance: Optional[float] = None,
    config_extra: Optional[dict[str, Any]] = None,
    route_to_review: bool = False,
    persist: bool = True,
) -> EvalRunRecord:
    """Run both eval suites under one version tag and persist the artifact.

    Args:
        session: Database session
        llm_provider: LLM provider for extraction + judging
        version: Short version tag (e.g. ``v4-cot-prompt``) — the run's identity
        label: Human-readable description of what changed
        extraction_cases: Extraction cases (skipped if None/empty)
        qa_cases: Q&A faithfulness cases (skipped if None/empty)
        tolerance: Numeric tolerance for extraction (defaults to settings)
        config_extra: Extra config keys to record alongside the standard ones
        route_to_review: Enqueue extraction mismatches into the review queue
        persist: Write the artifact to disk (set False for dry runs)

    Returns:
        The assembled ``EvalRunRecord``.
    """
    tol = tolerance if tolerance is not None else settings.eval_tolerance
    now = datetime.utcnow()

    extraction = ExtractionMetrics(tolerance=tol)
    if extraction_cases:
        report = await run_eval(
            session, llm_provider, extraction_cases,
            tolerance=tol, route_to_review=route_to_review,
        )
        extraction = _extraction_metrics(report, tol)

    faithfulness = FaithfulnessMetrics()
    if qa_cases:
        qa_report = await run_faithfulness_eval(session, llm_provider, qa_cases)
        faithfulness = _faithfulness_metrics(qa_report)

    config: dict[str, Any] = {
        "prompt_version": version,
        "extraction_model": settings.gemini_extraction_model,
        "synthesis_model": settings.gemini_synthesis_model,
        "retrieval": "hybrid-dense+bm25-rrf",
        "tolerance": tol,
    }
    if config_extra:
        config.update(config_extra)

    record = EvalRunRecord(
        run_id=make_run_id(version, now),
        version=version,
        label=label,
        created_at=now.replace(microsecond=0).isoformat() + "Z",
        config=config,
        extraction=extraction,
        qa_faithfulness=faithfulness,
        seed=False,
    )

    if persist:
        save_run(record)
    return record


def load_qa_cases(path: str | Path) -> list[QACase]:
    """Load Q&A faithfulness cases from a JSON file."""
    raw = json.loads(Path(path).read_text())
    if isinstance(raw, dict) and "cases" in raw:
        raw = raw["cases"]
    return [QACase.from_dict(item) for item in raw]
