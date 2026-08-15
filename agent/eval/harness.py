"""Extraction-accuracy eval harness.

For each case we run the agent's real extraction path (retrieve -> LLM extract)
and compare the extracted number against the ``xbrl_facts`` ground truth for the
same company/metric/period. Mismatches (and, optionally, low-confidence
extractions) are routed into the human review queue.

The per-case runner shape (isolated run + tolerant output extraction) is adapted
from SuperMew's ``langsmith_eval.py``; the similarity metric is replaced with the
numeric-tolerance comparison in ``compare.py``.
"""

from dataclasses import dataclass, field
from typing import Optional

from sqlalchemy.ext.asyncio import AsyncSession

from agent.config import settings
from agent.eval.cases import EvalCase
from agent.eval.compare import compare
from agent.graph.build import _resolve_cik
from agent.graph.tools import extract_tool, retrieve_tool
from agent.memory.financial_facts import FinancialFactsStore
from agent.memory.review_queue import ReviewQueueStore


@dataclass
class CaseResult:
    """Outcome of a single eval case."""

    metric: str
    cik: str
    fiscal_period: Optional[str]
    expected: Optional[str] = None
    actual: Optional[str] = None
    confidence: Optional[float] = None
    match: bool = False
    rel_err: Optional[float] = None
    # ok | no_cik | no_ground_truth | no_chunks | extract_error
    status: str = "ok"
    error: Optional[str] = None


@dataclass
class EvalReport:
    """Aggregate results across all cases."""

    results: list[CaseResult] = field(default_factory=list)

    @property
    def total(self) -> int:
        return len(self.results)

    @property
    def scored(self) -> list[CaseResult]:
        """Cases we could actually score (had ground truth + an extraction)."""
        return [r for r in self.results if r.status == "ok"]

    @property
    def exact_matches(self) -> int:
        return sum(1 for r in self.scored if r.rel_err == 0.0)

    @property
    def tolerance_matches(self) -> int:
        return sum(1 for r in self.scored if r.match)

    @property
    def exact_rate(self) -> float:
        return self.exact_matches / len(self.scored) if self.scored else 0.0

    @property
    def tolerance_rate(self) -> float:
        return self.tolerance_matches / len(self.scored) if self.scored else 0.0

    def to_table(self) -> str:
        """Render a human-readable per-case table plus the aggregate summary."""
        lines = [
            f"{'metric':<20} {'period':<10} {'expected':>16} {'actual':>16} "
            f"{'conf':>5} {'match':>6} {'status':<16}",
            "-" * 96,
        ]
        for r in self.results:
            conf = f"{r.confidence:.2f}" if r.confidence is not None else "-"
            mark = "✓" if r.match else ("✗" if r.status == "ok" else "-")
            lines.append(
                f"{r.metric[:20]:<20} {(r.fiscal_period or '-'):<10} "
                f"{(r.expected or '-'):>16} {(r.actual or '-'):>16} "
                f"{conf:>5} {mark:>6} {r.status:<16}"
            )
        lines.append("-" * 96)
        lines.append(
            f"Scored {len(self.scored)}/{self.total}  |  "
            f"exact {self.exact_matches}/{len(self.scored)} "
            f"({self.exact_rate:.0%})  |  "
            f"within-tol {self.tolerance_matches}/{len(self.scored)} "
            f"({self.tolerance_rate:.0%})"
        )
        return "\n".join(lines)


def _best_fact(metric: str, facts: list[dict]) -> dict:
    """Pick the ground-truth row whose concept best matches the metric.

    The store's ILIKE lookup is deliberately loose ("revenue" also matches
    ``deferred_revenue`` and ``total_cost_of_revenue``), so taking an arbitrary
    row silently scores against the wrong concept. Rank candidates instead:
    exact concept name, then the canonical ``total_<metric>``, then fewest
    extra tokens beyond the metric's own words (alphabetical as a final,
    deterministic tiebreak). Only rows from the most recent fiscal period
    present are considered, so an unpinned case never mixes periods.
    """
    newest_period = facts[0].get("fiscal_period")
    candidates = [f for f in facts if f.get("fiscal_period") == newest_period]

    tokens = set(metric.lower().split())
    norm = "_".join(metric.lower().split())

    def rank(fact: dict) -> tuple:
        concept = str(fact.get("concept", "")).lower()
        if concept == norm:
            return (0, 0, concept)
        if concept == f"total_{norm}":
            return (1, 0, concept)
        extra = len(set(concept.split("_")) - tokens)
        return (2, extra, concept)

    return min(candidates, key=rank)


async def _run_case(
    session: AsyncSession,
    llm_provider,
    case: EvalCase,
    tolerance: float,
    route_to_review: bool,
) -> CaseResult:
    """Run one case through the extraction path and score it."""
    cik = await _resolve_cik(session, cik=case.cik, company=case.ticker)
    if not cik:
        return CaseResult(
            metric=case.metric, cik="", fiscal_period=case.fiscal_period,
            status="no_cik", error="Could not resolve a CIK for this case",
        )

    # Ground truth from xbrl_facts. Fetch several candidates and pick the
    # best-matching concept — the loose ILIKE lookup alone can land on a
    # cousin concept like deferred_revenue (see _best_fact).
    truth = await FinancialFactsStore.lookup(
        session, cik=cik, metric=case.metric, fiscal_period=case.fiscal_period, top_k=10
    )
    if not truth:
        return CaseResult(
            metric=case.metric, cik=cik, fiscal_period=case.fiscal_period,
            status="no_ground_truth",
            error="No xbrl_facts row for this cik/metric/period",
        )
    expected = _best_fact(case.metric, truth).get("value")

    # Retrieve context for the extraction.
    retrieved = await retrieve_tool(
        session, query=f"{case.metric} {case.fiscal_period or ''}".strip(),
        company_cik=cik, top_k=5,
    )
    chunks = retrieved.get("chunks", []) if retrieved.get("status") == "success" else []
    if not chunks:
        return CaseResult(
            metric=case.metric, cik=cik, fiscal_period=case.fiscal_period,
            expected=str(expected), status="no_chunks",
            error="Retrieval returned no chunks to extract from",
        )
    context = "\n".join(c.get("text", "") for c in chunks[:3])

    extracted = await extract_tool(
        session, metric=case.metric, context=context,
        llm_provider=llm_provider, fiscal_period=case.fiscal_period,
    )
    if extracted.get("status") != "success":
        return CaseResult(
            metric=case.metric, cik=cik, fiscal_period=case.fiscal_period,
            expected=str(expected), status="extract_error",
            error=extracted.get("error"),
        )

    actual = extracted.get("value")
    confidence = extracted.get("confidence")
    match, rel_err = compare(expected, actual, tolerance)

    result = CaseResult(
        metric=case.metric, cik=cik, fiscal_period=case.fiscal_period,
        expected=str(expected), actual=str(actual), confidence=confidence,
        match=match, rel_err=rel_err, status="ok",
    )

    if route_to_review and not match:
        await ReviewQueueStore.enqueue(
            session,
            filing_id=chunks[0].get("filing_id"),
            metric=case.metric,
            extracted_value=str(actual),
            failure_reason="eval_mismatch",
            confidence_score=confidence,
            extraction_context=context[:2000],
        )

    return result


async def run_eval(
    session: AsyncSession,
    llm_provider,
    cases: list[EvalCase],
    tolerance: Optional[float] = None,
    route_to_review: bool = False,
) -> EvalReport:
    """Run every case and return an aggregate report.

    Args:
        session: Database session
        llm_provider: LLM provider for the extraction step
        cases: Eval cases to run
        tolerance: Relative tolerance (defaults to ``settings.eval_tolerance``)
        route_to_review: If True, enqueue mismatches into the review queue

    Returns:
        An ``EvalReport`` with per-case results and aggregate rates.
    """
    tol = tolerance if tolerance is not None else settings.eval_tolerance
    report = EvalReport()
    for case in cases:
        result = await _run_case(session, llm_provider, case, tol, route_to_review)
        report.results.append(result)
    return report
