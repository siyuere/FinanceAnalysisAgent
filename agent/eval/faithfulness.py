"""Q&A faithfulness eval (LLM-as-judge).

Extraction accuracy tells us whether a single number is right; it says nothing
about whether the agent's *prose answers* stay grounded in the filings it
retrieved. This harness closes that gap: for each question we run the real query
path (retrieve → synthesize), then a judge model scores the answer against the
retrieved context on two axes —

* **faithfulness** — are the answer's claims supported by the context, with no
  fabricated figures or unsupported assertions?
* **relevance** — does the answer actually address the question asked?

The judge only ever sees the retrieved context, never the open web, so a high
faithfulness score means "grounded in what we gave it," which is exactly the
property a retrieval or prompt change should move.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from pydantic import BaseModel, Field
from sqlalchemy.ext.asyncio import AsyncSession

from agent.graph.build import run_query


@dataclass
class QACase:
    """A single faithfulness question."""

    question: str
    company: Optional[str] = None  # ticker or name, passed through to the agent

    @classmethod
    def from_dict(cls, data: dict) -> "QACase":
        return cls(question=data["question"], company=data.get("company"))


class FaithfulnessVerdict(BaseModel):
    """Structured judge output for one answer."""

    faithfulness: float = Field(
        ..., ge=0.0, le=1.0,
        description="0..1 — fraction of the answer's claims supported by the context",
    )
    relevance: float = Field(
        ..., ge=0.0, le=1.0,
        description="0..1 — how directly the answer addresses the question",
    )
    unsupported_claims: list[str] = Field(
        default_factory=list,
        description="Claims in the answer NOT supported by the retrieved context",
    )
    rationale: str = Field(default="", description="One-sentence justification")


@dataclass
class QAResult:
    """Outcome of judging a single Q&A case."""

    question: str
    answer: str = ""
    faithfulness: Optional[float] = None
    relevance: Optional[float] = None
    unsupported_claims: list[str] = field(default_factory=list)
    rationale: str = ""
    supported: bool = False  # zero unsupported claims
    status: str = "ok"  # ok | no_context | query_error | judge_error
    error: Optional[str] = None


@dataclass
class FaithfulnessReport:
    """Aggregate faithfulness results across all Q&A cases."""

    results: list[QAResult] = field(default_factory=list)

    @property
    def total(self) -> int:
        return len(self.results)

    @property
    def scored(self) -> list[QAResult]:
        return [r for r in self.results if r.status == "ok"]

    @property
    def mean_faithfulness(self) -> float:
        vals = [r.faithfulness for r in self.scored if r.faithfulness is not None]
        return sum(vals) / len(vals) if vals else 0.0

    @property
    def mean_relevance(self) -> float:
        vals = [r.relevance for r in self.scored if r.relevance is not None]
        return sum(vals) / len(vals) if vals else 0.0

    @property
    def supported_rate(self) -> float:
        if not self.scored:
            return 0.0
        return sum(1 for r in self.scored if r.supported) / len(self.scored)


_JUDGE_SYSTEM = (
    "You are a strict evaluator of a financial-analysis assistant. You are given a "
    "QUESTION, the CONTEXT passages the assistant retrieved, and its ANSWER. Judge "
    "the ANSWER only against the CONTEXT — never your own outside knowledge. Score "
    "faithfulness as the fraction of the answer's factual claims that the context "
    "supports (penalize any fabricated number or unsupported assertion), and "
    "relevance as how directly the answer addresses the question. List every claim "
    "not grounded in the context. Be conservative: when a figure is not in the "
    "context, it is unsupported."
)


def _judge_prompt(question: str, context: str, answer: str) -> str:
    return (
        f"QUESTION:\n{question}\n\n"
        f"CONTEXT:\n{context or '(no context retrieved)'}\n\n"
        f"ANSWER:\n{answer}\n\n"
        "Return your judgment as structured JSON."
    )


async def _run_case(session: AsyncSession, llm_provider, case: QACase) -> QAResult:
    """Run one Q&A case through the real query path, then judge it."""
    # ``case.company`` is advisory metadata; the questions name the company and
    # the agent's planner resolves it (run_query takes no company kwarg).
    try:
        result = await run_query(
            query=case.question, db_session=session, llm_provider=llm_provider,
        )
    except Exception as e:  # noqa: BLE001 - surface as a case status, not a crash
        return QAResult(question=case.question, status="query_error", error=str(e))

    answer = result.get("answer", "")
    citations = result.get("citations", []) or []
    # Reconstruct the grounding context the judge scores against: prefer explicit
    # retrieved-chunk text, fall back to citation snippets.
    context_parts = [
        c.get("text") or c.get("snippet") or ""
        for c in (result.get("retrieved_chunks") or citations)
    ]
    context = "\n\n".join(p for p in context_parts if p).strip()

    if not answer.strip():
        return QAResult(question=case.question, status="no_context",
                        error="Agent produced no answer")

    try:
        verdict = await llm_provider.complete_structured(
            messages=[
                {"role": "system", "content": _JUDGE_SYSTEM},
                {"role": "user", "content": _judge_prompt(case.question, context, answer)},
            ],
            schema=FaithfulnessVerdict,
            temperature=0.0,
        )
    except Exception as e:  # noqa: BLE001
        return QAResult(question=case.question, answer=answer,
                        status="judge_error", error=str(e))

    return QAResult(
        question=case.question,
        answer=answer,
        faithfulness=verdict.faithfulness,
        relevance=verdict.relevance,
        unsupported_claims=verdict.unsupported_claims,
        rationale=verdict.rationale,
        supported=len(verdict.unsupported_claims) == 0,
        status="ok",
    )


async def run_faithfulness_eval(
    session: AsyncSession, llm_provider, cases: list[QACase]
) -> FaithfulnessReport:
    """Run and judge every Q&A case; return the aggregate report."""
    report = FaithfulnessReport()
    for case in cases:
        report.results.append(await _run_case(session, llm_provider, case))
    return report
