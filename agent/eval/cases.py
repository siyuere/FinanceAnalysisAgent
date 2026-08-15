"""Eval case definitions and loading.

An eval case is deliberately thin: ``{ticker, cik, metric, fiscal_period}``. The
expected value is NOT stored — it's resolved live from ``xbrl_facts`` at run
time (see ``harness.run_eval``), so the gold set never goes stale against a
re-ingest and needs no hand-curated numbers.
"""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from agent.db.models import XBRLFact


@dataclass
class EvalCase:
    """A single extraction-accuracy case."""

    metric: str
    ticker: Optional[str] = None
    cik: Optional[str] = None
    fiscal_period: Optional[str] = None

    @classmethod
    def from_dict(cls, data: dict) -> "EvalCase":
        return cls(
            metric=data["metric"],
            ticker=data.get("ticker"),
            cik=data.get("cik"),
            fiscal_period=data.get("fiscal_period"),
        )


def load_cases(path: str | Path) -> list[EvalCase]:
    """Load eval cases from a JSON file (a list of case objects)."""
    raw = json.loads(Path(path).read_text())
    if isinstance(raw, dict) and "cases" in raw:
        raw = raw["cases"]
    return [EvalCase.from_dict(item) for item in raw]


async def bootstrap_from_xbrl(
    session: AsyncSession,
    ciks: Optional[list[str]] = None,
    metrics: Optional[list[str]] = None,
) -> list[EvalCase]:
    """Auto-generate eval cases from existing xbrl_facts.

    Useful for seeding a gold set without hand-writing it: pick a few headline
    metrics per company for the most recent fiscal period present.

    Args:
        session: Database session
        ciks: Restrict to these CIKs (default: all companies with facts)
        metrics: Metric phrases to probe (default: revenue, net income,
            operating income)

    Returns:
        A list of EvalCase (one per cik/metric with a matching fact).
    """
    metrics = metrics or ["revenue", "net income", "operating income"]

    stmt = select(XBRLFact.cik).distinct()
    if ciks:
        stmt = stmt.where(XBRLFact.cik.in_(ciks))
    found_ciks = list((await session.execute(stmt)).scalars().all())

    cases: list[EvalCase] = []
    for cik in found_ciks:
        # Most recent fiscal period for this company.
        period = (
            await session.execute(
                select(XBRLFact.fiscal_period)
                .where(XBRLFact.cik == cik)
                .order_by(XBRLFact.fiscal_period.desc())
                .limit(1)
            )
        ).scalars().first()
        for metric in metrics:
            cases.append(EvalCase(metric=metric, cik=cik, fiscal_period=period))
    return cases
