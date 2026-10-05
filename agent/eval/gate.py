"""Regression gate over recorded eval runs.

CI runs this against the newest artifact in ``agent/eval/runs/``: a change that
records an eval run scoring below the floors fails the build. It checks recorded
artifacts rather than re-running the harness, because a live run needs Vertex
credentials and a database of ingested filings that CI doesn't have.
"""

from __future__ import annotations

from dataclasses import dataclass

from agent.eval.store import EvalRunRecord


@dataclass
class GateResult:
    """Outcome of checking one run against the floors."""

    run_id: str
    failures: list[str]

    @property
    def passed(self) -> bool:
        return not self.failures


def check_gate(
    record: EvalRunRecord,
    min_extraction: float,
    min_faithfulness: float,
) -> GateResult:
    """Compare a run's headline metrics with the floors.

    Extraction uses the within-tolerance rate (the metric the harness reports as
    accuracy vs XBRL); Q&A uses mean judge faithfulness. A suite that scored
    zero cases fails too — an empty run must not pass by default.
    """
    failures: list[str] = []
    ext, qa = record.extraction, record.qa_faithfulness

    if ext.scored == 0:
        failures.append("extraction: no cases scored")
    elif ext.tolerance_rate < min_extraction:
        failures.append(
            f"extraction within-tolerance {ext.tolerance_rate:.2f} < floor {min_extraction:.2f}"
        )

    if qa.scored == 0:
        failures.append("qa faithfulness: no cases scored")
    elif qa.faithfulness < min_faithfulness:
        failures.append(
            f"qa faithfulness {qa.faithfulness:.2f} < floor {min_faithfulness:.2f}"
        )

    return GateResult(run_id=record.run_id, failures=failures)
