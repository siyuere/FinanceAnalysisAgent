"""Tests for the eval regression gate."""

from agent.eval.gate import check_gate
from agent.eval.store import EvalRunRecord, ExtractionMetrics, FaithfulnessMetrics


def _run(tolerance_rate: float, faithfulness: float, scored: int = 5) -> EvalRunRecord:
    return EvalRunRecord(
        run_id="r1",
        version="v-test",
        label="",
        created_at="2026-10-05T00:00:00Z",
        extraction=ExtractionMetrics(scored=scored, total=5, tolerance_rate=tolerance_rate),
        qa_faithfulness=FaithfulnessMetrics(scored=scored, total=5, faithfulness=faithfulness),
    )


def test_passes_at_floor():
    assert check_gate(_run(0.5, 0.38), min_extraction=0.5, min_faithfulness=0.38).passed


def test_fails_below_either_floor():
    result = check_gate(_run(0.4, 0.9), min_extraction=0.5, min_faithfulness=0.38)
    assert not result.passed
    assert "extraction" in result.failures[0]

    result = check_gate(_run(0.9, 0.2), min_extraction=0.5, min_faithfulness=0.38)
    assert [f for f in result.failures if "faithfulness" in f]


def test_empty_run_fails():
    result = check_gate(_run(1.0, 1.0, scored=0), min_extraction=0.0, min_faithfulness=0.0)
    assert len(result.failures) == 2
