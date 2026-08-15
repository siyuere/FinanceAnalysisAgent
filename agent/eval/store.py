"""Versioned eval-run persistence.

Each eval run is an immutable JSON artifact under ``agent/eval/runs/``. A run
bundles the two metrics that matter for this agent — extraction accuracy against
XBRL ground truth, and Q&A faithfulness from the LLM judge — together with the
config that produced them (prompt version, retrieval settings, models). Storing
runs as files (rather than DB rows) keeps the gold-set/versioning story simple:
a run is a snapshot artifact you can diff, and the dashboard reads the history to
show a prompt or retrieval change as a measured delta over time.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

RUNS_DIR = Path(__file__).parent / "runs"


@dataclass
class ExtractionMetrics:
    """Extraction-vs-XBRL aggregate for a run."""

    scored: int = 0
    total: int = 0
    exact_matches: int = 0
    tolerance_matches: int = 0
    exact_rate: float = 0.0
    tolerance_rate: float = 0.0
    tolerance: float = 0.01
    cases: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class FaithfulnessMetrics:
    """Q&A faithfulness (LLM-judge) aggregate for a run."""

    scored: int = 0
    total: int = 0
    faithfulness: float = 0.0  # mean 0..1: are claims grounded in retrieved context?
    relevance: float = 0.0  # mean 0..1: does the answer address the question?
    supported_rate: float = 0.0  # fraction of answers with zero unsupported claims
    cases: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class EvalRunRecord:
    """A single versioned eval run — one point on the dashboard's time axis."""

    run_id: str
    version: str
    label: str
    created_at: str
    config: dict[str, Any] = field(default_factory=dict)
    extraction: ExtractionMetrics = field(default_factory=ExtractionMetrics)
    qa_faithfulness: FaithfulnessMetrics = field(default_factory=FaithfulnessMetrics)
    seed: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def summary(self) -> dict[str, Any]:
        """Lightweight view for the list endpoint (no per-case detail)."""
        d = self.to_dict()
        d["extraction"] = {k: v for k, v in d["extraction"].items() if k != "cases"}
        d["qa_faithfulness"] = {
            k: v for k, v in d["qa_faithfulness"].items() if k != "cases"
        }
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "EvalRunRecord":
        extraction = ExtractionMetrics(**data.get("extraction", {}))
        qa = FaithfulnessMetrics(**data.get("qa_faithfulness", {}))
        return cls(
            run_id=data["run_id"],
            version=data["version"],
            label=data.get("label", ""),
            created_at=data["created_at"],
            config=data.get("config", {}),
            extraction=extraction,
            qa_faithfulness=qa,
            seed=data.get("seed", False),
        )


def make_run_id(version: str, when: Optional[datetime] = None) -> str:
    """Timestamp-prefixed, sortable run id (e.g. ``20260714-143000-v4-cot``)."""
    when = when or datetime.utcnow()
    slug = "".join(c if c.isalnum() or c in "-_" else "-" for c in version).strip("-")
    return f"{when.strftime('%Y%m%d-%H%M%S')}-{slug or 'run'}"


def save_run(record: EvalRunRecord, runs_dir: Path = RUNS_DIR) -> Path:
    """Persist a run artifact and return its path."""
    runs_dir.mkdir(parents=True, exist_ok=True)
    path = runs_dir / f"{record.run_id}.json"
    path.write_text(json.dumps(record.to_dict(), indent=2, ensure_ascii=False))
    return path


def get_run(run_id: str, runs_dir: Path = RUNS_DIR) -> Optional[EvalRunRecord]:
    """Load a single run by id (with full per-case detail), or None."""
    path = runs_dir / f"{run_id}.json"
    if not path.exists():
        return None
    return EvalRunRecord.from_dict(json.loads(path.read_text()))


def list_runs(runs_dir: Path = RUNS_DIR) -> list[EvalRunRecord]:
    """All runs, oldest → newest (the dashboard's left-to-right time order)."""
    if not runs_dir.exists():
        return []
    records: list[EvalRunRecord] = []
    for path in runs_dir.glob("*.json"):
        try:
            records.append(EvalRunRecord.from_dict(json.loads(path.read_text())))
        except (json.JSONDecodeError, KeyError):
            # Skip malformed artifacts rather than failing the whole listing.
            continue
    records.sort(key=lambda r: (r.created_at, r.run_id))
    return records
