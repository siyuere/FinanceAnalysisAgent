"""CLI interface using Typer."""

import asyncio
import os
from pathlib import Path
from typing import Optional

import typer

from agent.config import settings
from agent.db import init_db, async_session_factory
from agent.ingestion.pipeline import (
    ingest_company_filings,
    reindex_milvus,
    repair_incomplete_filings,
)
from agent.graph.build import run_query
from agent.llm.vertex import VertexProvider


app = typer.Typer(help="Filing Analysis Agent CLI")

review_app = typer.Typer(help="Human-in-the-loop review queue")
app.add_typer(review_app, name="review")

_DEFAULT_GOLD = Path(__file__).parent / "eval" / "datasets" / "gold.json"
_DEFAULT_QA = Path(__file__).parent / "eval" / "datasets" / "qa_gold.json"


@app.command()
def ingest(
    ticker: str = typer.Option(..., help="Stock ticker symbol"),
    forms: str = typer.Option(
        "10-K,10-Q",
        help="Comma-separated form types to ingest",
    ),
    limit: Optional[int] = typer.Option(
        None,
        help="Maximum number of filings to ingest",
    ),
):
    """Ingest SEC filings for a company."""
    asyncio.run(_ingest_impl(ticker, forms, limit))


async def _ingest_impl(ticker: str, forms: str, limit: Optional[int]):
    """Implementation of ingest command."""
    await init_db()

    form_list = [f.strip() for f in forms.split(",")]

    typer.echo(f"Ingesting {ticker} filings...")
    try:
        result = await ingest_company_filings(
            ticker=ticker,
            forms=form_list,
            limit=limit,
        )

        typer.echo(f"✓ Ingestion complete (CIK {result['cik']}):")
        typer.echo(f"  Filings ingested (new): {result['filings_ingested']}")
        typer.echo(f"  Filings skipped (already present): {result['filings_skipped']}")
        typer.echo(f"  Filings failed: {result['filings_failed']}")
    except Exception as e:
        typer.echo(f"✗ Ingestion failed: {e}", err=True)
        raise typer.Exit(1)


@app.command("scheduled-ingest")
def scheduled_ingest(
    tickers: Optional[str] = typer.Option(
        None,
        help="Comma-separated tickers (default: SCHEDULED_TICKERS from settings)",
    ),
    forms: str = typer.Option(
        "10-K,10-Q",
        help="Comma-separated form types to ingest",
    ),
    limit: Optional[int] = typer.Option(
        None,
        help="Maximum number of filings to ingest per company",
    ),
    delay: float = typer.Option(
        5.0,
        help="Seconds to pause between companies (EDGAR/Vertex courtesy)",
    ),
):
    """Refresh filings for all tracked tickers (for cron/launchd).

    Each company is isolated: a failure is logged and the run moves on. Exits
    nonzero only if a whole company failed (unhandled error), so cron
    mail/monitoring fires on real problems — not on individual old filings that
    can never be fetched (pre-2001 .txt submissions fail every run by design).
    Safe to re-run — already-ingested filings are skipped by accession number.
    """
    raise typer.Exit(asyncio.run(_scheduled_ingest_impl(tickers, forms, limit, delay)))


async def _scheduled_ingest_impl(
    tickers: Optional[str], forms: str, limit: Optional[int], delay: float
) -> int:
    """Implementation of scheduled-ingest command. Returns the exit code."""
    ticker_list = [
        t.strip().upper()
        for t in (tickers or settings.scheduled_tickers).split(",")
        if t.strip()
    ]
    if not ticker_list:
        typer.echo(
            "✗ No tickers: pass --tickers or set SCHEDULED_TICKERS in .env",
            err=True,
        )
        return 1

    await init_db()
    form_list = [f.strip() for f in forms.split(",")]

    new_filings = 0
    skipped_filings = 0
    failed_filings = 0
    failed_companies: list[str] = []
    for i, ticker in enumerate(ticker_list):
        if i > 0 and delay > 0:
            await asyncio.sleep(delay)
        try:
            result = await ingest_company_filings(
                ticker=ticker, forms=form_list, limit=limit
            )
        except Exception as e:
            failed_companies.append(ticker)
            typer.echo(f"✗ {ticker}: {e}", err=True)
            continue
        new_filings += result["filings_ingested"]
        skipped_filings += result["filings_skipped"]
        failed_filings += result["filings_failed"]
        typer.echo(
            f"✓ {ticker}: {result['filings_ingested']} new, "
            f"{result['filings_skipped']} skipped, "
            f"{result['filings_failed']} failed"
        )

    typer.echo(
        f"scheduled-ingest: {len(ticker_list)} companies, {new_filings} new filings, "
        f"{skipped_filings} skipped, {failed_filings} filings failed, "
        f"{len(failed_companies)} companies failed"
        + (f" ({', '.join(failed_companies)})" if failed_companies else "")
    )
    # Per-filing failures (e.g. unfetchable pre-2001 .txt filings) are expected
    # and must not alarm nightly; only a whole-company failure is exit-worthy.
    return 1 if failed_companies else 0


@app.command()
def repair(
    apply: bool = typer.Option(
        False,
        "--apply",
        help="Actually delete the damaged filings (default: report only)",
    ),
):
    """Find filings with NULL-embedding chunks and delete them for re-ingest.

    These were committed while embedding silently failed (pre-fix): they pass
    the already-ingested skip check but are invisible to search. After deleting
    with --apply, re-run ingest for the affected tickers.
    """
    asyncio.run(_repair_impl(apply))


async def _repair_impl(apply: bool):
    """Implementation of repair command."""
    await init_db()
    try:
        damaged = await repair_incomplete_filings(apply=apply)
    except Exception as e:
        typer.echo(f"✗ Repair failed: {e}", err=True)
        raise typer.Exit(1)

    if not damaged:
        typer.echo("✓ No damaged filings found")
        return

    verb = "Deleted" if apply else "Found"
    typer.echo(f"{verb} {len(damaged)} filing(s) with NULL-embedding chunks:")
    for row in damaged:
        typer.echo(
            f"  {row['ticker']:<6} {row['form_type']:<8} {row['filing_date']}  "
            f"{row['accession_number']}"
        )
    if apply:
        tickers = sorted({row["ticker"] for row in damaged})
        typer.echo(f"Re-ingest to restore them: --tickers {','.join(tickers)}")
    else:
        typer.echo("Run again with --apply to delete them for re-ingest.")


@app.command()
def ask(
    query: str = typer.Argument(..., help="Question to ask about filings"),
    ticker: Optional[str] = typer.Option(
        None,
        help="Optional: filter to specific company ticker",
    ),
    debug: bool = typer.Option(
        False,
        "--debug",
        "-d",
        help="Print the workflow trace (plan, retrieval, fact lookups, context) to stderr",
    ),
):
    """Ask a question about SEC filings."""
    if debug:
        os.environ["AGENT_DEBUG"] = "1"
    asyncio.run(_ask_impl(query, ticker))


async def _ask_impl(query: str, ticker: Optional[str]):
    """Implementation of ask command."""
    await init_db()

    typer.echo(f"Question: {query}")
    typer.echo("Analyzing filings...")

    try:
        # Initialize LLM provider
        llm_provider = VertexProvider()

        # Get database session
        async with async_session_factory() as session:
            result = await run_query(
                query=query,
                db_session=session,
                llm_provider=llm_provider,
            )

        typer.echo("\n" + "=" * 60)
        typer.echo("ANSWER:")
        typer.echo("=" * 60)
        typer.echo(result.get("answer", "No answer generated"))

        if result.get("citations"):
            typer.echo("\n" + "=" * 60)
            typer.echo("CITATIONS:")
            typer.echo("=" * 60)
            for citation in result["citations"]:
                company = citation.get("company") or "?"
                typer.echo(f"- [{company}] {citation.get('section')} ({citation.get('filing_date')})")
                typer.echo(f"  Accession: {citation.get('accession_number')}")

        if result.get("errors"):
            typer.echo("\n" + "=" * 60)
            typer.echo("WARNINGS:")
            typer.echo("=" * 60)
            for error in result["errors"]:
                typer.echo(f"- {error}")

    except Exception as e:
        typer.echo(f"✗ Query failed: {e}", err=True)
        raise typer.Exit(1)


@app.command()
def serve(
    host: str = typer.Option("0.0.0.0", help="Bind address"),
    port: int = typer.Option(8000, help="Port"),
    reload: bool = typer.Option(False, "--reload", help="Auto-reload on code changes"),
    debug: bool = typer.Option(
        False,
        "--debug",
        "-d",
        help="Print the workflow trace (plan, retrieval, tool calls, context) to stderr",
    ),
):
    """Run the API + chat web UI (serves frontend/dist when built)."""
    import uvicorn

    if debug:
        os.environ["AGENT_DEBUG"] = "1"

    uvicorn.run("agent.api:app", host=host, port=port, reload=reload)


@app.command()
def reindex(
    batch_size: int = typer.Option(256, help="Chunks per Milvus upsert batch"),
):
    """Rebuild the Milvus vector index from existing Postgres chunks."""
    asyncio.run(_reindex_impl(batch_size))


async def _reindex_impl(batch_size: int):
    """Implementation of reindex command."""
    await init_db()
    typer.echo("Reindexing chunks into Milvus...")
    try:
        count = await reindex_milvus(batch_size=batch_size)
        typer.echo(f"✓ Reindexed {count} chunks into Milvus")
    except Exception as e:
        typer.echo(f"✗ Reindex failed: {e}", err=True)
        raise typer.Exit(1)


@app.command("eval")
def eval_cmd(
    cases: str = typer.Option(
        str(_DEFAULT_GOLD),
        help="Path to a JSON file of eval cases (ignored when --bootstrap is set)",
    ),
    bootstrap: bool = typer.Option(
        False,
        "--bootstrap",
        help="Auto-generate cases from xbrl_facts instead of reading a JSON file",
    ),
    ticker: Optional[str] = typer.Option(
        None,
        help="With --bootstrap, restrict generated cases to this company (CIK or ticker)",
    ),
    tolerance: Optional[float] = typer.Option(
        None,
        help="Relative tolerance for numeric match (default: settings.eval_tolerance)",
    ),
    route_to_review: bool = typer.Option(
        False,
        "--route-to-review/--no-route-to-review",
        help="Enqueue mismatches into the review queue",
    ),
    record: bool = typer.Option(
        False,
        "--record",
        help="Record a versioned run (extraction + Q&A faithfulness) for the dashboard",
    ),
    version: Optional[str] = typer.Option(
        None,
        help="Version tag for the recorded run, e.g. v6-my-change (required with --record)",
    ),
    label: str = typer.Option(
        "",
        help="Human-readable note describing what changed in this run",
    ),
    qa_cases: str = typer.Option(
        str(_DEFAULT_QA),
        help="Path to a JSON file of Q&A faithfulness cases (used with --record)",
    ),
):
    """Score LLM extractions against XBRL ground truth.

    By default reads a curated case file and prints a table; use --bootstrap to
    generate cases from whatever facts are already in the database. Pass --record
    --version vN to run both eval suites and save a versioned run artifact that the
    frontend Evals dashboard plots over time.
    """
    if record and not version:
        typer.echo("✗ --record requires --version (e.g. --version v6-my-change)", err=True)
        raise typer.Exit(1)
    asyncio.run(
        _eval_impl(
            cases, bootstrap, ticker, tolerance, route_to_review,
            record, version, label, qa_cases,
        )
    )


async def _eval_impl(
    cases: str,
    bootstrap: bool,
    ticker: Optional[str],
    tolerance: Optional[float],
    route_to_review: bool,
    record: bool = False,
    version: Optional[str] = None,
    label: str = "",
    qa_cases: str = str(_DEFAULT_QA),
):
    """Implementation of eval command."""
    from agent.eval import bootstrap_from_xbrl, load_cases, run_eval
    from agent.graph.build import _resolve_cik

    await init_db()
    if bootstrap:
        async with async_session_factory() as session:
            ciks = None
            if ticker:
                # Accept either a CIK or a ticker/name; xbrl_facts is keyed by CIK.
                resolved = await _resolve_cik(session, cik=None, company=ticker)
                ciks = [resolved] if resolved else [ticker]
            eval_cases = await bootstrap_from_xbrl(session, ciks=ciks)
        if not eval_cases:
            typer.echo(
                "✗ --bootstrap found no xbrl_facts to build cases from. "
                "Ingest a company first.",
                err=True,
            )
            raise typer.Exit(1)
    else:
        eval_cases = load_cases(cases)

    if record:
        await _record_run_impl(
            eval_cases, version, label, qa_cases, tolerance, route_to_review
        )
        return

    typer.echo(f"Running {len(eval_cases)} eval cases...")
    try:
        llm_provider = VertexProvider()
        async with async_session_factory() as session:
            report = await run_eval(
                session=session,
                llm_provider=llm_provider,
                cases=eval_cases,
                tolerance=tolerance,
                route_to_review=route_to_review,
            )
            if route_to_review:
                await session.commit()

        typer.echo("\n" + report.to_table())
        if route_to_review:
            mismatches = sum(1 for r in report.scored if not r.match)
            typer.echo(f"\nRouted {mismatches} mismatch(es) to the review queue.")
    except Exception as e:
        typer.echo(f"✗ Eval failed: {e}", err=True)
        raise typer.Exit(1)


async def _record_run_impl(
    eval_cases,
    version: Optional[str],
    label: str,
    qa_cases: str,
    tolerance: Optional[float],
    route_to_review: bool,
):
    """Run both eval suites under one version tag and persist the artifact."""
    from agent.eval.runner import load_qa_cases, run_versioned_eval

    # eval_cmd already enforces this; narrow the type for the call below.
    assert version is not None, "version is required to record a run"
    qa = load_qa_cases(qa_cases)
    typer.echo(
        f"Recording run '{version}': {len(eval_cases)} extraction case(s) + "
        f"{len(qa)} Q&A case(s)..."
    )
    try:
        llm_provider = VertexProvider()
        async with async_session_factory() as session:
            record = await run_versioned_eval(
                session=session,
                llm_provider=llm_provider,
                version=version,
                label=label,
                extraction_cases=eval_cases,
                qa_cases=qa,
                tolerance=tolerance,
                route_to_review=route_to_review,
            )
            if route_to_review:
                await session.commit()
    except Exception as e:
        typer.echo(f"✗ Recording run failed: {e}", err=True)
        raise typer.Exit(1)

    ext, faith = record.extraction, record.qa_faithfulness
    typer.echo(
        f"\n✓ Saved run {record.run_id}\n"
        f"  extraction : exact {ext.exact_rate:.0%}  within-tol {ext.tolerance_rate:.0%}"
        f"  ({ext.scored}/{ext.total} scored)\n"
        f"  faithfulness: {faith.faithfulness:.2f}  relevance {faith.relevance:.2f}"
        f"  supported {faith.supported_rate:.0%}  ({faith.scored}/{faith.total} scored)\n"
        f"  → open the Evals tab to see it plotted."
    )


@review_app.command("list")
def review_list(
    status: str = typer.Option("pending", help="Filter by status"),
    limit: int = typer.Option(50, help="Max items to show"),
):
    """List review-queue items."""
    asyncio.run(_review_list_impl(status, limit))


async def _review_list_impl(status: str, limit: int):
    from agent.memory import ReviewQueueStore

    await init_db()
    async with async_session_factory() as session:
        items = await ReviewQueueStore.list_pending(session, status=status, limit=limit)

    if not items:
        typer.echo(f"No '{status}' review items.")
        return

    typer.echo(f"{'id':>4}  {'metric':<24} {'value':>16}  {'conf':>5}  {'reason':<16}")
    typer.echo("-" * 74)
    for it in items:
        conf = f"{it.confidence_score:.2f}" if it.confidence_score is not None else "-"
        typer.echo(
            f"{it.id:>4}  {(it.metric or '')[:24]:<24} "
            f"{(it.extracted_value or '')[:16]:>16}  {conf:>5}  {it.failure_reason:<16}"
        )


@review_app.command("approve")
def review_approve(
    item_id: int = typer.Argument(..., help="Review-queue item id"),
    value: Optional[str] = typer.Option(None, help="Corrected value (default: extracted)"),
    fiscal_period: str = typer.Option("", help="Fiscal period to record"),
    unit: Optional[str] = typer.Option(None, help="Unit to record"),
    by: str = typer.Option("cli-user", help="Reviewer name"),
    comment: Optional[str] = typer.Option(None, help="Reviewer note"),
):
    """Approve an item and promote it into verified_facts."""
    asyncio.run(_review_approve_impl(item_id, value, fiscal_period, unit, by, comment))


async def _review_approve_impl(item_id, value, fiscal_period, unit, by, comment):
    from agent.memory import ReviewQueueStore

    await init_db()
    async with async_session_factory() as session:
        item, verified = await ReviewQueueStore.approve(
            session, item_id=item_id, reviewed_by=by,
            approved_value=value, comment=comment,
            fiscal_period=fiscal_period, unit=unit,
        )
        if item is None or verified is None:
            typer.echo(f"✗ No review item with id {item_id}", err=True)
            raise typer.Exit(1)
        await session.commit()

    typer.echo(
        f"✓ Approved item {item_id} -> verified fact: "
        f"{verified.metric} = {verified.value} ({verified.fiscal_period})"
    )


@review_app.command("reject")
def review_reject(
    item_id: int = typer.Argument(..., help="Review-queue item id"),
    by: str = typer.Option("cli-user", help="Reviewer name"),
    comment: Optional[str] = typer.Option(None, help="Reviewer note"),
):
    """Reject an item (closes it, no verified fact created)."""
    asyncio.run(_review_reject_impl(item_id, by, comment))


async def _review_reject_impl(item_id, by, comment):
    from agent.memory import ReviewQueueStore

    await init_db()
    async with async_session_factory() as session:
        item = await ReviewQueueStore.reject(session, item_id=item_id, reviewed_by=by, comment=comment)
        if item is None:
            typer.echo(f"✗ No review item with id {item_id}", err=True)
            raise typer.Exit(1)
        await session.commit()

    typer.echo(f"✓ Rejected item {item_id}")


@app.command("eval-gate")
def eval_gate(
    run_id: Optional[str] = typer.Option(
        None, help="Run to check (default: the newest recorded run)"
    ),
    min_extraction: float = typer.Option(
        ..., help="Floor for extraction within-tolerance rate (0..1)"
    ),
    min_faithfulness: float = typer.Option(
        ..., help="Floor for mean Q&A judge faithfulness (0..1)"
    ),
):
    """Fail (exit 1) if a recorded eval run scores below the floors. Used by CI."""
    from agent.eval.gate import check_gate
    from agent.eval.store import get_run, list_runs

    if run_id:
        record = get_run(run_id)
    else:
        runs = list_runs()
        record = runs[-1] if runs else None
    if record is None:
        typer.echo(f"✗ No eval run found{f' with id {run_id}' if run_id else ''}", err=True)
        raise typer.Exit(1)

    result = check_gate(record, min_extraction, min_faithfulness)
    ext, qa = record.extraction, record.qa_faithfulness
    typer.echo(
        f"Run {record.run_id}: extraction {ext.tolerance_rate:.2f} "
        f"(floor {min_extraction:.2f}), faithfulness {qa.faithfulness:.2f} "
        f"(floor {min_faithfulness:.2f})"
    )
    if not result.passed:
        for failure in result.failures:
            typer.echo(f"✗ {failure}", err=True)
        raise typer.Exit(1)
    typer.echo("✓ Eval gate passed")


@app.command()
def init():
    """Initialize the database."""
    asyncio.run(_init_impl())


async def _init_impl():
    """Implementation of init command."""
    typer.echo("Initializing database...")
    try:
        await init_db()
        typer.echo("✓ Database initialized")
    except Exception as e:
        typer.echo(f"✗ Failed to initialize database: {e}", err=True)
        raise typer.Exit(1)


if __name__ == "__main__":
    app()
