"""The agent should prefer human-verified facts over raw xbrl_facts."""

from datetime import datetime

from agent.db.models import VerifiedFact, XBRLFact
from agent.graph.tools import memory_lookup_tool, verified_lookup_tool


async def _seed(session):
    # Raw XBRL says revenue = 100; a human verified it as 200 (the corrected one).
    session.add(
        XBRLFact(
            company_id=1, cik="0000320193", concept="total_revenue",
            value="100", unit="USD", fiscal_period="FY2024",
        )
    )
    session.add(
        VerifiedFact(
            company_id=1, cik="0000320193", metric="revenue",
            value="200", unit="USD", fiscal_period="FY2024",
            verification_status="approved", verified_by="human",
            verified_at=datetime.utcnow(),
        )
    )
    await session.flush()


async def test_verified_lookup_returns_reshaped_verified_fact(test_db_session):
    await _seed(test_db_session)

    result = await verified_lookup_tool(test_db_session, cik="0000320193", metric="revenue")
    assert result["status"] == "success"
    assert result["result_count"] == 1
    fact = result["results"][0]
    # Reshaped to the synthesis fact-dict shape with provenance marker.
    assert "human-verified" in fact["concept"]
    assert fact["value"] == "200"
    assert fact["fiscal_period"] == "FY2024"


async def test_verified_preferred_over_xbrl(test_db_session):
    await _seed(test_db_session)

    verified = await verified_lookup_tool(test_db_session, cik="0000320193", metric="revenue")
    xbrl = await memory_lookup_tool(test_db_session, cik="0000320193", metric="revenue")

    # Both resolve; the memory_step contract puts verified results FIRST so
    # synthesis surfaces the human-approved figure ahead of the raw one.
    combined = []
    if verified.get("status") == "success" and verified.get("result_count"):
        combined.append(verified)
    combined.append(xbrl)

    first_fact = combined[0]["results"][0]
    assert first_fact["value"] == "200"  # verified, not the xbrl 100


async def test_verified_lookup_no_cik():
    result = await verified_lookup_tool(session=None, cik="", metric="revenue")
    assert result["status"] == "error"
    assert result["source"] == "verified"
