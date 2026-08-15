"""Unit tests for the eval numeric normalization + comparison."""

from agent.eval.compare import compare, normalize_number


def test_normalize_plain_and_separators():
    assert normalize_number("383285000000") == 383285000000.0
    assert normalize_number("383,285,000,000") == 383285000000.0
    assert normalize_number(383285) == 383285.0


def test_normalize_currency_and_scale_words():
    assert normalize_number("$383,285 million") == 383285 * 1_000_000
    assert normalize_number("12.3 billion") == 12.3 * 1_000_000_000
    assert normalize_number("5K") == 5_000
    assert normalize_number("1.5B") == 1_500_000_000


def test_normalize_parenthesised_negative():
    assert normalize_number("(1,234)") == -1234.0
    assert normalize_number("(2.5 million)") == -2_500_000.0


def test_normalize_unparseable():
    assert normalize_number("") is None
    assert normalize_number("n/a") is None
    assert normalize_number(None) is None


def test_compare_exact_match():
    match, rel_err = compare("383285000000", 383285000000)
    assert match is True
    assert rel_err == 0.0


def test_compare_within_and_outside_tolerance():
    # 1% off, default tolerance 0.01 -> boundary passes
    match, rel_err = compare(100, 101, tolerance=0.01)
    assert match is True
    assert abs(rel_err - 0.01) < 1e-9

    # 2% off with 1% tolerance -> fails
    match, rel_err = compare(100, 102, tolerance=0.01)
    assert match is False


def test_compare_scaled_forms_equivalent():
    # "$383,285 million" should match the raw XBRL number within tolerance.
    match, _ = compare("383285000000", "$383,285 million", tolerance=0.001)
    assert match is True


def test_compare_unparseable_side():
    match, rel_err = compare("100", "not a number")
    assert match is False
    assert rel_err is None


def test_compare_implicit_unit_scale():
    # A statement headed "in millions" yields figures 10^6 smaller than the
    # absolute-dollar XBRL truth; that's the same figure, not a miss.
    match, rel_err = compare("112010000000.0", "112,010")
    assert match is True
    assert rel_err == 0.0

    # Also within tolerance (not just exact) at the implied scale.
    match, _ = compare("383285000000.0", "383,290")
    assert match is True

    # And the reverse direction (actual larger than expected).
    match, rel_err = compare("112010", "112,010,000,000")
    assert match is True
    assert rel_err == 0.0


def test_compare_scale_retry_does_not_rescue_real_misses():
    # A genuinely different figure stays a miss at every scale.
    match, rel_err = compare("133050000000.0", "53,174")
    assert match is False
    assert rel_err is not None and rel_err > 0.5


def test_best_fact_prefers_canonical_concept():
    from agent.eval.harness import _best_fact

    facts = [
        {"concept": "deferred_revenue", "value": "1", "fiscal_period": "FY2025"},
        {"concept": "total_cost_of_revenue", "value": "2", "fiscal_period": "FY2025"},
        {"concept": "total_revenue", "value": "3", "fiscal_period": "FY2025"},
        # Older period must never win, even with a perfect concept.
        {"concept": "total_revenue", "value": "4", "fiscal_period": "FY2024"},
    ]
    assert _best_fact("revenue", facts)["value"] == "3"

    facts_ni = [
        {"concept": "noncash_adjustments_to_net_income", "value": "1", "fiscal_period": "FY2025"},
        {"concept": "net_income", "value": "2", "fiscal_period": "FY2025"},
        {"concept": "net_income_continuing", "value": "3", "fiscal_period": "FY2025"},
    ]
    assert _best_fact("net income", facts_ni)["value"] == "2"
