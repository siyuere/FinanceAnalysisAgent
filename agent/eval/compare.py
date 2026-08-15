"""Numeric normalization and tolerance comparison for eval.

Financial figures show up in wildly different string forms — ``"$383,285
million"``, ``"383285000000"``, ``"(1,234)"`` for negatives, ``"12.3B"`` — while
the XBRL ground truth is a plain number string. This module reduces both sides
to a float and compares them within a relative tolerance.
"""

import re
from typing import Optional

# Multiplicative scale words / suffixes. Order doesn't matter; we match the
# longest applicable token.
_SCALES = {
    "thousand": 1_000,
    "thousands": 1_000,
    "k": 1_000,
    "million": 1_000_000,
    "millions": 1_000_000,
    "mm": 1_000_000,
    "m": 1_000_000,
    "billion": 1_000_000_000,
    "billions": 1_000_000_000,
    "bn": 1_000_000_000,
    "b": 1_000_000_000,
    "trillion": 1_000_000_000_000,
    "trillions": 1_000_000_000_000,
    "t": 1_000_000_000_000,
}

_NUM_RE = re.compile(r"-?\d[\d,]*\.?\d*")


def normalize_number(raw) -> Optional[float]:
    """Parse a messy financial value string into a float.

    Handles currency symbols, thousands separators, parenthesised negatives, and
    magnitude words/suffixes (thousand/million/billion/K/M/B). Returns ``None``
    when no number can be found.
    """
    if raw is None:
        return None
    if isinstance(raw, (int, float)):
        return float(raw)

    text = str(raw).strip().lower()
    if not text:
        return None

    # Parenthesised values denote negatives in accounting notation.
    negative = False
    if text.startswith("(") and text.endswith(")"):
        negative = True
        text = text[1:-1]

    # Strip currency symbols and common noise, keep digits/.,-() and letters
    # (letters carry scale words).
    text = text.replace("$", "").replace("usd", "").replace("%", "").strip()

    match = _NUM_RE.search(text)
    if not match:
        return None

    number_str = match.group(0).replace(",", "")
    try:
        value = float(number_str)
    except ValueError:
        return None

    # Apply a scale word/suffix if one appears after the number.
    tail = text[match.end():].strip()
    # Take the first alphabetic token of the tail as the potential scale.
    scale_token = re.split(r"[^a-z]+", tail, maxsplit=1)[0] if tail else ""
    if scale_token in _SCALES:
        value *= _SCALES[scale_token]

    if negative:
        value = -value

    return value


# Unit-scale factors filings commonly omit: statements headed "in thousands"/
# "in millions"/"in billions" yield figures 10^3/10^6/10^9 smaller than the
# absolute-dollar XBRL ground truth.
_SCALE_FACTORS = (1e3, 1e6, 1e9)


def compare(expected, actual, tolerance: float = 0.01) -> tuple[bool, Optional[float]]:
    """Compare two financial values within a relative tolerance, scale-aware.

    An extraction that reads "112,010" off a statement headed "in millions" is
    correct even though XBRL stores 112010000000. When the direct comparison
    fails, the actual value is retried at ×/÷ 10^3, 10^6, and 10^9; a match at
    any scale counts (and its relative error is reported), on the premise that
    a value agreeing to within tolerance at a power-of-a-thousand shift is the
    same figure with an implicit unit header, not a coincidence.

    Args:
        expected: Ground-truth value (any form ``normalize_number`` accepts)
        actual: Value under test
        tolerance: Allowed relative error (0.01 = 1%). Exact-match short-circuits.

    Returns:
        ``(match, rel_err)``. ``rel_err`` is the relative error (after scale
        correction when one applied), or ``None`` when either side can't be
        parsed (in which case ``match`` is ``False``).
    """
    exp = normalize_number(expected)
    act = normalize_number(actual)

    if exp is None or act is None:
        return False, None

    if exp == act:
        return True, 0.0

    denom = abs(exp) if exp != 0 else 1.0
    rel_err = abs(exp - act) / denom
    if rel_err <= tolerance:
        return True, rel_err

    # Retry at implicit unit scales (both directions).
    if act != 0:
        for factor in _SCALE_FACTORS:
            for scaled in (act * factor, act / factor):
                scaled_err = abs(exp - scaled) / denom
                if scaled_err <= tolerance:
                    return True, scaled_err

    return False, rel_err
