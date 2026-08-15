"""Deterministic calculators for financial metrics."""

from decimal import Decimal, InvalidOperation


def safe_divide(numerator: float | int | str, denominator: float | int | str) -> float | None:
    """Safely divide two numbers, returning None if denominator is zero.

    Args:
        numerator: The dividend
        denominator: The divisor

    Returns:
        The result of division, or None if denominator is 0 or invalid
    """
    try:
        num = Decimal(str(numerator))
        denom = Decimal(str(denominator))

        if denom == 0:
            return None

        return float(num / denom)
    except (InvalidOperation, ValueError, TypeError):
        return None


def calculate_growth_rate(
    current_value: float | int | str,
    previous_value: float | int | str,
) -> float | None:
    """Calculate year-over-year growth rate.

    Args:
        current_value: Current period value
        previous_value: Previous period value

    Returns:
        Growth rate as decimal (e.g., 0.15 for 15%), or None if invalid
    """
    try:
        curr = Decimal(str(current_value))
        prev = Decimal(str(previous_value))

        if prev == 0:
            return None

        growth = (curr - prev) / prev
        return float(growth)
    except (InvalidOperation, ValueError, TypeError):
        return None


def calculate_ratio(
    metric_a: float | int | str,
    metric_b: float | int | str,
    decimal_places: int = 2,
) -> float | None:
    """Calculate a ratio between two metrics.

    Args:
        metric_a: First metric
        metric_b: Second metric (denominator)
        decimal_places: Decimal places to round to

    Returns:
        The ratio, rounded, or None if invalid
    """
    result = safe_divide(metric_a, metric_b)
    if result is None:
        return None
    return round(result, decimal_places)


def calculate_margin(revenue: float | int | str, expense: float | int | str) -> float | None:
    """Calculate a margin as (revenue - expense) / revenue.

    Args:
        revenue: Revenue figure
        expense: Expense figure

    Returns:
        Margin as decimal (e.g., 0.25 for 25%), or None if invalid
    """
    try:
        rev = Decimal(str(revenue))
        exp = Decimal(str(expense))

        if rev == 0:
            return None

        margin = (rev - exp) / rev
        return float(margin)
    except (InvalidOperation, ValueError, TypeError):
        return None
