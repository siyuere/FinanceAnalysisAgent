"""Tests for compute/calculator functions."""

import pytest

from agent.compute.calculator import safe_divide, calculate_growth_rate, calculate_ratio, calculate_margin


def test_safe_divide_normal():
    """Test normal division."""
    result = safe_divide(100, 10)
    assert result == 10.0


def test_safe_divide_by_zero():
    """Test division by zero returns None."""
    result = safe_divide(100, 0)
    assert result is None


def test_safe_divide_strings():
    """Test division with string inputs."""
    result = safe_divide("100", "10")
    assert result == 10.0


def test_safe_divide_invalid():
    """Test division with invalid input."""
    result = safe_divide("abc", 10)
    assert result is None


def test_calculate_growth_rate():
    """Test growth rate calculation."""
    # 100 to 150 is 50% growth
    result = calculate_growth_rate(150, 100)
    assert result == pytest.approx(0.5, abs=0.01)


def test_calculate_growth_rate_negative():
    """Test negative growth rate."""
    # 100 to 50 is -50% growth
    result = calculate_growth_rate(50, 100)
    assert result == pytest.approx(-0.5, abs=0.01)


def test_calculate_growth_rate_zero_previous():
    """Test growth from zero."""
    result = calculate_growth_rate(100, 0)
    assert result is None


def test_calculate_ratio():
    """Test ratio calculation."""
    result = calculate_ratio(100, 50)
    assert result == 2.0


def test_calculate_ratio_decimal_places():
    """Test ratio with decimal places."""
    result = calculate_ratio(1, 3, decimal_places=2)
    assert result == pytest.approx(0.33, abs=0.01)


def test_calculate_margin():
    """Test margin calculation."""
    # (100 - 30) / 100 = 0.7 or 70%
    result = calculate_margin(100, 30)
    assert result == pytest.approx(0.7, abs=0.01)


def test_calculate_margin_zero_revenue():
    """Test margin with zero revenue."""
    result = calculate_margin(0, 30)
    assert result is None
