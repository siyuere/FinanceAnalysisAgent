"""Extraction schemas with provenance."""

from pydantic import BaseModel, Field


class FinancialMetricExtraction(BaseModel):
    """Base class for financial metric extractions."""

    value: str = Field(..., description="The extracted value as a string")
    unit: str = Field(default="USD", description="Unit of measurement (e.g., USD, millions)")
    fiscal_period: str = Field(..., description="Fiscal period (e.g., FY2023, Q4 2023)")
    source_section: str = Field(..., description="Section of filing where value was found (e.g., Item 8)")
    confidence: float = Field(
        default=0.9,
        ge=0.0,
        le=1.0,
        description="Confidence score (0-1)",
    )


class RevenueExtraction(FinancialMetricExtraction):
    """Revenue/sales figure extraction."""

    metric_name: str = Field(default="Revenue", description="The metric name")


class OperatingIncomeExtraction(FinancialMetricExtraction):
    """Operating income extraction."""

    metric_name: str = Field(default="Operating Income", description="The metric name")


class NetIncomeExtraction(FinancialMetricExtraction):
    """Net income extraction."""

    metric_name: str = Field(default="Net Income", description="The metric name")


class MultipleMetricsExtraction(BaseModel):
    """Multiple financial metrics from a single extraction call."""

    metrics: list[dict] = Field(..., description="List of extracted metrics")
    fiscal_period: str = Field(..., description="Fiscal period for all metrics")
    source_section: str = Field(..., description="Section of filing")


class ToolPlan(BaseModel):
    """Agent's structured tool execution plan."""

    reasoning: str = Field(..., description="Reasoning for the tool choices")
    tools: list[dict] = Field(..., description="List of tools to call with arguments")
