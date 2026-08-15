"""Per-turn context for the chat layer."""

from dataclasses import dataclass, field


@dataclass
class ChatTurnContext:
    """Carries structured tool outputs out-of-band during one chat turn.

    The filings tool can only return a string to the model, but the UI wants
    citations as structured data — the tool stashes them here and the SSE
    endpoint emits them after the answer finishes streaming.
    """

    citations: list[dict] = field(default_factory=list)
    tool_calls_used: int = 0
