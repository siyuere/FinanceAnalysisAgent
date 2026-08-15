"""Quick manual test harness for the Vertex LLM provider.

Usage:
    # One-off prompt (plain text completion):
    .venv/bin/python scripts/try_llm.py "Summarize what a 10-K filing is in one sentence."

    # Interactive chat loop (type 'exit' to quit):
    .venv/bin/python scripts/try_llm.py

    # Structured-output demo (validates JSON against a Pydantic schema):
    .venv/bin/python scripts/try_llm.py --structured "Give the ticker and company for Apple Inc."

Options:
    --model NAME    Override the model (default: settings.gemini_synthesis_model)
    --structured    Run the structured-output path instead of plain text
"""

import argparse
import asyncio

from pydantic import BaseModel

from agent.config import settings
from agent.llm.vertex import VertexProvider


class _Company(BaseModel):
    """Demo schema for the --structured path."""

    symbol: str
    company: str


async def _run_plain(provider: VertexProvider, prompt: str, model: str) -> None:
    text = await provider.complete(
        [{"role": "user", "content": prompt}],
        model=model,
    )
    print(f"\n{text}\n")


async def _run_structured(provider: VertexProvider, prompt: str, model: str) -> None:
    result = await provider.complete_structured(
        [{"role": "user", "content": prompt}],
        schema=_Company,
        model=model,
    )
    print(f"\n{result!r}\n")


async def _run_interactive(provider: VertexProvider, model: str) -> None:
    print(f"Interactive LLM chat  (model={model})  — type 'exit' or Ctrl-C to quit\n")
    while True:
        try:
            prompt = input("you > ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not prompt:
            continue
        if prompt.lower() in {"exit", "quit"}:
            break
        try:
            text = await provider.complete([{"role": "user", "content": prompt}], model=model)
            print(f"llm > {text}\n")
        except RuntimeError as e:
            # e.g. 429 RESOURCE_EXHAUSTED — keep the session alive so you can retry.
            print(f"!! {e}\n")


async def main() -> None:
    parser = argparse.ArgumentParser(description="Manually test the Vertex LLM provider.")
    parser.add_argument("prompt", nargs="?", help="Prompt to send. Omit for an interactive loop.")
    parser.add_argument("--model", default=None, help="Model override (default from settings).")
    parser.add_argument("--structured", action="store_true", help="Use the structured-output path.")
    args = parser.parse_args()

    model = args.model or settings.gemini_synthesis_model
    print(f"project={settings.gcp_project_id}  location={settings.gcp_location}  model={model}")

    provider = VertexProvider()

    if args.prompt is None:
        await _run_interactive(provider, model)
    elif args.structured:
        await _run_structured(provider, args.prompt, model)
    else:
        await _run_plain(provider, args.prompt, model)


if __name__ == "__main__":
    asyncio.run(main())
