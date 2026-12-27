"""Sync text-only adapters. The caller owns retrieval, SDK clients and authorization."""

from collections.abc import Callable, Sequence
from typing import Any

from .. import ConformalGuard, Evidence

Embed = Callable[[str], Sequence[float]]


def _wrap(call: Callable, guard: ConformalGuard, space: Evidence, embed: Embed, *, keyword=False):
    def invoke(text: str, **kwargs: Any):
        if not isinstance(text, str) or not text.strip():
            raise ValueError("expected a nonempty text query")
        decision = guard.check(space, embed(text))
        if decision.abstain:
            return decision
        if keyword:
            return call(input=text, **kwargs)
        return call(text, **kwargs)

    return invoke


def guard_openai(client, guard: ConformalGuard, space: Evidence, embed: Embed):
    """Gate a synchronous OpenAI Responses request before dispatch."""
    return _wrap(client.responses.create, guard, space, embed, keyword=True)


def guard_langchain(runnable, guard: ConformalGuard, space: Evidence, embed: Embed):
    """Gate a synchronous text Runnable.invoke call."""
    return _wrap(runnable.invoke, guard, space, embed)


def guard_llamaindex(engine, guard: ConformalGuard, space: Evidence, embed: Embed):
    """Gate a synchronous text QueryEngine.query call."""
    return _wrap(engine.query, guard, space, embed)
