"""Tiny lexical exhibit. This is a teaching fixture, not a trained encoder."""

import re

from . import ConformalGuard, Evidence

SOURCES = (
    ("Day ticket price", "A day ticket costs 30,000 VND."),
    ("Monthly pass price", "A monthly pass costs 200,000 VND."),
    ("Station opening hours", "The station opens at 05:00 and closes at 23:00."),
)
EXAMPLES = (
    "Day ticket price?",
    "Station opening hours?",
    "Student discount on monthly pass?",
    "Weekend ferry timetable?",
)
WORDS = sorted({word for key, _ in SOURCES for word in key.lower().split()})


def embed(text):
    terms = set(re.findall(r"\w+", text.casefold())) - {
        "a",
        "an",
        "the",
        "what",
        "is",
        "of",
        "on",
        "for",
    }
    return [float(w in terms) for w in WORDS] + [len(terms.difference(WORDS)) ** 0.5]


SPACE = Evidence([embed(key) for key, _ in SOURCES])
# Independent example conditions. Count ties conservatively.
POLICY = ConformalGuard(
    [
        SPACE.score(embed(f"{key} {condition}"))
        for key, _ in SOURCES
        for condition in (
            "youth",
            "holiday",
            "transfer",
            "first class",
            "refund",
            "charter",
            "airport",
            "business",
        )
    ]
)


def inspect_question(text):
    if not isinstance(text, str) or not text.strip() or len(text) > 512:
        raise ValueError("Enter 1 to 512 characters.")
    x = embed(text)
    if not any(x):
        raise ValueError("Include a search term.")
    d = POLICY.check(SPACE, x)
    return d, (
        "No matching source. Ask for more evidence." if d.abstain else SOURCES[d.source][1]
    )
