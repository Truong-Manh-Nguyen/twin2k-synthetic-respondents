"""Versioned prompt templates. Any change to text must bump PROMPT_VERSION (checkpoint key)."""
from __future__ import annotations

import json

PROMPT_VERSION = "pv1"

PROFILE_SYSTEM = (
    "You create realistic, varied profiles of adults living in the United States. "
    "You answer only with a single JSON object."
)

PROFILE_USER = """Below are short profiles of {n} real survey respondents. They contain demographics only.

{examples}

Write the profile of ONE new person who could plausibly belong to the same population as these respondents.
The new person must be a different individual: do not copy any listed profile.
Return only a JSON object with exactly these keys, choosing each value from the allowed list:
{schema}"""

DECISION_SYSTEM = (
    "You are taking part in a consumer survey as the person described below. "
    "Answer as that person would in a real grocery store."
)

# Survey wording follows the published instrument (wave-4 'Product Preferences - Pricing' block).
DECISION_USER = """About you:
{profile}

Please consider the following product category: {category}. Suppose you are in a grocery store, and you see the following product in that category: {name}. The product is priced at: {price}. Would you or would you not purchase this product?

Answer with exactly one word: YES or NO."""

# In B1 (secondary, outcome-aware), the decision model also sees the
# real sample's answers for this product. Record B1 separately from B0.
DECISION_USER_B1_SUFFIX = """

For context: in a small survey of {n} shoppers shown this product at various prices, {k} said they would purchase it."""


def format_examples(profiles: list[dict]) -> str:
    return "\n".join(f"Respondent {i + 1}: {json.dumps(p, ensure_ascii=False)}" for i, p in enumerate(profiles))


def format_schema(options: dict[str, list[str]]) -> str:
    return "\n".join(f'- "{k}": one of {json.dumps(v, ensure_ascii=False)}' for k, v in options.items())


def format_price(cents: int) -> str:
    return "$0 (product is free)" if cents == 0 else f"${cents / 100:.2f}"


def profile_messages(examples: list[dict], options: dict[str, list[str]]) -> list[dict]:
    return [{"role": "system", "content": PROFILE_SYSTEM},
            {"role": "user", "content": PROFILE_USER.format(n=len(examples), examples=format_examples(examples),
                                                            schema=format_schema(options))}]


def decision_messages(profile_text: str, category: str, name: str, price_cents: int,
                      b1: tuple[int, int] | None = None) -> list[dict]:
    u = DECISION_USER.format(profile=profile_text, category=category, name=name, price=format_price(price_cents))
    if b1 is not None:
        u += DECISION_USER_B1_SUFFIX.format(n=b1[0], k=b1[1])
    return [{"role": "system", "content": DECISION_SYSTEM}, {"role": "user", "content": u}]


def parse_decision(text: str) -> float | None:
    t = (text or "").strip().strip(".!\"' ").upper()
    first = t.split()[0] if t.split() else ""
    first = first.strip(".,!:;\"'")
    if first == "YES":
        return 1.0
    if first == "NO":
        return 0.0
    return None


def parse_profile(text: str, options: dict[str, list[str]]) -> tuple[dict | None, str]:
    t = (text or "").strip()
    if "</think>" in t:
        t = t.split("</think>")[-1]
    s, e = t.find("{"), t.rfind("}")
    if s < 0 or e <= s:
        return None, "no_json"
    try:
        obj = json.loads(t[s:e + 1])
    except json.JSONDecodeError:
        return None, "bad_json"
    if set(obj) != set(options):
        return None, "wrong_keys"
    for k, v in obj.items():
        if options[k] and v not in options[k]:
            return None, f"bad_value:{k}"
    return {k: obj[k] for k in options}, "ok"
