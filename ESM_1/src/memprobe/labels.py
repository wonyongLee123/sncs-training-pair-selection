"""Normalize with NFKC, strip, lowercase and remove one final period. Preserve explanations or multiple answers when matching M/G/O and deriving pair types."""
from __future__ import annotations

import unicodedata
from enum import Enum


class Behavior(str, Enum):
    M = "M"
    G = "G"
    O = "O"  # noqa: E741


PAIR_TYPES = ("MM", "GG", "MG", "GM", "OO", "MO", "OM", "GO", "OG")
TRANSITION = ("MG", "GM")
RETAINED = ("MM", "GG")
MG_ONLY = TRANSITION + RETAINED


def normalize_completion(text: str) -> str:
    s = unicodedata.normalize("NFKC", text).strip().lower()
    if s.endswith("."):
        s = s[:-1]
    return s


def label_completion(raw_completion: str, memorized_answer: str, context_answer: str,
                     stop_reason: str) -> tuple[Behavior, str, str | None]:
    """→ (behavior, normalized, o_reason)."""
    norm = normalize_completion(raw_completion)
    m = normalize_completion(memorized_answer)
    g = normalize_completion(context_answer)
    if stop_reason == "max_new_tokens":
        return Behavior.O, norm, "max_length"
    if norm == "":
        return Behavior.O, norm, "empty"
    if norm == m:
        return Behavior.M, norm, None
    if norm == g:
        return Behavior.G, norm, None
    words = norm.split()
    if m in words and g in words:
        return Behavior.O, norm, "multiple_answers"
    if (m in words or g in words) and len(words) > 1:
        return Behavior.O, norm, "extra_text"
    return Behavior.O, norm, "other_answer"


def pair_type(label0: str, label1: str) -> str:
    """Derive the pair type deterministically from both label rows."""
    pt = f"{label0}{label1}"
    if pt not in PAIR_TYPES:
        raise ValueError(f'Invalid label combination {pt}')
    return pt


def y_binary(label: str) -> int:
    """Encode M as 1 and G as 0. Exclude O from probe training."""
    if label == "M":
        return 1
    if label == "G":
        return 0
    raise ValueError('O is ineligible for probe training')


def y_signed(label: str) -> int:
    return 2 * y_binary(label) - 1
