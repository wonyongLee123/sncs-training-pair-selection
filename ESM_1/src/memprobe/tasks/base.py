"""Define task interfaces for vocabulary creation, family construction, problem generation, rendering and oracle checks."""
from __future__ import annotations

from typing import Any, Protocol

import numpy as np

PROMPT_REQUIRED_FIELDS = (
    "schema_version", "task_id", "pair_id", "group_id", "semantic_family_id", "variant_id", "split", "prompt",
    "prompt_sha256", "facts", "fact_order", "query", "target_name", "memorized_answer", "context_answer",
    "num_facts", "template_id", "generator_version",
)
# Fields added under the 0921 plan
PROMPT_EXTRA_FIELDS = ("origin_id", "presence_condition", "order_positions_changed", "row_uid", "structure")

PRESENCE_CONDITIONS = ("absent", "present", "not_applicable")


class Task(Protocol):
    task_id: str

    def build_vocabulary(self, seed: int) -> dict[str, Any]: ...

    def enumerate_families(self, vocab: dict, fact_range: tuple[int, int]) -> list[dict]: ...

    def generate_origin(self, family: dict, vocab: dict, rng: np.random.Generator, split: str,
                        presence_pairs: bool, min_order_diff_fraction: float,
                        generator_version: str, data_seed: int) -> tuple[list[dict], dict]: ...

    def oracle(self, facts: list[str], query: str, vocab: dict) -> str: ...

    def surface_features(self, row: dict, vocab: dict, level: str) -> dict[str, Any]: ...

    def lm_training_text(self, row: dict, target: str) -> tuple[str, str]: ...


_TASKS: dict[str, Any] = {}


def register_task(cls):
    _TASKS[cls.task_id] = cls
    return cls


def get_task(task_id: str) -> Task:
    if not _TASKS:
        from . import addition, context  # noqa: F401
    if task_id not in _TASKS:
        raise KeyError(f'Unknown task {task_id}. Registered: {sorted(_TASKS)}')
    return _TASKS[task_id]()


def permutation_pair(n: int, rng: np.random.Generator, min_diff_fraction: float,
                     max_tries: int = 10000) -> tuple[list[int], list[int], int]:
    """Before observing outputs, choose two orders differing in at least ceil(min_diff_fraction * n) positions."""
    need = int(np.ceil(min_diff_fraction * n))
    for _ in range(max_tries):
        p0 = rng.permutation(n).tolist()
        p1 = rng.permutation(n).tolist()
        diff = sum(1 for i in range(n) if p0[i] != p1[i])
        if diff >= max(need, 1):
            return p0, p1, diff
    raise RuntimeError(f'For n={n}, failed to change at least {need} positions')
