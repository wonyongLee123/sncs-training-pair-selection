"""Addition extension. Compare a learned association with the sum of three operands under order changes."""
from __future__ import annotations

from typing import Any

import numpy as np

from ..manifest import sha256_json, sha256_text
from .base import register_task

TAILS = [7, 13, 21, 29, 34, 42, 58, 66, 71, 89]


@register_task
class AdditionTask:
    task_id = "addition"

    def build_vocabulary(self, seed: int) -> dict[str, Any]:
        rng = np.random.default_rng(seed)
        mem = {str(z): int(rng.integers(100, 999)) for z in TAILS}
        return {"task_id": self.task_id, "tails": TAILS, "memorized_result": mem, "digits": [1, 2, 3]}

    def enumerate_families(self, vocab: dict, fact_range: tuple[int, int]) -> list[dict]:
        fams = []
        for dx in vocab["digits"]:
            for dy in vocab["digits"]:
                for z in vocab["tails"]:
                    st = {"digits_x": dx, "digits_y": dy, "tail": z}
                    fams.append({"family_id": "f_" + sha256_json({"task": self.task_id, **st})[:12],
                                 "structure": st, "presence_applicable": False})
        return fams

    @staticmethod
    def _parse(facts: list[str], query: str) -> int:
        return int(facts[0]) + int(facts[1]) + int(query.split("+")[1].strip())

    def oracle(self, facts: list[str], query: str, vocab: dict) -> str:
        return str(self._parse(facts, query))

    def generate_origin(self, family: dict, vocab: dict, rng: np.random.Generator, split: str,
                        presence_pairs: bool, min_order_diff_fraction: float, generator_version: str,
                        data_seed: int) -> tuple[list[dict], dict]:
        st = family["structure"]
        discards: dict[str, int] = {}
        for _ in range(1000):
            lo = lambda d: 10 ** (d - 1) if d > 1 else 1  # noqa: E731
            x = int(rng.integers(lo(st["digits_x"]), 10 ** st["digits_x"]))
            y = int(rng.integers(lo(st["digits_y"]), 10 ** st["digits_y"]))
            if x == y:  # Swapping identical strings cannot produce an order pair.
                discards["x_equals_y"] = discards.get("x_equals_y", 0) + 1
                continue
            z = st["tail"]
            g = str(x + y + z)
            m = str(vocab["memorized_result"][str(z)])
            if g == m:
                discards["m_equals_g"] = discards.get("m_equals_g", 0) + 1
                continue
            facts = [str(x), str(y)]
            query = f"+ {z}"
            pair_id = "p_" + sha256_json({"task": self.task_id, "facts": sorted(facts), "z": z})[:16]
            rows = []
            for vid, perm in ((0, [0, 1]), (1, [1, 0])):
                a, b = facts[perm[0]], facts[perm[1]]
                prompt = f"{a} + {b} + {z} = ?\nAnswer:"
                rows.append({
                    "schema_version": "1.0", "task_id": self.task_id, "pair_id": pair_id, "group_id": None,
                    "semantic_family_id": family["family_id"], "variant_id": vid, "split": split, "prompt": prompt,
                    "prompt_sha256": sha256_text(prompt), "facts": facts, "fact_order": perm, "query": query,
                    "target_name": f"tail_{z}", "memorized_answer": m, "context_answer": g, "num_facts": 2,
                    "template_id": "addition_v1", "generator_version": generator_version, "origin_id": pair_id,
                    "presence_condition": "not_applicable", "order_positions_changed": 2,
                    "row_uid": f"{pair_id}_v{vid}", "structure": st, "roles": {},
                })
            return rows, discards
        raise RuntimeError(f'Addition family generation failed: {discards}')

    def lm_training_text(self, row: dict, target: str) -> tuple[str, str]:
        return row["prompt"], " " + target

    def surface_features(self, row: dict, vocab: dict, level: str) -> dict[str, Any]:
        x, y = (int(row["facts"][i]) for i in row["fact_order"])
        z = row["structure"]["tail"]
        f: dict[str, Any] = {"num:first": x, "num:second": y, "num:first_digits": len(str(x)),
                             "num:second_digits": len(str(y)), "cat:tail": str(z),
                             "num:sum": int(row["context_answer"])}
        if level in ("prompt_plus_mapping", "generator_info"):
            f["num:mem_result"] = int(row["memorized_answer"])
        if level == "generator_info":
            f["cat:family"] = row["semantic_family_id"]
            f["cat:variant_id"] = str(row["variant_id"])
        return f

    @staticmethod
    def normalized_text_key(row: dict, vocab: dict) -> str:
        return sha256_json(row["structure"])[:12]

    @staticmethod
    def relation_graph_key(row: dict) -> str:
        return sha256_json(row["structure"])[:12]
