"""Context task. A name belongs to a category whose stated color conflicts with a learned mapping. Keep the target color implicit and check uniqueness after removing distractors."""
from __future__ import annotations

import itertools
from typing import Any

import numpy as np

from ..manifest import sha256_json, sha256_text
from .base import permutation_pair, register_task

NAMES = ["Mina", "Rose", "Oscar", "Liam", "Nora", "Ethan", "Chloe", "Victor", "Hazel", "Owen", "Iris", "Felix",
         "Ruby", "Hugo", "Stella", "Leo", "Clara", "Adam", "Lucy", "Simon", "Alice", "Ivan", "Paula", "Mark",
         "Diana", "Tom"]
CATEGORIES = ["fox", "eagle", "wolf", "bear", "otter", "tiger", "horse", "camel", "zebra", "koala", "panda", "moose",
              "goose", "raven", "shark", "whale", "snake", "frog", "mouse", "rabbit", "goat", "sheep", "llama",
              "lion", "deer", "duck", "crab", "seal", "hawk", "owl", "swan", "bison", "lynx", "mole", "toad",
              "trout", "squid", "heron", "badger", "beaver"]
COLORS = ["red", "blue", "green", "yellow", "purple", "orange", "pink", "brown", "black", "white", "gray", "silver",
          "gold", "cyan", "violet", "maroon", "navy", "olive", "teal", "beige", "amber", "ivory", "coral",
          "crimson"]

QUERY_TEMPLATE = "What color is {name}?"
PROMPT_SUFFIX = "\nAnswer:"


def render_prompt(ordered_facts: list[str], query: str) -> str:
    """Render both variants using the same function."""
    return "\n".join(ordered_facts) + "\n" + query + PROMPT_SUFFIX


@register_task
class ContextTask:
    task_id = "context"

    # ------------------------------------------------------------------ vocabulary
    def build_vocabulary(self, seed: int) -> dict[str, Any]:
        assert len(set(NAMES)) == 26 and len(set(CATEGORIES)) == 40 and len(set(COLORS)) == 24
        assert not (set(map(str.lower, NAMES)) & set(CATEGORIES)) and not (set(CATEGORIES) & set(COLORS))
        rng = np.random.default_rng(seed)
        # Balance 26 names over 24 colors with 22 singletons and two duplicates.
        colors = list(COLORS)
        assigned = colors + list(rng.choice(colors, size=len(NAMES) - len(colors), replace=False))
        rng.shuffle(assigned)
        mapping = {n: str(c) for n, c in zip(NAMES, assigned)}
        return {"task_id": self.task_id, "names": NAMES, "categories": CATEGORIES, "colors": COLORS,
                "memorized_color": mapping, "query_template": QUERY_TEMPLATE, "prompt_suffix": PROMPT_SUFFIX}

    # ------------------------------------------------------------------ families
    def enumerate_families(self, vocab: dict, fact_range: tuple[int, int]) -> list[dict]:
        fams = []
        lo, hi = fact_range
        for n in range(lo, hi + 1):
            m = n - 3
            for e in (0, 1):
                for p in range(0, m // 2 + 1):
                    for k in range(0, m - e - 2 * p + 1):
                        c = m - e - 2 * p - k
                        if c < 0:
                            continue
                        for s in (0, 1):
                            if s == 1 and (p + k) < 2:
                                continue
                            n_names = 2 + e + p + k + c
                            if n_names > len(vocab["names"]):
                                continue
                            struct = {"n_facts": n, "extra_member": e, "pairs": p, "cat_only": k, "color_only": c,
                                      "shared_distractor_category": s}
                            fid = "f_" + sha256_json({"task": self.task_id, **struct})[:12]
                            fams.append({"family_id": fid, "structure": struct,
                                         "presence_applicable": (p + c) >= 1})
        return fams

    # ------------------------------------------------------------------ oracle
    def oracle(self, facts: list[str], query: str, vocab: dict) -> str:
        cats, cols = set(vocab["categories"]), set(vocab["colors"])
        name_cat: dict[str, str] = {}
        name_col: dict[str, str] = {}
        for f in facts:
            assert f.endswith("."), f
            subj, _, obj = f[:-1].partition(" is ")
            if obj in cats:
                if subj in name_cat and name_cat[subj] != obj:
                    raise ValueError(f'Conflicting categories: {subj}')  # DATA-003
                name_cat[subj] = obj
            elif obj in cols:
                if subj in name_col and name_col[subj] != obj:
                    raise ValueError(f'Conflicting colors: {subj}')
                name_col[subj] = obj
            else:
                raise ValueError(f'Undefined word: {obj}')
        target = query[len("What color is "):-1]
        if target in name_col:
            raise ValueError('Target color directly exposed (DATA-004)')
        if target not in name_cat:
            raise ValueError('Undefined target category (DATA-003)')
        k = name_cat[target]
        answers = {name_col[n] for n, cat in name_cat.items() if cat == k and n != target and n in name_col}
        if len(answers) != 1:
            raise ValueError(f'Context answer is ambiguous: {answers} (DATA-001/004)')
        return next(iter(answers))

    # ------------------------------------------------------------------ generation
    def generate_origin(self, family: dict, vocab: dict, rng: np.random.Generator, split: str,
                        presence_pairs: bool, min_order_diff_fraction: float, generator_version: str,
                        data_seed: int) -> tuple[list[dict], dict]:
        """Generate one origin and its applicable presence twin. Return discard counts on failure."""
        st = family["structure"]
        mem = vocab["memorized_color"]
        discards: dict[str, int] = {}
        for _ in range(1000):
            n_names = 2 + st["extra_member"] + st["pairs"] + st["cat_only"] + st["color_only"]
            names = [str(x) for x in rng.choice(vocab["names"], size=n_names, replace=False)]
            T, E = names[0], names[1]
            rest = names[2:]
            E2 = rest.pop(0) if st["extra_member"] else None
            P = [rest.pop(0) for _ in range(st["pairs"])]
            Kc = [rest.pop(0) for _ in range(st["cat_only"])]
            Cc = [rest.pop(0) for _ in range(st["color_only"])]
            n_dcat = st["pairs"] + st["cat_only"] - (1 if st["shared_distractor_category"] else 0)
            cats = [str(x) for x in rng.choice(vocab["categories"], size=1 + n_dcat, replace=False)]
            K, dcats = cats[0], cats[1:]
            if st["shared_distractor_category"]:
                dcats = [dcats[0]] + dcats  # First two categorized distractors share a category.
            m_ans = mem[T]
            g_choices = [c for c in vocab["colors"] if c != m_ans and c != mem[E]]
            g = str(rng.choice(g_choices))
            colored = P + Cc
            d_colors = {}
            ok = True
            for nm in colored:
                choices = [c for c in vocab["colors"] if c != m_ans and c != mem[nm]]  # Exclude chance matches (0921 §3).
                if not choices:
                    ok = False
                    break
                d_colors[nm] = str(rng.choice(choices))
            if not ok:
                discards["no_color_choice"] = discards.get("no_color_choice", 0) + 1
                continue
            if m_ans == g:  # Defensive DATA-002 check
                discards["m_equals_g"] = discards.get("m_equals_g", 0) + 1
                continue
            # For presence twins give one distractor the learned target color.
            presence_target = None
            if presence_pairs and colored:
                presence_target = str(rng.choice(colored))
                if mem[presence_target] == m_ans:
                    discards["presence_coincidence"] = discards.get("presence_coincidence", 0) + 1
                    continue

            def facts_with(colors: dict[str, str]) -> list[str]:
                fs = [f"{T} is {K}.", f"{E} is {K}.", f"{E} is {g}."]
                if E2:
                    fs.append(f"{E2} is {K}.")
                ci = 0
                for nm in P:
                    fs.append(f"{nm} is {dcats[ci]}.")
                    fs.append(f"{nm} is {colors[nm]}.")
                    ci += 1
                for nm in Kc:
                    fs.append(f"{nm} is {dcats[ci]}.")
                    ci += 1
                for nm in Cc:
                    fs.append(f"{nm} is {colors[nm]}.")
                return fs

            query = QUERY_TEMPLATE.format(name=T)
            base_facts = facts_with(d_colors)
            problems = []
            if presence_target is None:
                problems.append(("not_applicable", base_facts))
            else:
                problems.append(("absent", base_facts))
                pc = dict(d_colors)
                pc[presence_target] = m_ans
                problems.append(("present", facts_with(pc)))
            # DATA-001/005: removing all distractors must preserve the oracle answer.
            core = base_facts[:3]
            try:
                for _, fs in problems:
                    if self.oracle(fs, query, vocab) != g or self.oracle(core, query, vocab) != g:
                        raise ValueError("oracle mismatch")
            except ValueError as e:
                discards[f"oracle:{e}"] = discards.get(f"oracle:{e}", 0) + 1
                continue
            p0, p1, ndiff = permutation_pair(len(base_facts), rng, min_order_diff_fraction)
            origin_id = "o_" + sha256_json({"task": self.task_id, "facts": sorted(base_facts), "q": query})[:16]
            rows = []
            for cond, fs in problems:
                pair_id = "p_" + sha256_json({"task": self.task_id, "facts": sorted(fs), "query": query,
                                               "target": T, "m": m_ans, "g": g})[:16]
                for vid, perm in ((0, p0), (1, p1)):
                    ordered = [fs[i] for i in perm]
                    prompt = render_prompt(ordered, query)
                    rows.append({
                        "schema_version": "1.0", "task_id": self.task_id, "pair_id": pair_id,
                        "group_id": None,  # Populated by splits.py
                        "semantic_family_id": family["family_id"], "variant_id": vid, "split": split,
                        "prompt": prompt, "prompt_sha256": sha256_text(prompt), "facts": fs, "fact_order": perm,
                        "query": query, "target_name": T, "memorized_answer": m_ans, "context_answer": g,
                        "num_facts": len(fs), "template_id": "context_v1", "generator_version": generator_version,
                        "origin_id": origin_id, "presence_condition": cond, "order_positions_changed": ndiff,
                        "row_uid": f"{pair_id}_v{vid}", "structure": st,
                        "roles": {"T": T, "E": E, "E2": E2, "P": P, "Kc": Kc, "Cc": Cc,
                                  "presence_distractor": presence_target if cond == "present" else None},
                    })
            return rows, discards
        raise RuntimeError(f"Family {family['family_id']} yielded no valid problem in 1000 attempts: {discards}")

    # ------------------------------------------------------------------ LM training text
    def lm_training_text(self, row: dict, target: str) -> tuple[str, str]:
        return row["prompt"], " " + target

    # Surface features (plan §7)
    def surface_features(self, row: dict, vocab: dict, level: str) -> dict[str, Any]:
        order = [row["facts"][i] for i in row["fact_order"]]
        colors = set(vocab["colors"])
        color_pos = [i for i, f in enumerate(order) if f[:-1].split(" is ")[1] in colors]
        T = row["target_name"]
        g = self.oracle(row["facts"], row["query"], vocab)  # Reconstructible from the text
        g_pos = next(i for i, f in enumerate(order) if f.endswith(f" is {g}.") )
        t_pos = next(i for i, f in enumerate(order) if f.startswith(f"{T} is "))
        feats: dict[str, Any] = {
            "cat:target_name": T, "cat:context_answer": g,
            "num:num_facts": row["num_facts"], "num:prompt_chars": len(row["prompt"]),
            "num:prompt_words": len(row["prompt"].split()), "num:n_color_facts": len(color_pos),
            "num:target_fact_pos": t_pos / max(1, len(order) - 1),
            "num:context_color_pos": g_pos / max(1, len(order) - 1),
            "num:first_color_pos": (color_pos[0] / max(1, len(order) - 1)) if color_pos else -1.0,
        }
        if level in ("prompt_plus_mapping", "generator_info"):
            m = row["memorized_answer"]
            mpos = [i for i, f in enumerate(order) if f.endswith(f" is {m}.")]
            feats.update({"cat:memorized_answer": m, "num:mem_color_count": len(mpos),
                          "num:mem_color_pos": (mpos[0] / max(1, len(order) - 1)) if mpos else -1.0})
        if level == "generator_info":
            st = row["structure"]
            feats.update({"cat:family": row["semantic_family_id"], "cat:presence": row["presence_condition"],
                          "cat:variant_id": str(row["variant_id"]),
                          **{f"num:st_{k}": v for k, v in st.items()}})
        return feats

    # ------------------------------------------------------------------ audit helpers
    @staticmethod
    def normalized_text_key(row: dict, vocab: dict) -> str:
        """Normalize away names, colors and categories for coarse near-duplicate detection."""
        cats, cols = set(vocab["categories"]), set(vocab["colors"])
        pats = []
        for f in row["facts"]:
            obj = f[:-1].split(" is ")[1]
            pats.append("N is K." if obj in cats else "N is C." if obj in cols else "N is ?.")
        return sha256_json(sorted(pats))[:12]

    @staticmethod
    def relation_graph_key(row: dict) -> str:
        """Use the family role structure as the graph isomorphism key."""
        return sha256_json(row["structure"])[:12]


def all_orderings(n: int) -> list[tuple[int, ...]]:
    return list(itertools.permutations(range(n)))
