"""Join prompts, labels and activations one-to-one by row_uid. Reject missing rows, duplicates or checkpoint mismatches before constructing pairs."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import Config
from .data.splits import load_prompts
from .labels import MG_ONLY, pair_type
from .manifest import MemprobeError, read_jsonl
from .paths import LMPaths


@dataclass
class SplitData:
    split: str
    rows: pd.DataFrame      # Inputs ordered by row_uid
    X: np.ndarray | None    # Float64 activations in row order
    pairs: pd.DataFrame     # Pairs with pair_id, group_id, pair_type, label0, label1, ...


PROMPT_COLS = ["row_uid", "pair_id", "group_id", "origin_id", "variant_id", "presence_condition",
               "semantic_family_id", "num_facts", "target_name", "memorized_answer", "context_answer",
               "prompt_sha256"]


def load_split(cfg: Config, lp: LMPaths, split: str, layer: str | None = None, with_activations: bool = True,
               _allow_test: bool = False) -> SplitData:
    if split == "probe_test" and not _allow_test:
        raise MemprobeError('Access probe_test only during evaluate (sealed under SRS §8.2).')
    prompts = pd.DataFrame(load_prompts(cfg, split))[PROMPT_COLS]
    lab_path = lp.labels(split)
    if not lab_path.exists():
        raise MemprobeError(f'No labels at {lab_path}. Run collect --split {split} first.')
    labels = pd.DataFrame(read_jsonl(lab_path))[["row_uid", "behavior_label", "o_reason", "checkpoint_hash",
                                                 "prompt_sha256", "lm_seed"]]
    if labels["row_uid"].duplicated().any():
        raise MemprobeError(f'{split}: duplicate label row_uid')
    if labels["checkpoint_hash"].nunique() != 1:
        raise MemprobeError(f'{split}: labels span multiple checkpoints')
    df = prompts.merge(labels, on="row_uid", how="inner", validate="one_to_one",
                       suffixes=("_prompt", "_label"))
    if len(df) != len(prompts) or len(df) != len(labels):
        raise MemprobeError(f'{split}: prompt ({len(prompts)}) and label ({len(labels)}) join mismatch {len(df)}')
    if (df["prompt_sha256_prompt"] != df["prompt_sha256_label"]).any():
        raise MemprobeError(f'{split}: current prompt and collected label input hashes differ')
    df = df.drop(columns="prompt_sha256_label").rename(columns={"prompt_sha256_prompt": "prompt_sha256"})
    X = None
    if with_activations:
        from .lm.collect import load_activations
        tag = layer or main_layer_tag(lp, split)
        idx, Xall = load_activations(lp, split, tag)
        if idx["row_uid"].duplicated().any():
            raise MemprobeError(f'{split}: duplicate activation index')
        if set(idx["checkpoint_hash"]) != set(df["checkpoint_hash"]):
            raise MemprobeError(f'{split}: activation and label checkpoints differ (TEST-08)')
        pos = pd.Series(np.arange(len(idx)), index=idx["row_uid"])
        missing = set(df["row_uid"]) - set(pos.index)
        if missing or len(pos) != len(df):
            raise MemprobeError(f'{split}: missing or extra activations {len(missing)}')
        merged_hash = df.merge(idx[["row_uid", "prompt_sha256"]], on="row_uid", validate="one_to_one",
                               suffixes=("", "_act"))
        if (merged_hash["prompt_sha256"] != merged_hash["prompt_sha256_act"]).any():
            raise MemprobeError(f'{split}: input hash mismatch')
        df = df.sort_values("row_uid").reset_index(drop=True)
        X = Xall[pos.loc[df["row_uid"]].to_numpy()]
    else:
        df = df.sort_values("row_uid").reset_index(drop=True)
    return SplitData(split, df, X, build_pairs(df))


def main_layer_tag(lp: LMPaths, split: str) -> str:
    base = lp.act_dir(split, "x").parent
    tags = []
    for d in sorted(base.iterdir()) if base.exists() else []:
        m = d / "manifest.json"
        if m.exists():
            import json
            if json.loads(m.read_text(encoding="utf-8")).get("role") == "main":
                tags.append(d.name)
    if len(tags) != 1:
        raise MemprobeError(f'Primary activation layer missing: {base} ({tags})')
    return tags[0]


def build_pairs(df: pd.DataFrame) -> pd.DataFrame:
    v0 = df[df["variant_id"] == 0].set_index("pair_id")
    v1 = df[df["variant_id"] == 1].set_index("pair_id")
    if set(v0.index) != set(v1.index):
        raise MemprobeError('Require both variants 0 and 1 in each pair')
    p = pd.DataFrame({"pair_id": v0.index})
    p["group_id"] = v0.loc[p["pair_id"], "group_id"].to_numpy()
    p["origin_id"] = v0.loc[p["pair_id"], "origin_id"].to_numpy()
    p["presence_condition"] = v0.loc[p["pair_id"], "presence_condition"].to_numpy()
    p["label0"] = v0.loc[p["pair_id"], "behavior_label"].to_numpy()
    p["label1"] = v1.loc[p["pair_id"], "behavior_label"].to_numpy()
    p["row_uid0"] = v0.loc[p["pair_id"], "row_uid"].to_numpy()
    p["row_uid1"] = v1.loc[p["pair_id"], "row_uid"].to_numpy()
    p["pair_type"] = [pair_type(a, b) for a, b in zip(p["label0"], p["label1"])]
    p["mg_only"] = p["pair_type"].isin(MG_ONLY)
    return p.sort_values("pair_id").reset_index(drop=True)


def pair_type_counts(pairs: pd.DataFrame) -> dict:
    return {k: int(v) for k, v in pairs["pair_type"].value_counts().sort_index().items()}
