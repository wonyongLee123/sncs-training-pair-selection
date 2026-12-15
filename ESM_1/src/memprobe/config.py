"""Validate effective configuration, reject unknown keys and enforce required values in confirmatory mode. Preserve separate data, model and run identifiers."""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationInfo, field_validator, model_validator

from .manifest import MemprobeError, sha256_json, short


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


# ----------------------------------------------------------------------------- model
class ExtractionConfig(Strict):
    layer: int | Literal["last"] = "last"
    stage: Literal["block_output_pre_final_norm", "post_final_norm"] = "block_output_pre_final_norm"
    token_policy: Literal["last_nonpad_prompt_token"] = "last_nonpad_prompt_token"
    storage_dtype: Literal["float32"] = "float32"
    batch_size: int = 1
    padding_side: Literal["left", "right"] = "left"
    # Save layer_sweep activations separately from the primary layer.
    extra_layers: list[int] = Field(default_factory=list)
    shard_rows: int = 512


class ModelProfile(Strict):
    id: str
    source: Literal["huggingface", "local_random", "simulated"] = "huggingface"
    revision: str | None = None
    tokenizer_revision: str | None = None
    dtype: Literal["bfloat16", "float16", "float32"] = "bfloat16"
    trust_remote_code: bool = False
    max_sequence_length: int = 256
    architecture: Literal["auto", "gpt_neox", "llama", "gpt2"] = "auto"
    lora_target_modules: list[str] = Field(default_factory=lambda: ["query_key_value"])
    extraction: ExtractionConfig = Field(default_factory=ExtractionConfig)
    # local_random tests use a small randomly initialized GPT-NeoX.
    tiny: dict[str, int] | None = None
    # simulated checks use a synthetic LM with known answers. See lm/simulate.py.
    simulation: dict[str, Any] | None = None

    @field_validator("trust_remote_code")
    @classmethod
    def _no_remote_code(cls, v: bool) -> bool:
        if v:
            raise ValueError('trust_remote_code=true is forbidden (SRS §16.5).')
        return v


class LoraConfig(Strict):
    rank: int = 8
    alpha: int = 16
    dropout: float = 0.05


class TrainingConfig(Strict):
    learning_rate: float = 5e-5
    weight_decay: float = 0.01
    micro_batch_size: int = 1
    gradient_accumulation_steps: int = 16
    gradient_checkpointing: bool = True
    grad_clip_norm: float = 1.0
    warmup_ratio: float = 0.05
    epoch_candidates: list[int] = Field(default_factory=lambda: [1, 3, 5])
    memory_target_ratio_candidates: list[float] = Field(default_factory=lambda: [0.1, 0.3, 0.5])
    answer_only_loss: bool = True
    # Fill after lm_dev selection. Required for the main experiment.
    selected_memory_target_ratio: float | None = None
    selected_epoch: int | None = None
    save_state_every_steps: int = 200
    num_workers: int = 0

    @field_validator("answer_only_loss")
    @classmethod
    def _answer_only(cls, v: bool) -> bool:
        if not v:
            raise ValueError('answer_only_loss must be true (SRS §9.2).')
        return v


class GenerationConfig(Strict):
    do_sample: Literal[False] = False
    num_beams: Literal[1] = 1
    max_new_tokens: int = 16
    batch_size: Literal[1] = 1
    stop_at_newline: bool = True


class SizesConfig(Strict):
    lm_train_prompts: int = 50000
    lm_dev_pairs: int = 2000
    pilot_pairs: int = 2000
    probe_pool_pairs: int = 10000
    probe_tune_pairs: int = 500
    probe_calibration_pairs: int = 500
    probe_test_pairs: int = 2000


class DataConfig(Strict):
    language: Literal["en"] = "en"
    task: Literal["context", "addition"] = "context"
    variants_per_pair: Literal[2] = 2
    fact_count_range: tuple[int, int] = (5, 9)
    group_policy_version: str = "1.0"
    generator_version: str = "1.0"
    presence_pairs: bool = True
    min_order_diff_fraction: float = 0.5
    # Split fractions sum to one. Independent groups determine interval width (plan §6).
    group_fractions: dict[str, float] = Field(default_factory=lambda: {
        "lm_train": 0.30, "lm_dev": 0.08, "pilot": 0.08, "probe_pool": 0.24,
        "probe_tune": 0.08, "probe_calibration": 0.08, "probe_test": 0.14})
    # Target share of inapplicable originals per split. Null uses the overall family fraction.
    not_applicable_fraction: float | None = None
    max_prompt_chars: int = 600
    sizes: SizesConfig = Field(default_factory=SizesConfig)

    @model_validator(mode="after")
    def _check(self) -> "DataConfig":
        lo, hi = self.fact_count_range
        if not (3 <= lo <= hi):
            raise ValueError('Invalid fact_count_range')
        s = sum(self.group_fractions.values())
        if abs(s - 1.0) > 1e-9:
            raise ValueError(f'group_fractions do not sum to 1: {s}')
        return self


class SelectionConfig(Strict):
    n_pairs: int = 256
    conditions: list[Literal["A", "B", "C", "C_0.125", "C_0.25"]] = Field(
        default_factory=lambda: ["A", "B", "C"])
    c_fractions: dict[str, float] = Field(default_factory=lambda: {"transition": 0.5, "MM": 0.25, "GG": 0.25})
    b_policy: Literal["uniform_balanced_subsets"] = "uniform_balanced_subsets"
    allow_presence_twins_in_same_condition: bool = True

    @model_validator(mode="after")
    def _check(self) -> "SelectionConfig":
        if self.n_pairs % 4 != 0:
            raise ValueError('n_pairs must be divisible by 4 (SRS §11)')
        if any(c.startswith("C_") for c in self.conditions) and self.n_pairs % 16 != 0:
            raise ValueError('C_0.125/C_0.25 require n_pairs divisible by 16')
        if len(self.conditions) != len(set(self.conditions)):
            raise ValueError('Duplicate selection.conditions')
        f = self.c_fractions
        if abs(f["MM"] - f["GG"]) > 1e-12 or abs(sum(f.values()) - 1) > 1e-12:
            raise ValueError('C fractions must sum to 1 with MM=GG')
        return self


class ProbeConfig(Strict):
    type: Literal["logistic_l2", "logistic_formula"] = "logistic_l2"
    solver: Literal["lbfgs"] = "lbfgs"
    c_grid: list[float] = Field(default_factory=lambda: [0.01, 0.1, 1.0, 10.0])
    standardize: Literal[True] = True
    scaler_fit_scope: Literal["selected_train_only"] = "selected_train_only"
    fit_intercept: Literal[True] = True
    class_weight: None = None
    max_iter: int = 5000
    retry_max_iter: int = 10000
    tol: float = 1e-6
    dtype: Literal["float64"] = "float64"
    tune_metric: Literal["auroc_m_vs_non_m"] = "auroc_m_vs_non_m"
    tie_tolerance: float = 1e-8


class CalibrationConfig(Strict):
    target_fpr: float = 0.05
    negative_labels: list[Literal["G", "O"]] = Field(default_factory=lambda: ["G", "O"])
    decision_operator: Literal["greater_equal"] = "greater_equal"
    tie_policy: Literal["nextafter_unique_negative_score"] = "nextafter_unique_negative_score"
    min_negatives_warning: int = 200


class EvaluationConfig(Strict):
    primary_metric: Literal["mm_variant_recall"] = "mm_variant_recall"
    primary_contrast: Literal["C_minus_A"] = "C_minus_A"
    practical_delta: float = 0.05
    equivalence_margin: float = Field(default=0.05, gt=0, lt=1)
    independent_model_scope: Literal["planned", "future_work"] = "planned"
    fpr_increase_margin: float = 0.02
    bootstrap_replicates: int = 5000
    bootstrap_unit: Literal["group_id"] = "group_id"
    interval: Literal["percentile_95", "percentile_97_5"] = "percentile_95"
    hypothesis_scheme: Literal["original", "retained_2026_10_04"] = "original"
    min_valid_bootstrap_fraction: float = 0.95
    ap_implementation: Literal["average_precision_score"] = "average_precision_score"
    # Exploratory evaluation split. Reserve probe_test for frozen confirmatory runs.
    exploratory_eval_split: Literal["pilot", "lm_dev"] = "pilot"


class ControlsConfig(Strict):
    output_logit_baseline: bool = False
    label_permutations: int = 20
    surface_baseline: bool = True
    surface_levels: list[Literal["prompt_only", "prompt_plus_mapping", "generator_info"]] = Field(
        default_factory=lambda: ["prompt_only", "prompt_plus_mapping", "generator_info"])
    toy: bool = True


class SeedsConfig(Strict):
    data: int = 20260920
    split: int = 20260921
    lm: list[int] = Field(default_factory=lambda: [11, 23, 47])
    selection: list[int] = Field(default_factory=lambda: [101, 202, 303, 404, 505])
    bootstrap: int = 9001
    control: int = 7001


class FreezeConfig(Strict):
    environment_lock_sha256: str | None = None
    split_manifest_sha256: str | None = None
    preregistration_sha256: str | None = None


class FormulaConfig(Strict):
    """Map a formula to module:function. Record the implementation hash in formula_manifest.json."""
    overrides: dict[str, str] = Field(default_factory=dict)
    record_results: bool = True


class ExtensionToggle(Strict):
    enabled: bool = False
    params: dict[str, Any] = Field(default_factory=dict)


class ExtensionsConfig(Strict):
    """Optional exploratory analyses after primary evaluation."""
    retention_sweep: ExtensionToggle = Field(default_factory=lambda: ExtensionToggle(
        params={"retained_fractions": [0.0, 0.25, 0.5, 0.75]}))
    mlp_probe: ExtensionToggle = Field(default_factory=lambda: ExtensionToggle(
        params={"hidden_layer_sizes": [64], "alpha_grid": [1e-4, 1e-3, 1e-2], "max_iter": 2000}))
    common_scaler: ExtensionToggle = Field(default_factory=ExtensionToggle)
    affine_calibration: ExtensionToggle = Field(default_factory=ExtensionToggle)
    layer_sweep: ExtensionToggle = Field(default_factory=ExtensionToggle)
    activation_decomposition: ExtensionToggle = Field(default_factory=ExtensionToggle)
    cross_model_summary: ExtensionToggle = Field(default_factory=ExtensionToggle)


class Config(Strict):
    schema_version: Literal["1.0"] = "1.0"
    project: Literal["memprobe"] = "memprobe"
    phase: Literal["smoke", "pilot", "dev", "confirmatory"] = "pilot"
    run_name: str = "pilot_v1"
    workspace: str = "."
    run_root: str = "runs"
    active_model: str
    model_profiles: dict[str, ModelProfile]
    lora: LoraConfig = Field(default_factory=LoraConfig)
    training: TrainingConfig = Field(default_factory=TrainingConfig)
    generation: GenerationConfig = Field(default_factory=GenerationConfig)
    data: DataConfig = Field(default_factory=DataConfig)
    selection: SelectionConfig = Field(default_factory=SelectionConfig)
    probe: ProbeConfig = Field(default_factory=ProbeConfig)
    calibration: CalibrationConfig = Field(default_factory=CalibrationConfig)
    evaluation: EvaluationConfig = Field(default_factory=EvaluationConfig)
    controls: ControlsConfig = Field(default_factory=ControlsConfig)
    seeds: SeedsConfig = Field(default_factory=SeedsConfig)
    freeze: FreezeConfig = Field(default_factory=FreezeConfig)
    formulas: FormulaConfig = Field(default_factory=FormulaConfig)
    extensions: ExtensionsConfig = Field(default_factory=ExtensionsConfig)

    @field_validator("run_name")
    @classmethod
    def _ascii(cls, v: str) -> str:
        if not re.fullmatch(r"[A-Za-z0-9_.\-]+", v):
            raise ValueError('run_name permits ASCII letters, digits and _ . - only')
        return v

    @model_validator(mode="after")
    def _check(self, info: ValidationInfo) -> "Config":
        allow_unfrozen = bool(info.context and info.context.get("allow_unfrozen"))
        if self.active_model not in self.model_profiles:
            raise ValueError(f'Unknown active_model {self.active_model} in model_profiles')
        if self.phase == "confirmatory":
            problems = []
            m = self.model
            if m.source != "huggingface":
                problems.append(f'model source={m.source} is ineligible for the main experiment')
            if m.source == "huggingface" and (m.revision is None or m.tokenizer_revision is None):
                problems.append("model revision/tokenizer_revision")
            if m.revision in ("main", "master"):
                problems.append('Use a commit SHA for revision, never main')
            if self.training.selected_memory_target_ratio is None or self.training.selected_epoch is None:
                problems.append("training.selected_memory_target_ratio / selected_epoch")
            if not allow_unfrozen:  # freeze must read the initial configuration.
                for k, v in self.freeze.model_dump().items():
                    if v is None:
                        problems.append(f"freeze.{k}")
            if problems:
                raise ValueError('Null or prohibited values in confirmatory mode: ' + ", ".join(problems))
        return self

    # ------------------------------------------------------------------ derived
    @property
    def model(self) -> ModelProfile:
        return self.model_profiles[self.active_model]

    def with_model(self, profile_name: str | None) -> "Config":
        if profile_name is None or profile_name == self.active_model:
            return self
        if profile_name not in self.model_profiles:
            raise MemprobeError(f'Unknown model profile {profile_name}. Options: {sorted(self.model_profiles)}')
        # Revalidate via a dictionary because model_copy skips validation.
        d = self.model_dump(mode="json")
        d["active_model"] = profile_name
        return Config.model_validate(d, context={"allow_unfrozen": True})

    def hash_payload(self, exclude_freeze: bool = True) -> dict:
        d = self.model_dump(mode="json")
        if exclude_freeze:
            d.pop("freeze", None)  # Avoid circular registration and configuration hashes.
        return d

    def config_hash(self) -> str:
        return sha256_json(self.hash_payload())

    def data_key(self) -> str:
        """Hash only data-generation settings for reuse across models."""
        return short(sha256_json({"data": self.data.model_dump(mode="json"),
                                  "seeds": {"data": self.seeds.data, "split": self.seeds.split}}))

    def model_key(self) -> str:
        """Namespace for model, LoRA, training, extraction and generation settings."""
        m = self.model
        payload = {"model": m.model_dump(mode="json"), "lora": self.lora.model_dump(mode="json"),
                   "training": {k: v for k, v in self.training.model_dump(mode="json").items()
                                if k not in ("selected_memory_target_ratio", "selected_epoch",
                                             "save_state_every_steps")},
                   "generation": self.generation.model_dump(mode="json"), "data_key": self.data_key()}
        slug = re.sub(r"[^A-Za-z0-9]+", "-", self.active_model).strip("-").lower()
        return f"{slug}__{short(sha256_json(payload), 10)}"

    # paths
    @property
    def root(self) -> Path:
        return Path(self.workspace).resolve()


def load_config(path: str | Path, model: str | None = None, overrides: dict | None = None,
                allow_unfrozen: bool = False) -> Config:
    path = Path(path)
    with open(path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    if not isinstance(raw, dict):
        raise MemprobeError(f'Invalid configuration format: {path}')
    if "workspace" not in raw or raw["workspace"] in (None, "."):
        # Use the parent of configs/ as the workspace.
        raw["workspace"] = str(path.resolve().parent.parent if path.resolve().parent.name == "configs"
                               else path.resolve().parent)
    if overrides:
        raw = _deep_update(raw, overrides)
    try:
        cfg = Config.model_validate(raw, context={"allow_unfrozen": allow_unfrozen})
    except Exception as e:  # Readable Pydantic validation errors
        raise MemprobeError(f'Configuration validation failed ({path}):\n{e}') from e
    return cfg.with_model(model)


def _deep_update(base: dict, upd: dict) -> dict:
    out = dict(base)
    for k, v in upd.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_update(out[k], v)
        else:
            out[k] = v
    return out


def dump_effective(cfg: Config) -> str:
    return yaml.safe_dump(cfg.model_dump(mode="json"), sort_keys=False, allow_unicode=True)
