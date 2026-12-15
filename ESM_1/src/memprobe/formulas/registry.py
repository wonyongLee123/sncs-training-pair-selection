"""Dispatch all formula calls through FormulaSet so overrides apply consistently and remain traceable."""
from __future__ import annotations

import importlib
import inspect
from dataclasses import dataclass
from typing import Any, Callable

from ..manifest import MemprobeError, sha256_text


@dataclass(frozen=True)
class FormulaSpec:
    name: str
    func: Callable[..., Any]
    eq0922: str
    eq0921: str
    srs: str
    summary: str
    origin: str = "default"  # default | override:<module:func>

    def source_sha256(self) -> str:
        try:
            src = inspect.getsource(self.func)
        except (OSError, TypeError):
            src = repr(self.func)
        return sha256_text(src)


DEFAULTS: dict[str, FormulaSpec] = {}


def formula(name: str, *, eq0922: str, eq0921: str, srs: str, summary: str):
    """Register a default formula."""

    def deco(fn: Callable[..., Any]) -> Callable[..., Any]:
        if name in DEFAULTS:
            raise RuntimeError(f'Duplicate formula name: {name}')
        DEFAULTS[name] = FormulaSpec(name, fn, eq0922, eq0921, srs, summary)
        fn.formula_name = name  # type: ignore[attr-defined]
        return fn

    return deco


def _load_defaults() -> None:
    if not DEFAULTS:
        from . import core  # noqa: F401 — registration on import


def resolve_override(target: str) -> Callable[..., Any]:
    if ":" not in target:
        raise MemprobeError(f'Use module:function for overrides: {target!r}')
    mod_name, fn_name = target.split(":", 1)
    try:
        mod = importlib.import_module(mod_name)
    except ImportError as e:
        raise MemprobeError(f'Cannot import override module {mod_name} ({e}). '
                            'Add the workspace to PYTHONPATH or use memprobe.formulas.custom.') from e
    fn = getattr(mod, fn_name, None)
    if fn is None or not callable(fn):
        raise MemprobeError(f'{mod_name} lacks function {fn_name}')
    return fn


class FormulaSet:
    """Resolve formulas by name, for example FormulaSet(overrides).pair_loss_decomposed(a,b,u,v)."""

    def __init__(self, overrides: dict[str, str] | None = None):
        _load_defaults()
        self.specs: dict[str, FormulaSpec] = dict(DEFAULTS)
        for name, target in (overrides or {}).items():
            if name not in DEFAULTS:
                raise MemprobeError(f'Unknown formula {name}. Options: {sorted(DEFAULTS)}')
            base = DEFAULTS[name]
            fn = resolve_override(target)
            self._check_signature(base.func, fn, name)
            self.specs[name] = FormulaSpec(name, fn, base.eq0922, base.eq0921, base.srs,
                                           base.summary + f"  [OVERRIDE → {target}]", origin=f"override:{target}")

    @staticmethod
    def _check_signature(base: Callable, new: Callable, name: str) -> None:
        bp = list(inspect.signature(base).parameters)
        npar = list(inspect.signature(new).parameters)
        if bp != npar:
            raise MemprobeError(f'Override {name} changes argument names. Expected {bp}, got {npar}. '
                                'Preserve parameter names and order for pipeline calls.')

    def __getattr__(self, name: str) -> Callable[..., Any]:
        specs = self.__dict__.get("specs")
        if specs is None or name not in specs:
            raise AttributeError(name)
        return specs[name].func

    def manifest(self) -> list[dict]:
        return [{"name": s.name, "eq_0922": s.eq0922, "eq_0921": s.eq0921, "srs": s.srs, "origin": s.origin,
                 "source_sha256": s.source_sha256(), "summary": s.summary} for s in self.specs.values()]

    def is_overridden(self) -> bool:
        return any(s.origin != "default" for s in self.specs.values())


def default_formulas() -> FormulaSet:
    return FormulaSet()
