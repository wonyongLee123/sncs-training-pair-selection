"""Access formulas defined in core.py via FormulaSet. Provide module:function overrides through the configuration."""
from .registry import DEFAULTS, FormulaSet, FormulaSpec, default_formulas, formula  # noqa: F401
from . import core  # noqa: F401 — register default formulas

__all__ = ["FormulaSet", "FormulaSpec", "DEFAULTS", "default_formulas", "formula"]
