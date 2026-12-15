"""Define a replacement with identical parameter names and order. Configure formulas.overrides using module:function, then run check-formulas before evaluation."""
from __future__ import annotations

import numpy as np


def pair_loss_decomposed_example(a, b, u, v):
    a, b, u, v = (np.asarray(x, dtype=np.float64) for x in (a, b, u, v))
    m = np.maximum(np.abs(a), np.abs(b))
    cost = m + np.log(np.exp(a - m) + np.exp(-a - m) + np.exp(b - m) + np.exp(-b - m))
    return {"loss": cost - u * a - v * b, "cost_term": cost, "common_reward_term": u * a,
            "diff_reward_term": v * b}
