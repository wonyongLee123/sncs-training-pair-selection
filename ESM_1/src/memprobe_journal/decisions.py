"""Map §5 decisions to A1/A4 plans and record the inputs, eligible probe families, multiplicity adjustment and secondary conditions."""
from __future__ import annotations

M3P = "M3′"
A3_CLASSES = ("M1", "M2", M3P, "M3", "M4")
MLP_ROLE_A1 = {"M1": "secondary", "M2": "h4a", M3P: "secondary", "M3": "coprimary", "M4": "off"}
SECONDARY_CI = 0.95


def plan(section5_inputs: dict) -> dict:
    a3 = section5_inputs["A3"]["class"]
    handling = section5_inputs["A2"]["handling"]
    S = bool(section5_inputs["A2"]["S"])
    if a3 not in A3_CLASSES or handling not in ("G1", "G2", "G3"):
        raise ValueError(f'Unknown decision: A3={a3}, A2={handling}')
    role = MLP_ROLE_A1[a3]
    confirm = ["H4a(linear)", "H4b(linear)"]
    if role in ("h4a", "coprimary"):
        confirm.append("H4a(MLP)")
    if role == "coprimary":
        confirm.append("H4b(MLP)")
    h4c = handling in ("G1", "G2")
    if h4c:
        confirm.append("H4c(nested CV, rho*-C)")
    k = len(confirm)
    extra_a4 = []
    if handling == "G1":
        extra_a4.append("rho_star")
    if handling in ("G2", "G3") or S:
        extra_a4.append("rho_0.750")
    return {
        "inputs": {"A3": a3, "A2_handling": handling, "S": S},
        "A1": {"mlp_role": role, "confirmatory": confirm, "k": k, "ci_level": 1 - 0.05 / k,
               "h4c_registered": h4c, "nested_cv_role": "confirmatory (H4c)" if h4c else "exploratory",
               "extra_rho_secondary": [0.75] if S else [], "secondary_ci_level": SECONDARY_CI,
               "pythia410m": 'Secondary results without confirmatory hypotheses. Use OLMo criteria and interval levels.'},
        "A4": {"confirmatory": ["H5a(linear)", "H5b(linear)"], "ci_level": 0.975,
               "mlp": "off" if a3 == "M4" else "secondary", "extra_conditions": extra_a4,
               "secondary_ci_level": SECONDARY_CI},
    }
