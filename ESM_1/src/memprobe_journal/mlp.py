"""Use two ReLU hidden layers of twice the feature width, Adam at 1e−5, batches of 32 and binary cross-entropy for up to 100 epochs following Huang et al. Our early stopping uses tuning balanced accuracy at z≥0 with patience 10 and prefers earlier epochs. Select Adam weight decay including biases from 0, 1e−4, 1e−3 and 1e−2 by tuning AUROC, preferring larger values within 1e−8. Fit the scaler on selected training inputs and calibrate logits as for the linear probe."""
from __future__ import annotations

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")  # Enable deterministic CUDA matrix arithmetic before importing torch.

import numpy as np

from memprobe.probe import FittedProbe, ProbeFitError, auroc_or_none

HUANG2025_APPENDIX2 = {"n_hidden_layers": 2, "hidden_multiplier": 2, "activation": "relu", "optimizer": "adam",
                       "learning_rate": 1e-5, "batch_size": 32, "max_epochs": 100,
                       "early_stopping": "validation accuracy", "loss": "binary_cross_entropy"}
NOT_IN_APPENDIX = {"patience": 10, "early_stopping_metric": "tune_balanced_accuracy_at_z0",
                   "weight_decay_grid": [0.0, 1e-4, 1e-3, 1e-2], "weight_decay_tie": "larger",
                   "init": "torch_default_kaiming_uniform", "standardize": "selected_train_only",
                   "tie_tolerance": 1e-8}
MLP_PARAMS = {**HUANG2025_APPENDIX2, **NOT_IN_APPENDIX}


def init_seed(sample_seed: int, extra: int = 0) -> int:
    """Pair each initialization with a sampling seed. Use extra seeds for stability checks."""
    from memprobe.manifest import derive_seed
    return derive_seed("journal-mlp-init", sample_seed) if extra == 0 else derive_seed("journal-mlp-init", sample_seed,
                                                                                         extra)


def resolve_device(name: str = "auto"):
    import torch
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def balanced_accuracy(is_pos: np.ndarray, z: np.ndarray) -> float:
    pred = z >= 0
    tpr = pred[is_pos].mean() if is_pos.any() else np.nan
    tnr = (~pred[~is_pos]).mean() if (~is_pos).any() else np.nan
    return float((tpr + tnr) / 2)


def train_one(Xs: np.ndarray, y: np.ndarray, Xs_tune: np.ndarray, tune_is_m: np.ndarray, weight_decay: float,
              seed: int, device, params: dict = MLP_PARAMS) -> tuple[list[np.ndarray], list[np.ndarray], dict]:
    """Return weights at the epoch maximizing tuning balanced accuracy."""
    import torch
    from torch import nn

    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True, warn_only=False)
    d = Xs.shape[1]
    h = params["hidden_multiplier"] * d
    layers: list = []
    width = d
    for _ in range(params["n_hidden_layers"]):
        layers += [nn.Linear(width, h), nn.ReLU()]
        width = h
    layers.append(nn.Linear(width, 1))
    model = nn.Sequential(*layers).to(device=device, dtype=torch.float32)
    opt = torch.optim.Adam(model.parameters(), lr=params["learning_rate"], weight_decay=weight_decay)
    gen = torch.Generator().manual_seed(seed)
    Xt = torch.as_tensor(Xs, dtype=torch.float32, device=device)
    yt = torch.as_tensor(y, dtype=torch.float32, device=device)
    Xu = torch.as_tensor(Xs_tune, dtype=torch.float32, device=device)
    n, bs = len(y), params["batch_size"]
    best = {"score": -np.inf, "epoch": 0, "state": None}
    history = []
    since = 0
    ep = 0
    for ep in range(1, params["max_epochs"] + 1):
        model.train()
        perm = torch.randperm(n, generator=gen).to(device)
        losses = []
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            loss = nn.functional.binary_cross_entropy_with_logits(model(Xt[idx]).squeeze(1), yt[idx])
            if not torch.isfinite(loss):
                raise ProbeFitError(f'Nonfinite MLP training loss (epoch {ep})')
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            losses.append(float(loss.detach()))
        model.eval()
        with torch.no_grad():
            zu = model(Xu).squeeze(1).double().cpu().numpy()
        if not np.all(np.isfinite(zu)):
            raise ProbeFitError(f'Nonfinite MLP tuning scores (epoch {ep})')
        score = balanced_accuracy(tune_is_m, zu)
        history.append({"epoch": ep, "train_loss": float(np.mean(losses)), "tune_balanced_accuracy": score})
        if score > best["score"] + params["tie_tolerance"]:
            best = {"score": score, "epoch": ep,
                    "state": [p.detach().cpu().double().numpy().copy() for p in model.parameters()]}
            since = 0
        else:
            since += 1
            if since >= params["patience"]:
                break
    st = best["state"]
    coefs = [st[i].T.copy() for i in range(0, len(st), 2)]       # torch (out,in) → FittedProbe (in,out)
    intercepts = [st[i].copy() for i in range(1, len(st), 2)]
    info = {"weight_decay": weight_decay, "seed": seed, "best_epoch": best["epoch"], "epochs_trained": ep,
            "tune_balanced_accuracy": best["score"], "history": history, "device": str(device)}
    return coefs, intercepts, info


def fit_mlp_probe(X_train: np.ndarray, y: np.ndarray, X_tune: np.ndarray, tune_is_m: np.ndarray, F, seed: int,
                  device, params: dict = MLP_PARAMS) -> tuple[FittedProbe, list[dict]]:
    """Choose MLP weight decay by tuning AUROC."""
    if len(np.unique(tune_is_m)) != 2:
        raise ProbeFitError('Missing tuning positives or negatives')
    sc = F.fit_scaler(X_train)
    Xs = F.standardize(X_train, sc["mu"], sc["scale"])
    Xs_tune = F.standardize(X_tune, sc["mu"], sc["scale"])
    table, cands = [], []
    for wd in sorted(params["weight_decay_grid"]):
        coefs, ints, info = train_one(Xs, y, Xs_tune, tune_is_m, wd, seed, device, params)
        p = FittedProbe(kind="mlp", mu=sc["mu"], scale=sc["scale"], c_reg=None, mlp_coefs=coefs,
                        mlp_intercepts=ints, meta={"fit": {k: v for k, v in info.items() if k != "history"}})
        au = auroc_or_none(tune_is_m, p.score(X_tune, F))
        table.append({"weight_decay": wd, "tune_auroc": au, **{k: info[k] for k in
                                                                 ("best_epoch", "epochs_trained",
                                                                  "tune_balanced_accuracy")}})
        p.meta["history"] = info["history"]
        if au is not None:
            cands.append((au, wd, p))
    if not cands:
        raise ProbeFitError(f'MLP: all weight decay candidates failed: {table}')
    best = max(a for a, _, _ in cands)
    wd_star = max(wd for a, wd, _ in cands if best - a <= params["tie_tolerance"])  # Prefer the larger value on ties.
    probe = next(p for a, wd, p in cands if wd == wd_star)
    probe.meta.update({"tuning": table, "chosen_weight_decay": wd_star, "params": params})
    return probe, table


def fit_calibrated_mlp(out_dir, sel, pool, tune, cal, n_pairs: int, cfg, F, seed: int, device,
                       params: dict = MLP_PARAMS) -> tuple[FittedProbe, dict]:
    """Train and calibrate a selected MLP and save to out_dir. Reuse matching lineage only."""
    from pathlib import Path

    from memprobe.calibration import calibrate
    from memprobe.manifest import guard_existing, read_json, sha256_json, write_lineage

    from .common import now, train_xy, write_json
    out_dir = Path(out_dir)
    lineage = {"stage": "journal_mlp", "selection_sha256": sha256_json(sel["pair_id"].tolist()), "params": params,
               "init_seed": seed, "device_type": device.type, "calibration": cfg.calibration.model_dump(mode="json")}
    if guard_existing(out_dir, lineage, f"MLP {out_dir}") and (out_dir / "thresholds.json").exists():
        return FittedProbe.load(out_dir), read_json(out_dir / "thresholds.json")
    _, Xtr, y = train_xy(pool, sel, n_pairs)
    tune_is_m = (tune.rows["behavior_label"] == "M").to_numpy()
    probe, table = fit_mlp_probe(Xtr, y, tune.X, tune_is_m, F, seed, device, params)
    thr = calibrate(probe.score(cal.X, F), cal.rows["behavior_label"].to_numpy(), cfg.calibration, F)
    probe.meta["created"] = now()
    probe.save(out_dir)
    write_json(out_dir / "thresholds.json", thr)
    write_json(out_dir / "tuning.json", table)
    write_lineage(out_dir, lineage)
    return probe, thr
