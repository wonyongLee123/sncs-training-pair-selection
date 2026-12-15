"""Write predefined tables, claim decisions, SVGs and 300 dpi PNGs. Convert proportions to percentages for reporting."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .config import Config
from .data.splits import SPLITS, load_prompts
from .dataset import load_split
from .manifest import MemprobeError, atomic_write_text, read_json
from .paths import LMPaths, report_dir, run_dir

COND_COLORS = {"A": "#2a78d6", "B": "#eb6834", "C_0.125": "#9b6ac8",
               "C_0.25": "#d29c20", "C": "#1baf7a"}
EXTRA_COLOR = "#52514e"
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"


def _style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                         "ytick.color": INK2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
                         "axes.spines.top": False, "axes.spines.right": False, "svg.fonttype": "none",
                         # Search for fonts on Windows, macOS and Linux before using the default.
                         "font.family": ["Malgun Gothic", "AppleGothic", "NanumGothic", "Noto Sans CJK KR",
                                         "DejaVu Sans"], "axes.unicode_minus": False, "axes.axisbelow": True})
    import logging
    logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
    return plt


def _save(fig, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path.with_suffix(".svg"), bbox_inches="tight")
    fig.savefig(path.with_suffix(".png"), dpi=300, bbox_inches="tight")


def _pct(x):
    return None if x is None or (isinstance(x, float) and np.isnan(x)) else round(100 * float(x), 2)


def data_table(cfg: Config, include_test: bool) -> pd.DataFrame:
    recs = []
    for r in cfg.seeds.lm:
        lp = LMPaths(cfg, r)
        for sp in SPLITS:
            if sp == "lm_train" or (sp == "probe_test" and not include_test):
                continue
            p = lp.labels(sp)
            if not p.exists():
                continue
            sd = load_split(cfg, lp, sp, with_activations=False, _allow_test=include_test)
            rows, pairs = sd.rows, sd.pairs
            vc = pairs["pair_type"].value_counts()
            recs.append({"lm_seed": r, "split": sp, "n_pairs": len(pairs), "n_groups": pairs["group_id"].nunique(),
                         **{t: int(vc.get(t, 0)) for t in ("MM", "GG", "MG", "GM")},
                         "O_pairs": int(len(pairs) - vc.reindex(["MM", "GG", "MG", "GM"]).fillna(0).sum()),
                         "M_rate": float((rows["behavior_label"] == "M").mean()),
                         "O_rate": float((rows["behavior_label"] == "O").mean())})
    return pd.DataFrame(recs)


def build_report(cfg: Config, split: str | None = None, log=print) -> Path:
    from .pipeline import verify_freeze
    from .runctx import RunContext
    ctx = RunContext(cfg, echo=False)
    lm_tag = ctx.lm_tag
    rd = run_dir(cfg, lm_tag)
    evals = sorted(rd.glob("eval_*"))
    if split:
        evals = [e for e in evals if e.name == f"eval_{split}"]
    if not evals:
        raise MemprobeError(f'Missing {rd}/eval_*. Run evaluate first.')
    ev = evals[0]
    split = ev.name[len("eval_"):]
    if split == "probe_test":
        verify_freeze(ctx)
    else:
        load_prompts(cfg, split)
    out = report_dir(cfg, lm_tag)
    plt = _style()
    main = ev / "activation"
    boot = pd.read_parquet(main / "bootstrap.parquet")
    mt = pd.read_parquet(main / "metrics_table.parquet")
    ps = pd.read_parquet(main / "pair_scores.parquet")
    claims = read_json(main / "claims.json")
    run_manifest = read_json(rd / "run_manifest.json")
    banner = []
    if run_manifest.get("simulated"):
        banner.append('⚠ SIMULATED pipeline check only. Exclude from research results.')
    if claims.get("exploratory", True):
        banner.append(f'⚠ Exploratory results on {split}, phase={cfg.phase}')
    if run_manifest.get("formulas_overridden"):
        banner.append('⚠ Formula override active. See formula_results/formula_manifest.json')

    # Tables
    dt = data_table(cfg, include_test=(split == "probe_test"))
    atomic_write_text(out / "table_data.csv", dt.to_csv(index=False))

    def row(stat, contrast):
        m = boot[(boot["stat"] == stat) & (boot["contrast"] == contrast)]
        return m.iloc[0] if len(m) else None

    main_rows = []
    display_conditions = [c for c in cfg.selection.conditions if row("mm_recall", c) is not None]
    display_contrasts = [c for c in ("C_0.125-A", "C_0.25-A", "C-A", "B-A", "C-B")
                         if row("mm_recall", c) is not None]
    ci_label = "ci97_5" if cfg.evaluation.interval == "percentile_97_5" else "ci95"
    for c in display_conditions + display_contrasts:
        rec = {"condition_or_contrast": c}
        for st in ("mm_recall", "transition_m_recall", "generalization_gap", "fpr_all", "fpr_G",
                   "fpr_O", "mm_both_recall"):
            r0 = row(st, c)
            if r0 is not None:
                rec[f"{st}_pct_or_pp"] = _pct(r0["estimate"])
                rec[f"{st}_{ci_label}"] = (f"[{_pct(r0['ci_low'])}, {_pct(r0['ci_high'])}]"
                                             if r0["ci_low"] is not None and not pd.isna(r0["ci_low"]) else "NA")
                rec[f"{st}_ci_status"] = r0["ci_status"]
        main_rows.append(rec)
    main_tbl = pd.DataFrame(main_rows)
    atomic_write_text(out / "table_main.csv", main_tbl.to_csv(index=False))
    rank = mt.groupby("condition")[["auroc_all", "auprc", "positive_rate", "retained_pair_auroc",
                                    "transition_m_recall", "fpr_GG_inputs", "n_pairs", "n_MM_pairs",
                                    "n_O"]].agg(lambda s: pd.to_numeric(s, errors="coerce").mean()).reset_index()
    atomic_write_text(out / "table_rank.csv", rank.to_csv(index=False))
    seeds = mt.groupby(["condition", "lm_seed"])["mm_recall"].agg(["mean", "min", "max"]).reset_index()
    atomic_write_text(out / "table_seeds.csv", seeds.to_csv(index=False))
    ctrl = []
    for fam_dir in sorted(ev.iterdir()):
        if fam_dir.name == "activation" or not fam_dir.is_dir() or not (fam_dir / "bootstrap.parquet").exists():
            continue
        b2 = pd.read_parquet(fam_dir / "bootstrap.parquet")
        for _, r0 in b2[b2["stat"].isin(["mm_recall", "fpr_all", "retained_pair_auroc"])].iterrows():
            ctrl.append({"family": fam_dir.name, "stat": r0["stat"], "contrast": r0["contrast"],
                         "estimate": r0["estimate"], "ci_low": r0["ci_low"], "ci_high": r0["ci_high"]})
    perm = rd / "controls" / "label_permutation.csv"
    if perm.exists():
        pdf = pd.read_csv(perm)
        for cond, g in pdf.groupby("condition"):
            x = pd.to_numeric(g["tune_auroc"], errors="coerce").dropna()
            ctrl.append({"family": "label_permutation", "stat": "tune_auroc", "contrast": cond,
                         "estimate": x.mean() if len(x) else None, "ci_low": x.min() if len(x) else None,
                         "ci_high": x.max() if len(x) else None})
    atomic_write_text(out / "table_controls.csv", pd.DataFrame(ctrl).to_csv(index=False))

    # Figure 1. MM recall and FPR on identical percentage scales
    conds = display_conditions
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0))
    for ax, st, title in ((axes[0], "mm_recall", 'MM input recall (%)'), (axes[1], "fpr_all", 'Test non-M FPR (%)')):
        for i, c in enumerate(conds):
            r0 = row(st, c)
            est = 100 * r0["estimate"] if r0["estimate"] is not None else np.nan
            ax.bar(i, est, width=0.6, color=COND_COLORS[c])
            top = est
            if r0["ci_low"] is not None and not pd.isna(r0["ci_low"]):
                ax.errorbar(i, est, yerr=[[est - 100 * r0["ci_low"]], [100 * r0["ci_high"] - est]], color=INK,
                            capsize=3, lw=1)
                top = 100 * r0["ci_high"]
            ax.annotate(f"{est:.1f}", (i, top), xytext=(0, 3), textcoords="offset points", ha="center",
                        va="bottom", color=INK, fontsize=8)
        ax.set_xticks(range(len(conds)), conds)
        ax.set_ylabel(title)
        if st == "fpr_all":
            ax.axhline(100 * cfg.calibration.target_fpr, color=INK2, lw=0.8, ls="--")
            ax.text(-0.45, 100 * cfg.calibration.target_fpr, 'Calibration target', va="bottom",
                    color=INK2, fontsize=7, ha="left")
        ax.margins(y=0.12)
    level = 97.5 if cfg.evaluation.interval == "percentile_97_5" else 95
    fig.suptitle(f"Figure 1. MM recall and FPR by condition ({level}% group bootstrap CI, groups={int(boot['n_groups'].iloc[0])})",
                 fontsize=9)
    fig.tight_layout()
    _save(fig, out / "fig1_recall_fpr")
    plt.close(fig)

    # Figure 2. Δ (C−A) by seed
    ps_seed = pd.read_csv(main / "per_seed_contrasts.csv") if (main / "per_seed_contrasts.csv").exists() else None
    if ps_seed is not None and len(ps_seed):
        sub = ps_seed[(ps_seed["stat"] == "mm_recall") & (ps_seed["contrast"] == "C-A")]
        fig, ax = plt.subplots(figsize=(4.8, 3.0))
        seeds_l = sorted(sub["lm_seed"].unique())
        for i, sd in enumerate(seeds_l):
            v = 100 * sub[sub["lm_seed"] == sd]["value"].to_numpy()
            ax.scatter(np.full(len(v), i), v, s=28, color=COND_COLORS["C"], edgecolor="white", linewidth=1, zorder=3)
            ax.hlines(v.mean(), i - 0.25, i + 0.25, color=INK, lw=1.5)
        ax.axhline(0, color=INK2, lw=0.8)
        ax.axhline(100 * cfg.evaluation.practical_delta, color=INK2, lw=0.8, ls=":")
        ax.set_xticks(range(len(seeds_l)), [f"seed {s}" for s in seeds_l])
        ax.set_ylabel('Δ MM recall C−A (pp)')
        ax.set_title('Figure 2. Δ by LM seed (points: selection replicates, lines: means)', fontsize=9)
        fig.tight_layout()
        _save(fig, out / "fig2_seed_delta")
        plt.close(fig)

    # Figure 3. Standardized (a−t)/s by MM and GG. Avoid raw a comparisons (§5.6).
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0), sharey=True)
    for ax, pt in zip(axes, ("MM", "GG")):
        data = [pd.to_numeric(ps[(ps["condition"] == c) & (ps["pair_type"] == pt)]["a_minus_t_over_s"],
                              errors="coerce").dropna().to_numpy() for c in conds]
        if any(len(d) for d in data):
            parts = ax.violinplot([d if len(d) else [np.nan] for d in data], showmedians=True, widths=0.7)
            for body, c in zip(parts["bodies"], conds):
                body.set_facecolor(COND_COLORS[c])
                body.set_alpha(0.55)
            for key in ("cmedians", "cmins", "cmaxes", "cbars"):
                if key in parts:
                    parts[key].set_color(INK2)
                    parts[key].set_linewidth(1)
        ax.axhline(0, color=INK2, lw=0.8, ls="--")
        ax.set_xticks(range(1, len(conds) + 1), conds)
        n_probe = max(1, len(cfg.seeds.lm) * len(cfg.seeds.selection))
        n_mean = float(np.mean([len(d) for d in data])) / n_probe if data else 0.0
        ax.set_title(f'{pt} (≈ {n_mean:.0f} pairs per probe)', fontsize=9)
    axes[0].set_ylabel('(a − t) / s   (0 = threshold)')
    fig.suptitle('Figure 3. Stable-pair shared score relative to threshold (s = calibration non-M score SD)', fontsize=9)
    fig.tight_layout()
    _save(fig, out / "fig3_a_distribution")
    plt.close(fig)

    # Figure 4. a−t vs b by pair type for A and C
    types = ["MM", "GG", "MG", "GM"]
    fig, axes = plt.subplots(1, 4, figsize=(9.6, 2.8), sharex=True, sharey=True)
    for ax, pt in zip(axes, types):
        for c in [x for x in ("A", "C") if x in conds]:
            g = ps[(ps["condition"] == c) & (ps["pair_type"] == pt)]
            if len(g) > 1500:
                g = g.sample(1500, random_state=0)
            ax.scatter(g["b"], g["a_minus_t"], s=8, color=COND_COLORS[c], alpha=0.5, linewidth=0, label=c)
        ax.axhline(0, color=INK2, lw=0.6)
        ax.axvline(0, color=INK2, lw=0.6)
        ax.set_title(pt, fontsize=9)
        ax.set_xlabel('b (half the logit difference)')
    axes[0].set_ylabel("a − t (logit)")
    axes[-1].legend(frameon=False, fontsize=8)
    fig.suptitle('Figure 4. Raw a−t vs b by type. Magnitudes depend on scale.', fontsize=9)
    fig.tight_layout()
    _save(fig, out / "fig4_scatter")
    plt.close(fig)

    # Figure 5. Pair shares by split and seed
    if len(dt):
        fig, ax = plt.subplots(figsize=(7.2, 3.0))
        dt2 = dt.copy()
        dt2["label"] = dt2["split"] + "\nseed " + dt2["lm_seed"].astype(str)
        cols = ["MM", "GG", "MG", "GM", "O_pairs"]
        colors = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#b8b7b1"]
        bottom = np.zeros(len(dt2))
        for col, colr in zip(cols, colors):
            frac = dt2[col] / dt2["n_pairs"]
            ax.bar(range(len(dt2)), frac * 100, bottom=bottom * 100, color=colr, width=0.7, label=col,
                   edgecolor="white", linewidth=1)
            bottom += frac
        ax.set_xticks(range(len(dt2)), dt2["label"], fontsize=7)
        ax.set_ylabel('Pair share (%)')
        ax.legend(ncol=5, frameon=False, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, 1.18))
        fig.suptitle('Figure 5. Pair types by split and seed', fontsize=9, y=1.06)
        fig.tight_layout()
        _save(fig, out / "fig5_pair_types")
        plt.close(fig)

    # Decisions and report
    md = [f'# Results — {cfg.run_name} / {cfg.model_key()} / {lm_tag}', ""]
    md += [f"> {b}" for b in banner] + ([""] if banner else [])
    md += [f'- Evaluation split: `{split}` · phase: `{cfg.phase}` · model profile: `{cfg.active_model}`',
           f"- Configuration hash: `{run_manifest['config_sha256'][:16]}` · code: `{(run_manifest.get('git') or {}).get('commit')}`",
           (f"- Bootstrap: {int(boot['n_replicates'].iloc[0])} replicates, {int(boot['n_groups'].iloc[0])} problem groups "
            '(conditional test sample uncertainty excludes retraining and recalibration)'), "",
           '## Claim decisions', "", '| Hypothesis | Decision | Evidence |', "|---|---|---|"]
    h1 = claims.get("H1", {})
    if cfg.evaluation.hypothesis_scheme == "retained_2026_10_04":
        for h in ("H1", "H2", "H3", "H4"):
            rec = claims.get(h, {})
            md.append(f"| {h} | {rec.get('status', '-')} | {rec.get('note', '')} |")
        for h in ("H1", "H2"):
            practical = claims.get(h, {}).get("practical", {})
            if practical:
                md.append(f"| {h} practical decision | {practical.get('status', '-')} | "
                          f"Minimum effect {100 * practical['minimum_effect']:g} pp, "
                          f"estimates by LM seed {json.dumps(practical.get('per_lm_seed', {}), ensure_ascii=False)} |")
        equivalent = claims.get("H1", {}).get("equivalence", {})
        if equivalent:
            md.append(f"| H1 equivalence bounds | {equivalent.get('status', '-')} | "
                      f"±{100 * equivalent['margin']:g}%p; {equivalent.get('note', '')} |")
        fpr_values = claims.get("H2", {}).get("absolute_test_fpr", {})
    else:
        md.append(f"| H1 (C−A MM recall, FPR margin) | {h1.get('status', '-')} | {'; '.join(h1.get('statements', []))} |")
        for h in ("H2", "H3"):
            md.append(f"| {h} | {claims.get(h, {}).get('status', '-')} | {claims.get(h, {}).get('note', '')} |")
        fpr_values = h1.get("absolute_test_fpr", {})
    md += ["", f'Absolute test FPR (point estimate): {json.dumps({k: _pct(v) for k, v in fpr_values.items()}, ensure_ascii=False)} %',
           "", "> " + claims.get("reminder", ""), "", '## Main results (% and differences in pp)', "",
           main_tbl.to_markdown(index=False) if _has_tabulate() else main_tbl.to_string(index=False), "",
           '## Figures', "", ("fig1_recall_fpr · fig2_seed_delta · fig3_a_distribution · fig4_scatter · fig5_pair_types "
           '(.svg and 300 dpi .png)'), "", '## Tables', "",
           "table_data.csv · table_main.csv · table_rank.csv · table_seeds.csv · table_controls.csv", ""]
    md += output_logit_section(rd, out, split)
    atomic_write_text(out / "report.md", "\n".join(md) + "\n")
    log(f"report → {out}")
    return out


def output_logit_section(rd: Path, out: Path, split: str) -> list[str]:
    """Include a completed, separately evaluated logit baseline when available."""
    directory = rd / "controls" / "output_logit" / split
    if not (directory / "summary.json").exists() or not (directory / "lineage_key.json").exists():
        return []
    summary = read_json(directory / "summary.json")
    if summary['split'] != split:
        raise MemprobeError('Output logit baseline evaluation split mismatch')
    boot = pd.read_csv(directory / "bootstrap.csv")
    atomic_write_text(out / "table_output_logit.csv", boot.to_csv(index=False))
    target = next(iter(summary['per_seed'].values()))['threshold']['target_fpr'] * 100
    ci_level = boot.ci_level.iloc[0] * 100
    md = ["", '## Output logit baseline', "",
          ("Use `logit(first_token(' '+M)) − logit(first_token(' '+G))` at the pre-generation position. "
          f'Evaluate one training-free baseline per LM seed and calibrate on G+O (target FPR {target:g}%). '
          'Score the first token even for multi-token answers. Include O as non-M negatives.'), "",
          '| LM seed | MM recall (%) | Switching M recall (%) | FPR (%) | Input AUROC |',
          "|---|---:|---:|---:|---:|"]
    records = [(seed, d['values']) for seed, d in summary['per_seed'].items()]
    records += [('Equally weighted mean', summary['mean_metrics'])]
    def fmt(value, percent=True):
        if value is None or pd.isna(value):
            return 'NA'
        return f'{value * 100:.2f}' if percent else f'{value:.4f}'
    for seed, values in records:
        md.append(f"| {seed} | {fmt(values['mm_recall'])} | {fmt(values['transition_m_recall'])} | "
                  f"{fmt(values['fpr_all'])} | {fmt(values['auroc_all'], False)} |")
    md += ["", f'Probe − baseline in pp with {ci_level:g}% CIs from shared group resamples.', "",
           '| Condition | MM recall difference [CI] | FPR difference [CI] |', "|---|---:|---:|"]
    def interval(condition, stat):
        row = boot[(boot.contrast == f'{condition}-output_logit') & (boot.stat == stat)].iloc[0]
        if row.ci_status != 'ok':
            return f'{fmt(row.estimate)} [CI withheld]'
        return f"{fmt(row.estimate)} [{fmt(row.ci_low)}, {fmt(row.ci_high)}]"
    for condition in ['A', 'B', 'C_0.125', 'C_0.25', 'C']:
        if f'{condition}-output_logit' in set(boot.contrast):
            md.append(f"| {condition} | {interval(condition, 'mm_recall')} | {interval(condition, 'fpr_all')} |")
    md += ["", ('The baseline directly measures first-token preference. This comparison predicts behavior '
           'without establishing an internal memory state. See multi-token rates and forward checks in '
           f'`{directory}/tokenization.csv` and `summary.json`, and full comparisons in `table_output_logit.csv`.'), ""]
    return md


def _has_tabulate() -> bool:
    try:
        import tabulate  # noqa: F401
        return True
    except ImportError:
        return False
