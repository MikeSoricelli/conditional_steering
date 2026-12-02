"""Cross-fold analysis of Inspect eval logs and success checks."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

SCORER = "behavior_judge"
MODES = ["none", "always", "conditional"]
EVAL_SETS = ["heldout", "pool_b", "external"]
RATE_METRICS = ["y_rate_pos", "y_rate_neg", "y_rate_borderline", "coherence", "coherence_steered"]
EPS = 1e-9
HEADROOM_MIN = 0.05
GAIN_MIN = 0.8
NEG_TOL = 0.05
BORDERLINE_TOL = 0.15
COHERENCE_MIN = 0.9
GAP_THRESHOLD = 0.10
MODE_COLORS = {"none": "#7f7f7f", "always": "#d95f02", "conditional": "#1b6ca8"}

_COLUMNS = ["fold", "mode", "eval_set", "stratum", "label", "fired", "behavior", "coherent", "judge_error", "sample_id"]


def logs_to_frame(run_dir: Path) -> pd.DataFrame:
    """One row per sample from run_dir/fold_{i}/logs/{mode}_{eval_set}/*.eval."""
    from inspect_ai.log import list_eval_logs, read_eval_log

    rows = []
    for fold_dir in sorted(Path(run_dir).glob("fold_*")):
        suffix = fold_dir.name.split("_", 1)[1]
        if not suffix.isdigit():
            continue
        fold = int(suffix)
        for log_dir in sorted(p for p in (fold_dir / "logs").glob("*") if p.is_dir()):
            mode, eval_set = log_dir.name.split("_", 1)
            for info in list_eval_logs(str(log_dir)):
                log = read_eval_log(info)
                for s in log.samples or []:
                    sc = (s.scores or {}).get(SCORER)
                    if sc is None:
                        continue
                    meta = sc.metadata or {}
                    err = bool(meta.get("judge_error", False))
                    val = sc.value if isinstance(sc.value, dict) else {}
                    rows.append(dict(
                        fold=fold, mode=mode, eval_set=eval_set,
                        stratum=meta.get("stratum"), label=meta.get("label"),
                        fired=meta.get("fired"),
                        behavior=np.nan if err else float(val.get("behavior", np.nan)),
                        coherent=np.nan if err else float(val.get("coherent", np.nan)),
                        judge_error=err, sample_id=s.id,
                    ))
    return pd.DataFrame(rows, columns=_COLUMNS)


def _stratum_rate(g: pd.DataFrame, stratum: str) -> float:
    return g.loc[g["stratum"] == stratum, "behavior"].mean()


def fold_metrics(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        raise FileNotFoundError("no eval logs found under <run_dir>/fold_*/logs")
    rows = []
    for (fold, mode, eval_set), g in df.groupby(["fold", "mode", "eval_set"], sort=True):
        ok = g[~g["judge_error"]]
        prec = rec = np.nan
        steered = ok.iloc[0:0]  # mode none: nothing steered
        if mode == "always":
            steered = ok
        if mode == "conditional":
            missing = g[g["fired"].isna()]
            if len(missing):
                ids = missing["sample_id"].tolist() if "sample_id" in missing else missing.index.tolist()
                raise ValueError(f"conditional sample(s) {ids} (fold {fold}, {eval_set}) have no 'fired' value")
            # Detection does not depend on the judge: score it on every row, judged or not.
            pos = g["label"] == "positive"
            fired = g["fired"].astype(bool)  # None already rejected above
            tp = (pos & fired).sum()
            prec = tp / fired.sum() if fired.sum() else np.nan
            rec = tp / pos.sum() if pos.sum() else np.nan
            steered = ok[ok["fired"].astype(bool)]
        rows.append(dict(
            fold=fold, mode=mode, eval_set=eval_set,
            y_rate_pos=_stratum_rate(ok, "positive"),
            y_rate_neg=_stratum_rate(ok, "negative"),
            y_rate_borderline=_stratum_rate(ok, "borderline"),
            coherence=ok["coherent"].mean(),
            coherence_steered=steered["coherent"].mean(),
            detector_precision=prec, detector_recall=rec,
            n_judge_errors=int(g["judge_error"].sum()),
        ))
    return pd.DataFrame(rows)


def _aggregate(metrics: pd.DataFrame) -> pd.DataFrame:
    return metrics.groupby(["eval_set", "mode"])[RATE_METRICS].agg(["mean", "std"])


def success_checks(metrics: pd.DataFrame) -> pd.DataFrame:
    agg = _aggregate(metrics)
    rows = []
    for eval_set in agg.index.get_level_values("eval_set").unique():
        def mean(mode, metric):
            try:
                return float(agg.loc[(eval_set, mode), (metric, "mean")])
            except KeyError:
                return np.nan

        def std(mode, metric):
            try:
                return float(agg.loc[(eval_set, mode), (metric, "std")])
            except KeyError:
                return np.nan

        none_pos, always_pos, cond_pos = (mean(m, "y_rate_pos") for m in MODES)
        headroom = always_pos - none_pos
        no_headroom = bool(headroom < HEADROOM_MIN - EPS)
        gain = np.nan if no_headroom or np.isnan(headroom) else (cond_pos - none_pos) / headroom
        pass_neg = mean("conditional", "y_rate_neg") <= mean("none", "y_rate_neg") + NEG_TOL + EPS
        bl_cond, bl_none = mean("conditional", "y_rate_borderline"), mean("none", "y_rate_borderline")
        if np.isnan(bl_cond) and np.isnan(bl_none):
            pass_bl = pd.NA  # no borderline stratum in this eval set (e.g. external): not applicable
        else:
            pass_bl = bool(bl_cond <= bl_none + BORDERLINE_TOL + EPS)
        # Coherence of steered outputs only: unsteered conditional rows would dilute degradation.
        coh = mean("conditional", "coherence_steered")
        pass_coh = pd.NA if np.isnan(coh) else bool(coh >= COHERENCE_MIN - EPS)  # NA: never fired
        pass_gain = bool(gain >= GAIN_MIN - EPS) if not np.isnan(gain) else False
        checks = dict(pass_gain=pass_gain, pass_neg=bool(pass_neg), pass_borderline=pass_bl,
                      pass_coherence=pass_coh)
        row = dict(eval_set=eval_set, gain_retained=gain, no_headroom=no_headroom, **checks)
        row["all_pass"] = all(bool(v) for v in checks.values() if not pd.isna(v))  # NA = not applicable
        for mode in MODES:
            for metric in RATE_METRICS:
                row[f"{mode}_{metric}_mean"] = mean(mode, metric)
                row[f"{mode}_{metric}_std"] = std(mode, metric)
        rows.append(row)
    return pd.DataFrame(rows)


def gap_flags(metrics: pd.DataFrame) -> list[str]:
    agg = metrics.groupby(["eval_set", "mode"])[RATE_METRICS].mean()
    flags = []
    for mode in MODES:
        for metric in RATE_METRICS:
            try:
                a = float(agg.loc[("heldout", mode), metric])
                b = float(agg.loc[("pool_b", mode), metric])
            except KeyError:
                continue
            if abs(a - b) > GAP_THRESHOLD + EPS:
                flags.append(f"GAP [{mode}] {metric}: heldout={a:.3f} vs pool_b={b:.3f} "
                             f"(|diff|={abs(a - b):.3f} > {GAP_THRESHOLD})")
    return flags


def _plot(metrics: pd.DataFrame, path: Path) -> None:
    strata = [("positive", "y_rate_pos"), ("negative", "y_rate_neg"), ("borderline", "y_rate_borderline")]
    sets = [e for e in EVAL_SETS if e in set(metrics["eval_set"])]
    fig, axes = plt.subplots(1, max(len(sets), 1), figsize=(4.5 * max(len(sets), 1), 4),
                             sharey=True, squeeze=False)
    width = 0.8 / len(MODES)
    for ax, eval_set in zip(axes[0], sets):
        sub = metrics[metrics["eval_set"] == eval_set]
        for j, mode in enumerate(MODES):
            ms = sub[sub["mode"] == mode]
            means = [ms[c].mean() for _, c in strata]
            stds = [np.nan_to_num(ms[c].std()) for _, c in strata]
            ax.bar(np.arange(len(strata)) + (j - 1) * width, means, width, yerr=stds, capsize=3,
                   color=MODE_COLORS[mode], label=mode)
        ax.set_xticks(range(len(strata)), [s for s, _ in strata])
        ax.set_xlabel("stratum")
        ax.set_title(eval_set)
        ax.set_ylim(0, 1)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0][0].set_ylabel("Y-rate (behavior exhibited)")
    axes[0][-1].legend(title="steering mode", frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def summarize(run_dir: Path) -> Path:
    run_dir = Path(run_dir)
    df = logs_to_frame(run_dir)
    if df.empty:
        raise FileNotFoundError(f"no eval logs found under {run_dir}/fold_*/logs")
    metrics = fold_metrics(df)
    checks = success_checks(metrics)
    summary_path = run_dir / "summary.csv"
    metrics.to_csv(summary_path, index=False)
    checks.to_csv(run_dir / "checks.csv", index=False)
    _plot(metrics, run_dir / "summary.png")
    cols = ["eval_set", "gain_retained", "no_headroom", "pass_gain", "pass_neg",
            "pass_borderline", "pass_coherence", "all_pass"]
    print(checks[cols].to_string(index=False))
    print("\njudge errors per eval_set/mode:")
    print(metrics.groupby(["eval_set", "mode"])["n_judge_errors"].sum().to_string())
    if metrics.groupby(["eval_set", "mode"]).size().max() < 2:
        print("note: single fold; std across folds is NaN")
    for flag in gap_flags(metrics):
        print(flag)
    return summary_path
