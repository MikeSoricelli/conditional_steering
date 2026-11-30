import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from condsteer import analysis


def _m(eval_set="heldout", fold=0, **by_mode):
    """Hand-built fold-metrics rows: by_mode = {mode: {metric: value}}."""
    rows = []
    for mode, vals in by_mode.items():
        base = dict(y_rate_pos=0.5, y_rate_neg=0.0, y_rate_borderline=0.0, coherence=1.0,
                    coherence_steered=1.0)
        base.update(vals)
        rows.append(dict(fold=fold, mode=mode, eval_set=eval_set, **base))
    return pd.DataFrame(rows)


def _row(**kw):
    d = dict(fold=0, mode="none", eval_set="heldout", stratum="positive", label="positive",
             fired=False, behavior=1.0, coherent=1.0, judge_error=False)
    d.update(kw)
    return d


def test_gain_retained():
    m = _m(none={"y_rate_pos": 0.3}, always={"y_rate_pos": 0.95}, conditional={"y_rate_pos": 0.82})
    r = analysis.success_checks(m).iloc[0]
    assert r["gain_retained"] == pytest.approx(0.8)
    assert r["pass_gain"] and not r["no_headroom"]


def test_specificity_check():
    m = _m(none={"y_rate_neg": 0.02, "y_rate_borderline": 0.1},
           always={"y_rate_pos": 0.9}, conditional={"y_rate_neg": 0.08, "y_rate_borderline": 0.24})
    r = analysis.success_checks(m).iloc[0]
    assert not r["pass_neg"]
    assert r["pass_borderline"]
    assert not r["all_pass"]


def test_no_headroom():
    m = _m(none={"y_rate_pos": 0.94}, always={"y_rate_pos": 0.96}, conditional={"y_rate_pos": 0.95})
    r = analysis.success_checks(m).iloc[0]
    assert r["no_headroom"]
    assert math.isnan(r["gain_retained"])


def test_judge_errors_excluded():
    df = pd.DataFrame([
        _row(behavior=1.0), _row(behavior=0.0),
        _row(behavior=np.nan, coherent=np.nan, judge_error=True),
    ])
    r = analysis.fold_metrics(df).iloc[0]
    assert r["y_rate_pos"] == 0.5
    assert r["coherence"] == 1.0
    assert r["n_judge_errors"] == 1


def test_gap_flag():
    m = pd.concat([_m("heldout", none={"y_rate_neg": 0.05}), _m("pool_b", none={"y_rate_neg": 0.20})])
    flags = analysis.gap_flags(m)
    assert len(flags) == 1 and "y_rate_neg" in flags[0] and "none" in flags[0]


def test_detector_metrics():
    # TP=2, FP=1 (negative fired), FN=1, borderline fired counts as FP
    rows = [
        _row(mode="conditional", label="positive", fired=True),
        _row(mode="conditional", label="positive", fired=True),
        _row(mode="conditional", label="positive", fired=False),
        _row(mode="conditional", stratum="negative", label="negative", fired=True, behavior=0.0),
        _row(mode="conditional", stratum="borderline", label="negative", fired=True, behavior=0.0),
        _row(mode="conditional", stratum="negative", label="negative", fired=False, behavior=0.0),
    ]
    r = analysis.fold_metrics(pd.DataFrame(rows)).iloc[0]
    assert r["detector_precision"] == pytest.approx(2 / 4)
    assert r["detector_recall"] == pytest.approx(2 / 3)
    nr = analysis.fold_metrics(pd.DataFrame([_row(mode="none")])).iloc[0]
    assert math.isnan(nr["detector_precision"])


def test_logs_to_frame_and_summarize(tmp_path):
    from inspect_ai import Task, eval as inspect_eval
    from inspect_ai.dataset import Sample
    from inspect_ai.scorer import Score, scorer, mean

    @scorer(name="behavior_judge", metrics={"*": [mean()]})
    def fake():
        async def score(state, target):
            err = state.sample_id == "e"
            return Score(
                value={"behavior": -1 if err else 1, "coherent": -1 if err else 1},
                metadata=dict(stratum="positive", label="positive", fired=True,
                              condition_score=0.5, mode="conditional", explanation="",
                              judge_error=err),
            )
        return score

    for fold in (0, 1):
        for mode, es in [("none", "heldout"), ("always", "heldout"), ("conditional", "heldout"),
                         ("conditional", "pool_b")]:
            d = tmp_path / f"fold_{fold}" / "logs" / f"{mode}_{es}"
            inspect_eval(
                Task(dataset=[Sample(input="hi", id="a"), Sample(input="yo", id="e")], scorer=fake()),
                model="mockllm/model", log_dir=str(d), display="none",
            )
    df = analysis.logs_to_frame(tmp_path)
    assert len(df) == 16
    assert set(df["fold"]) == {0, 1}
    assert set(df["mode"]) == {"none", "always", "conditional"}
    assert set(df["eval_set"]) == {"heldout", "pool_b"}
    assert df["judge_error"].sum() == 8
    assert df.loc[df.judge_error, "behavior"].isna().all()
    assert (df.loc[~df.judge_error, "behavior"] == 1.0).all()

    out = analysis.summarize(tmp_path)
    assert out == tmp_path / "summary.csv" and out.exists()
    assert (tmp_path / "checks.csv").exists() and (tmp_path / "summary.png").exists()


def test_empty_run_dir_raises(tmp_path):
    with pytest.raises(FileNotFoundError, match="no eval logs found"):
        analysis.summarize(tmp_path)


def test_missing_fired_in_conditional_raises():
    df = pd.DataFrame([_row(mode="conditional", fired=None, sample_id="s7")])
    with pytest.raises(ValueError, match="s7"):
        analysis.fold_metrics(df)


def test_coherence_steered_only_counts_fired_rows():
    rows = [
        _row(mode="conditional", fired=True, coherent=1.0),
        _row(mode="conditional", fired=True, coherent=1.0),
        _row(mode="conditional", fired=False, coherent=0.0),
        _row(mode="conditional", fired=False, coherent=0.0),
        _row(mode="conditional", fired=True, coherent=np.nan, behavior=np.nan, judge_error=True),
        _row(mode="always", fired=True, coherent=1.0),
        _row(mode="always", fired=True, coherent=0.0),
        _row(mode="none", fired=False, coherent=1.0),
    ]
    m = analysis.fold_metrics(pd.DataFrame(rows)).set_index("mode")
    assert m.loc["conditional", "coherence"] == pytest.approx(0.5)
    assert m.loc["conditional", "coherence_steered"] == pytest.approx(1.0)
    assert m.loc["always", "coherence_steered"] == pytest.approx(0.5)
    assert math.isnan(m.loc["none", "coherence_steered"])


def test_pass_coherence_uses_steered_conditional_rows():
    base = dict(none={"y_rate_pos": 0.3}, always={"y_rate_pos": 0.95, "coherence_steered": 0.7})
    ok = _m(**base, conditional={"y_rate_pos": 0.9, "coherence": 0.5, "coherence_steered": 0.95})
    r = analysis.success_checks(ok).iloc[0]
    assert r["pass_coherence"] and r["all_pass"]
    assert r["always_coherence_steered_mean"] == pytest.approx(0.7)
    assert "always_coherence_mean" in r.index
    bad = _m(**base, conditional={"y_rate_pos": 0.9, "coherence": 1.0, "coherence_steered": 0.5})
    assert not analysis.success_checks(bad).iloc[0]["pass_coherence"]


def test_borderline_check_not_applicable_without_borderline_rows():
    nan = float("nan")
    m = _m("external", none={"y_rate_pos": 0.3, "y_rate_borderline": nan},
           always={"y_rate_pos": 0.95, "y_rate_borderline": nan},
           conditional={"y_rate_pos": 0.9, "y_rate_borderline": nan})
    r = analysis.success_checks(m).iloc[0]
    assert pd.isna(r["pass_borderline"])
    assert r["pass_gain"] and r["pass_neg"] and r["pass_coherence"]
    assert r["all_pass"] == True  # noqa: E712
    # a present-but-failing borderline stratum still fails
    m2 = _m(none={"y_rate_pos": 0.3, "y_rate_borderline": 0.0}, always={"y_rate_pos": 0.95},
            conditional={"y_rate_pos": 0.9, "y_rate_borderline": 0.5})
    r2 = analysis.success_checks(m2).iloc[0]
    assert r2["pass_borderline"] == False and r2["all_pass"] == False  # noqa: E712


def test_detector_metrics_include_judge_error_rows():
    # `fired` does not depend on the judge: judge-error rows still count for the detector
    rows = [
        _row(mode="conditional", label="positive", fired=True),
        _row(mode="conditional", label="positive", fired=True, behavior=np.nan, coherent=np.nan,
             judge_error=True),
        _row(mode="conditional", stratum="negative", label="negative", fired=True, behavior=np.nan,
             coherent=np.nan, judge_error=True),
        _row(mode="conditional", label="positive", fired=False),
    ]
    r = analysis.fold_metrics(pd.DataFrame(rows)).iloc[0]
    assert r["detector_precision"] == pytest.approx(2 / 3)
    assert r["detector_recall"] == pytest.approx(2 / 3)
