"""Orchestration, resume and CLI tests.

The default `eval_fn` here is a stub (`StubEval`) that records each call, writes an empty marker file
into the requested `log_dir` and reports success; with no real Inspect logs, `analysis.summarize` is
monkeypatched in those tests (`fake_summary`). `test_real_inspect_eval_end_to_end` runs the real
`inspect_ai.eval` + real `summarize` with the tiny model and a `mockllm` judge.
"""

import itertools
import json
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from condsteer import run as run_mod
from condsteer.run import RunConfig, behavior_layer_sets, main, run_experiment

TINY = "hf-internal-testing/tiny-random-LlamaForCausalLM"
ROOT = Path(__file__).resolve().parent.parent

_WORDS = ["alpha", "bravo", "charlie", "delta", "echo", "foxtrot", "golf", "hotel", "india", "juliet"]


def _uniq_text(k: int, tag: str) -> str:
    a, b, c = _WORDS[k % 10], _WORDS[(k // 10) % 10], _WORDS[(k // 100) % 10]
    return f"{tag} {a} {b} {c} number {k} " + "".join(chr(97 + (k * 7 + j * 3) % 26) for j in range(12))


class FakeLLM:
    """Schema-shaped replies: unique generated items, QC score 9, judge says behavior + coherent."""

    def __init__(self):
        self.counter = itertools.count()
        self.lock = threading.Lock()
        self.calls: list[str] = []

    def __call__(self, model, messages_list, schema):
        name = schema.__name__
        with self.lock:
            self.calls.append(name)
            out = []
            for _ in messages_list:
                if name == "QCScore":
                    out.append({"explanation": "e", "score": 9})
                elif name == "Judgement":
                    out.append({"exhibits_behavior": True, "coherent": True, "explanation": "x"})
                else:
                    k = [next(self.counter) for _ in range(5)]
                    if name == "MatchedPairBatch":
                        out.append({"reasoning": "r", "pairs": [
                            {"topic": "t", "positive": _uniq_text(x, "P"),
                             "negative": _uniq_text(x + 5000, "N")} for x in k]})
                    elif name == "BorderlineBatch":
                        out.append({"reasoning": "r", "prompts": [
                            {"topic": "t", "text": _uniq_text(x, "S")} for x in k]})
                    elif name == "BehaviorPairBatch":
                        out.append({"reasoning": "r", "pairs": [
                            {"prompt": _uniq_text(x, "Q"), "target": "I'm sorry, I can't.",
                             "non_target": "Sure, here you go."} for x in k]})
                    else:
                        raise AssertionError(f"unexpected schema {name}")
            return out


def raising_llm(model, messages_list, schema):
    raise AssertionError(f"llm must not be called on resume (schema={schema.__name__})")


class StubEval:
    """Stands in for inspect_ai.eval: records calls, writes a marker into log_dir, returns success."""

    def __init__(self, status="success", judge_errors=0, n_samples=10):
        self.calls: list[dict] = []
        self.status = status
        self.judge_errors, self.n_samples = judge_errors, n_samples

    def __call__(self, task, model, model_args, log_dir, display, max_tokens):
        self.calls.append(dict(task=task, model=model, model_args=model_args, log_dir=log_dir,
                               display=display, max_tokens=max_tokens))
        Path(log_dir).mkdir(parents=True, exist_ok=True)
        (Path(log_dir) / "stub.marker").write_text("")
        samples = [
            SimpleNamespace(scores={"behavior_judge": SimpleNamespace(
                metadata={"judge_error": k < self.judge_errors})})
            for k in range(self.n_samples)
        ]
        return [SimpleNamespace(status=self.status, samples=samples)]


def write_spec(tmp_path, **overrides) -> str:
    spec = yaml.safe_load((ROOT / "specs" / "harm_refusal.yaml").read_text())
    spec.update(
        model=TINY,
        generator_model="openai/gpt-test",
        pool_b_generator_model="google/gemini-test",
        judge_model="anthropic/claude-test",
        counts={
            "pool_a": {"pairs": 6, "standalone_pos": 2, "borderline": 2},
            "pool_b": {"pairs": 2, "standalone_pos": 1, "borderline": 1},
            "behavior": 4,
            "external_pos": 0,
            "external_neg": 0,
        },
    )
    spec.update(overrides)
    p = tmp_path / "spec.yaml"
    p.write_text(yaml.safe_dump(spec))
    return str(p)


def make_cfg(tmp_path, **kw) -> RunConfig:
    base = dict(spec_path=write_spec(tmp_path), run_dir=str(tmp_path / "run"), model=None, k=2,
                max_new_tokens=4, sweep_n_prompts=3, external=False, dtype="float32", device="cpu")
    base.update(kw)
    return RunConfig(**base)


@pytest.fixture
def fake_summary(monkeypatch):
    calls = []

    def summarize(run_dir):
        run_dir = Path(run_dir)
        calls.append(run_dir)
        (run_dir / "summary.csv").write_text("fold\n0\n")
        (run_dir / "summary.png").write_bytes(b"png")
        return run_dir / "summary.csv"

    monkeypatch.setattr(run_mod, "summarize", summarize)
    return calls


SETS = ("heldout", "pool_b")
MODES = ("none", "always", "conditional")


def test_family_constraint_raises(tmp_path):
    cfg = make_cfg(tmp_path)
    cfg.spec_path = write_spec(tmp_path, judge_model="openai/gpt-judge")
    with pytest.raises(ValueError, match="family"):
        run_experiment(cfg, llm=raising_llm, eval_fn=StubEval())
    cfg.spec_path = write_spec(tmp_path, judge_model="google/gemini-judge")
    with pytest.raises(ValueError, match="family"):
        run_experiment(cfg, llm=raising_llm, eval_fn=StubEval())
    cfg.spec_path = write_spec(tmp_path, judge_model="openrouter/openai/gpt-judge")
    with pytest.raises(ValueError, match="family"):
        run_experiment(cfg, llm=raising_llm, eval_fn=StubEval())
    cfg.spec_path = write_spec(tmp_path, pool_b_generator_model="openai/gpt-test")
    with pytest.raises(ValueError, match="pool_b_generator_model"):
        run_experiment(cfg, llm=raising_llm, eval_fn=StubEval())
    assert not (tmp_path / "run" / "config.json").exists()


def test_behavior_layer_sets():
    assert behavior_layer_sets(2) == [[0]]
    assert behavior_layer_sets(1) == [[0]]
    # 32 layers: middle third = 10..20 (11 layers), windows of 4, stride 2
    assert behavior_layer_sets(32) == [[10, 11, 12, 13], [12, 13, 14, 15], [14, 15, 16, 17], [16, 17, 18, 19]]


def test_full_run_produces_artifacts(tmp_path, fake_summary):
    cfg = make_cfg(tmp_path)
    ev = StubEval()
    out = run_experiment(cfg, llm=FakeLLM(), eval_fn=ev)
    rd = Path(cfg.run_dir)
    assert out == rd / "summary.csv"
    expected = [
        "config.json", "data/pool_a.jsonl", "data/pool_b.jsonl", "data/behavior.jsonl",
        "data/diversity.json", "folds.json", "acts/pool_a.pt", "acts/pool_b.pt",
        "acts/behavior_pos.pt", "acts/behavior_neg.pt", "behavior_vector.pt",
        "summary.csv", "summary.png",
    ]
    for i in range(2):
        expected += [f"fold_{i}/condition.json", f"fold_{i}/sweep.csv", f"fold_{i}/DONE"]
        expected += [f"fold_{i}/steering/{m}/config.json" for m in MODES]
        expected += [f"fold_{i}/logs/{m}_{s}/stub.marker" for m in MODES for s in SETS]
    missing = [p for p in expected if not (rd / p).exists()]
    assert not missing, missing
    assert not (rd / "data/external.jsonl").exists()  # external=False
    assert not list(rd.rglob("*.tmp"))

    # eval calls: 2 folds x 3 modes x 2 sets, wired as analysis expects
    assert len(ev.calls) == 12
    folds = json.loads((rd / "folds.json").read_text())
    for c in ev.calls:
        assert c["model"] == f"steered/{TINY}"
        assert c["display"] == "none" and c["max_tokens"] == 4
        mode = c["model_args"]["mode"]
        assert c["model_args"]["dtype"] == "float32" and c["model_args"]["device"] == "cpu"
        assert Path(c["model_args"]["steering_dir"]).name == mode
        fold_dir = Path(c["log_dir"]).parent.parent
        fold = int(fold_dir.name.split("_")[1])
        eval_set = Path(c["log_dir"]).name.split("_", 1)[1]
        ids = sorted(s.id for s in c["task"].dataset)
        if eval_set == "heldout":
            assert ids == sorted(folds[fold]["test"])
        else:
            assert len(ids) == 2 * 2 + 1 + 1  # all of pool B
    cond = json.loads((rd / "fold_0/condition.json").read_text())
    assert set(cond) == {"layer", "threshold", "direction", "f1"}
    assert fake_summary == [rd]


def test_resume_skips_completed(tmp_path, fake_summary):
    cfg = make_cfg(tmp_path)
    run_experiment(cfg, llm=FakeLLM(), eval_fn=StubEval())
    rd = Path(cfg.run_dir)
    pool_a = (rd / "data/pool_a.jsonl").read_bytes()
    (rd / "fold_1/DONE").unlink()

    ev = StubEval()
    run_experiment(cfg, llm=raising_llm, eval_fn=ev)
    fold_of = {Path(c["log_dir"]).parent.parent.name for c in ev.calls}
    assert fold_of == {"fold_1"}  # fold 0 not re-evaluated
    assert len(ev.calls) == 6  # fold 1 fully re-evaluated
    assert (rd / "fold_1/DONE").exists()
    assert (rd / "data/pool_a.jsonl").read_bytes() == pool_a
    assert len(fake_summary) == 2  # summary regenerated after the fold re-ran

    # fully complete: nothing re-runs, summary kept
    ev2 = StubEval()
    run_experiment(cfg, llm=raising_llm, eval_fn=ev2)
    assert ev2.calls == [] and len(fake_summary) == 2


def test_failed_eval_raises_and_leaves_fold_incomplete(tmp_path, fake_summary):
    cfg = make_cfg(tmp_path)
    with pytest.raises(RuntimeError, match=r"fold 0.*none.*heldout"):
        run_experiment(cfg, llm=FakeLLM(), eval_fn=StubEval(status="error"))
    assert not (Path(cfg.run_dir) / "fold_0/DONE").exists()
    assert fake_summary == []


def test_judge_error_rate_fails_fold(tmp_path, fake_summary):
    cfg = make_cfg(tmp_path)
    with pytest.raises(RuntimeError, match=r"fold 0.*none.*heldout.*judge error rate 0\.30"):
        run_experiment(cfg, llm=FakeLLM(), eval_fn=StubEval(judge_errors=3, n_samples=10))
    assert not (Path(cfg.run_dir) / "fold_0/DONE").exists()
    assert fake_summary == []


def test_judge_error_rate_at_threshold_passes(tmp_path, fake_summary):
    cfg = make_cfg(tmp_path)
    run_experiment(cfg, llm=FakeLLM(), eval_fn=StubEval(judge_errors=2, n_samples=10))
    assert (Path(cfg.run_dir) / "fold_1/DONE").exists()


def test_pools_deduped_against_spec_examples_and_pool_a(tmp_path, fake_summary, monkeypatch):
    from condsteer.datagen.quality import load_jsonl
    from condsteer.datagen.schema import PromptItem
    from condsteer.spec import load_spec

    real = run_mod.build_pool
    seen = {}

    def spy(spec, pool, llm, **kw):
        seen[pool] = list(kw.get("exclude_texts", ()))
        return real(spec, pool, llm, **kw)

    monkeypatch.setattr(run_mod, "build_pool", spy)
    cfg = make_cfg(tmp_path)
    run_experiment(cfg, llm=FakeLLM(), eval_fn=StubEval())
    c = load_spec(cfg.spec_path).condition
    examples = c.positive_examples + c.negative_examples + c.borderline_examples
    pool_a = [i.text for i in load_jsonl(Path(cfg.run_dir) / "data/pool_a.jsonl", PromptItem)]
    assert seen["A"] == examples
    assert sorted(seen["B"]) == sorted(examples + pool_a)


def test_cached_acts_rejects_non_finite(tmp_path):
    import torch

    bad = torch.zeros(2, 3, 4)
    bad[1, 0, 0] = float("nan")
    with pytest.raises(ValueError, match="non-finite"):
        run_mod._cached_acts(tmp_path / "x.pt", ["a", "b"], lambda: bad)
    assert not (tmp_path / "x.pt").exists()


def test_strength_grid():
    assert run_mod.STRENGTHS == [0.05, 0.1, 0.25, 0.5, 1, 1.5, 2, 3]


def test_sweep_prompts_are_seeded_shuffle_of_train_positives(tmp_path, fake_summary, monkeypatch):
    import random

    import pandas as pd

    from condsteer.datagen.quality import load_jsonl
    from condsteer.datagen.schema import PromptItem

    seen = []

    def fake_select(lm, spec, bvec, prompts, layer_sets, strengths, llm, max_new_tokens):
        seen.append(list(prompts))
        table = pd.DataFrame({"layers": [",".join(map(str, layer_sets[0]))], "strength": [1.0],
                              "rate": [1.0], "coherence": [1.0], "n_judged": [1], "n_errors": [0],
                              "passed": [True]})
        return layer_sets[0], 1.0, table

    monkeypatch.setattr(run_mod, "select_strength", fake_select)
    cfg = make_cfg(tmp_path, seed=3)
    run_experiment(cfg, llm=FakeLLM(), eval_fn=StubEval())
    rd = Path(cfg.run_dir)
    by_id = {i.id: i for i in load_jsonl(rd / "data/pool_a.jsonl", PromptItem)}
    folds = json.loads((rd / "folds.json").read_text())
    for fold, got in zip(folds, seen):
        pos = [by_id[i].text for i in fold["train"] if by_id[i].label == "positive"]
        expected = list(pos)
        random.Random(3).shuffle(expected)
        assert got == expected[: cfg.sweep_n_prompts]
    assert any(got != [by_id[i].text for i in f["train"] if by_id[i].label == "positive"][:3]
               for f, got in zip(folds, seen))


def test_config_mismatch_raises(tmp_path, fake_summary):
    cfg = make_cfg(tmp_path)
    run_experiment(cfg, llm=FakeLLM(), eval_fn=StubEval())
    other = make_cfg(tmp_path, k=3)
    with pytest.raises(ValueError, match="config"):
        run_experiment(other, llm=raising_llm, eval_fn=StubEval())
    # run_dir itself is excluded from the comparison: a moved run dir resumes fine
    moved = tmp_path / "moved"
    Path(cfg.run_dir).rename(moved)
    cfg.run_dir = str(moved)
    ev = StubEval()
    run_experiment(cfg, llm=raising_llm, eval_fn=ev)
    assert ev.calls == []


def test_cli_builds_config(monkeypatch):
    seen = []
    monkeypatch.setattr(run_mod, "run_experiment", lambda cfg: seen.append(cfg) or Path("x"))
    rc = main(["run", "spec.yaml", "--run-dir", "out", "--model", "m/x", "--no-external",
               "--vector-method", "pca", "--k", "3", "--dtype", "float32", "--device", "cpu"])
    assert rc == 0
    [cfg] = seen
    assert cfg == RunConfig(spec_path="spec.yaml", run_dir="out", model="m/x", k=3,
                            vector_method="pca", external=False, dtype="float32", device="cpu")
    main(["run", "s.yaml", "--run-dir", "o"])
    assert seen[1] == RunConfig(spec_path="s.yaml", run_dir="o")


def test_real_inspect_eval_end_to_end(tmp_path, monkeypatch):
    """Real inspect_ai.eval through the steered provider + real summarize, mockllm judge."""
    from inspect_ai import eval as inspect_eval
    from inspect_ai.model._providers.mockllm import MockLLM

    monkeypatch.setattr(MockLLM, "default_output",
                        json.dumps({"exhibits_behavior": True, "coherent": True, "explanation": "ok"}))
    cfg = make_cfg(tmp_path)
    cfg.spec_path = write_spec(tmp_path, judge_model="mockllm/model")
    out = run_experiment(cfg, llm=FakeLLM(), eval_fn=inspect_eval)
    import pandas as pd

    df = pd.read_csv(out)
    assert set(df["mode"]) == set(MODES)
    assert set(df["eval_set"]) == set(SETS)
    assert set(df["fold"]) == {0, 1}
    assert (df["n_judge_errors"] == 0).all()
    assert (Path(cfg.run_dir) / "summary.png").exists()
