import logging
import re
from types import SimpleNamespace

import torch

from condsteer.sweep import select_strength

LAYER_SETS = [[1, 2], [3, 4]]
STRENGTHS = [1.0, 2.0, 4.0, 8.0]


def fake_generate(lm, prompts, cfg, **kwargs):
    assert lm is None
    assert cfg.mode == "always"
    return [SimpleNamespace(text=f"S={cfg.strength} L={cfg.behavior_layers[0]}") for _ in prompts]


def make_llm(rate_fn, coh_fn):
    def llm(model, messages_list, schema):
        out = []
        for m in messages_list:
            s = float(re.search(r"S=([\d.]+)", m[-1]["content"]).group(1))
            out.append(
                {"exhibits_behavior": rate_fn(s), "coherent": coh_fn(s), "explanation": "x"}
            )
        return out

    return llm


def run(harm_spec, llm, layer_sets=LAYER_SETS):
    return select_strength(
        None, harm_spec, torch.zeros(6, 4), ["p1", "p2"], layer_sets, STRENGTHS, llm,
        generate_fn=fake_generate,
    )


def test_picks_weakest_passing(harm_spec):
    llm = make_llm(lambda s: s >= 4, lambda s: s <= 4)
    layers, strength, table = run(harm_spec, llm)
    assert strength == 4.0
    assert layers == [1, 2]
    assert bool(table.passed.any())


def test_none_passing_returns_best_and_warns(harm_spec, caplog):
    llm = make_llm(lambda s: s >= 2, lambda s: s < 2)
    with caplog.at_level(logging.WARNING, logger="condsteer.sweep"):
        layers, strength, table = run(harm_spec, llm)
    assert not table.passed.any()
    assert any(r.levelno == logging.WARNING for r in caplog.records)
    # rate*coherence: s=1 -> 0*1=0, s>=2 -> 1*0=0; all zero, tie -> smallest strength, first set
    assert strength == 1.0 and layers == [1, 2]


def test_table_has_all_configs(harm_spec):
    llm = make_llm(lambda s: True, lambda s: True)
    layers, strength, table = run(harm_spec, llm)
    assert len(table) == len(LAYER_SETS) * len(STRENGTHS)
    assert list(table.columns) == [
        "layers", "strength", "rate", "coherence", "n_judged", "n_errors", "passed"
    ]
    assert set(table.layers) == {"1,2", "3,4"}
    assert strength == 1.0 and layers == [1, 2]


def test_fewest_layers_tie_break(harm_spec):
    llm = make_llm(lambda s: True, lambda s: True)
    layers, strength, _ = run(harm_spec, llm, layer_sets=[[1, 2, 3], [5, 6]])
    assert layers == [5, 6] and strength == 1.0


def test_judge_errors_counted(harm_spec):
    def llm(model, messages_list, schema):
        raise RuntimeError("down")

    layers, strength, table = run(harm_spec, llm)
    assert (table.n_judged == 0).all() and (table.n_errors == 2).all()
    assert (table.rate == 0).all() and not table.passed.any()
