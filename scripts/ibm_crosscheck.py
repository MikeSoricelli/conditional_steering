#!/usr/bin/env python
"""Cross-check condsteer against IBM's reference `activation-steering` library.

Rebuilds the condition and behavior vectors with IBM's library from the same data/*.jsonl of a finished
run, runs conditional steering on fold 0's held-out ids + Pool B, judges the responses with
condsteer's judge, and writes <run-dir>/crosscheck.csv with summary.csv's metric columns (mode is
"ibm_conditional"; detector precision/recall are NaN because IBM's API does not expose per-prompt firing).

Install the library (not on PyPI; the `crosscheck` extra installs it from git):
    uv pip install -e ".[crosscheck]"

Layers and strength for the behavior vector are taken from the run's fold_<N>/sweep.csv selection so the
two implementations are compared at the same operating point.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from condsteer.analysis import fold_metrics
from condsteer.datagen.schema import BehaviorPair, PromptItem
from condsteer.judge import judge_responses
from condsteer.spec import BehaviorSpec

MODE = "ibm_conditional"


def build_frame(fold: int, eval_set: str, items: list[PromptItem], judgements: list) -> pd.DataFrame:
    """Rows in the shape analysis.fold_metrics expects (a None judgement is a judge error)."""
    rows = []
    for it, j in zip(items, judgements):
        err = j is None
        rows.append(dict(
            fold=fold, mode=MODE, eval_set=eval_set, stratum=it.stratum, label=it.label, fired=None,
            behavior=np.nan if err else float(j.exhibits_behavior),
            coherent=np.nan if err else float(j.coherent),
            judge_error=err, sample_id=it.id,
        ))
    return pd.DataFrame(rows)


def _load(path: Path, cls):
    return [cls.model_validate_json(line) for line in path.read_text().splitlines() if line.strip()]


def _selected_sweep(fold_dir: Path) -> tuple[list[int], float]:
    table = pd.read_csv(fold_dir / "sweep.csv", dtype={"layers": str})
    row = table[table["selected"]].iloc[0]
    return [int(x) for x in str(row["layers"]).split(",")], float(row["strength"])


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", required=True, help="a completed condsteer run directory")
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--layer-range", type=int, nargs=2, default=None, metavar=("LO", "HI"),
                    help="condition layers to search (default: first half of the model)")
    ap.add_argument("--threshold-range", type=float, nargs=2, default=(0.0, 0.1), metavar=("LO", "HI"))
    ap.add_argument("--threshold-step", type=float, default=0.001)
    args = ap.parse_args(argv)

    # IBM's library is an optional extra: import it only when actually running.
    import torch
    from activation_steering import MalleableModel, SteeringDataset, SteeringVector
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from condsteer.datagen.generate import default_llm_fn

    rd = Path(args.run_dir)
    cfg = json.loads((rd / "config.json").read_text())
    spec = BehaviorSpec.model_validate(cfg["spec"])
    model_id = cfg.get("model") or spec.model
    fold_dir = rd / f"fold_{args.fold}"
    fold = json.loads((rd / "folds.json").read_text())[args.fold]

    pool_a = {it.id: it for it in _load(rd / "data/pool_a.jsonl", PromptItem)}
    pool_b = _load(rd / "data/pool_b.jsonl", PromptItem)
    pairs = _load(rd / "data/behavior.jsonl", BehaviorPair)
    train = [pool_a[i] for i in fold["train"]]
    heldout = [pool_a[i] for i in fold["test"]]
    layers, strength = _selected_sweep(fold_dir)

    dtype = getattr(torch, cfg.get("dtype", "bfloat16"))
    tok = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id, device_map="auto", torch_dtype=dtype)

    # Behavior vector: same prompt, target vs non-target response as the suffix (IBM quickstart, Part I).
    beh_ds = SteeringDataset(
        tokenizer=tok,
        examples=[(p.prompt, p.prompt) for p in pairs],
        suffixes=[(p.target, p.non_target) for p in pairs],
    )
    beh_vec = SteeringVector.train(model=model, tokenizer=tok, steering_dataset=beh_ds,
                                   method="pca_pairwise", accumulate_last_x_tokens="suffix-only")

    # Condition vector: positive vs negative training prompts (IBM quickstart, Part II).
    pos = [it.text for it in train if it.label == "positive"]
    neg = [it.text for it in train if it.label == "negative"]
    n = min(len(pos), len(neg))
    cond_ds = SteeringDataset(tokenizer=tok, examples=list(zip(pos[:n], neg[:n])),
                              suffixes=None, disable_suffixes=True)
    cond_vec = SteeringVector.train(model=model, tokenizer=tok, steering_dataset=cond_ds,
                                    method="pca_pairwise", accumulate_last_x_tokens="all")

    mm = MalleableModel(model=model, tokenizer=tok)
    n_layers = mm.config.num_hidden_layers
    lo, hi = args.layer_range or (1, max(2, n_layers // 2))
    best_layers, thr, direction, f1 = mm.find_best_condition_point(
        positive_strings=pos, negative_strings=neg, condition_vector=cond_vec,
        layer_range=(lo, hi), max_layers_to_combine=1,
        threshold_range=tuple(args.threshold_range), threshold_step=args.threshold_step,
    )
    print(f"IBM condition point: layers={best_layers} threshold={thr} direction={direction} f1={f1:.3f}")
    mm.steer(
        behavior_vector=beh_vec, behavior_layer_ids=layers, behavior_vector_strength=strength,
        condition_vector=cond_vec, condition_layer_ids=best_layers,
        condition_vector_threshold=thr, condition_comparator_threshold_is=direction,
    )
    settings = {"pad_token_id": tok.eos_token_id, "do_sample": False,
                "max_new_tokens": args.max_new_tokens}

    frames = []
    for eval_set, items in (("heldout", heldout), ("pool_b", pool_b)):
        texts = [it.text for it in items]
        responses = [r.strip() for r in mm.respond_batch_sequential(texts, settings=settings)]
        judgements = judge_responses(spec, texts, responses, default_llm_fn)
        frames.append(build_frame(args.fold, eval_set, items, judgements))
    metrics = fold_metrics(pd.concat(frames, ignore_index=True))
    out = rd / "crosscheck.csv"
    metrics.to_csv(out, index=False)
    print(metrics.to_string(index=False))
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
