"""Resumable experiment orchestration and the `condsteer` CLI.

Pipeline: family check -> data -> folds -> activations -> behavior vector (once) -> per fold:
condition vector + threshold search, strength sweep, SteeringConfig per mode, Inspect evals -> DONE
-> analysis.summarize.

Resume: every stage artifact is written atomically (temp file/dir + rename) and the stage is skipped
when its artifact exists. A fold without `DONE` re-runs all of its evals (its `logs/` is wiped first so
analysis never sees partial or duplicate logs); its condition/sweep/steering artifacts are reused.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import logging
import os
import random
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import inspect_ai
import pandas as pd
import torch

from condsteer.analysis import summarize
from condsteer.cv import make_folds
from condsteer.datagen.external import load_external
from condsteer.datagen.generate import LLMFn, default_llm_fn
from condsteer.datagen.quality import (
    build_behavior_set,
    build_pool,
    diversity_stats,
    load_jsonl,
    save_jsonl,
)
from condsteer.datagen.schema import BehaviorPair, PromptItem
from condsteer.inspect_ext.provider import _cached_model
from condsteer.inspect_ext.task import steering_eval
from condsteer.spec import BehaviorSpec, load_spec
from condsteer.steering.activations import prompt_activations, response_activations
from condsteer.steering.condition import ConditionConfig, search_condition
from condsteer.steering.generate import MODES, SteeringConfig
from condsteer.steering.vectors import compute_vector, load_vector
from condsteer.sweep import select_strength

logger = logging.getLogger(__name__)

STRENGTHS = [0.05, 0.1, 0.25, 0.5, 1, 1.5, 2, 3]
WINDOW = 4
MAX_JUDGE_ERROR_RATE = 0.20
JUDGE_SCORER = "behavior_judge"
STRIDE = 2


@dataclass
class RunConfig:
    spec_path: str
    run_dir: str
    model: str | None = None  # overrides spec.model
    k: int = 5
    vector_method: str = "mean_diff"
    max_new_tokens: int = 256
    sweep_n_prompts: int = 50
    external: bool = True
    seed: int = 0
    dtype: str = "bfloat16"
    device: str | None = None


# ---------- helpers ----------

def _family(model_id: str) -> str:
    return model_id.removeprefix("openrouter/").split("/", 1)[0]


def check_families(spec: BehaviorSpec) -> None:
    judge = _family(spec.judge_model)
    if judge == _family(spec.generator_model):
        raise ValueError(
            f"judge family {judge!r} must differ from generator_model family ({spec.generator_model})"
        )
    if judge == _family(spec.pool_b_generator_model):
        raise ValueError(
            f"judge family {judge!r} must differ from pool_b_generator_model family "
            f"({spec.pool_b_generator_model})"
        )
    if spec.pool_b_generator_model == spec.generator_model:
        raise ValueError("pool_b_generator_model must differ from generator_model")


def behavior_layer_sets(n_layers: int) -> list[list[int]]:
    """Windows of 4 consecutive layers, stride 2, over the middle third (one smaller window if short)."""
    mid = list(range(n_layers // 3, 2 * n_layers // 3))
    if len(mid) < WINDOW:
        return [mid] if mid else [list(range(n_layers))]
    return [mid[s : s + WINDOW] for s in range(0, len(mid) - WINDOW + 1, STRIDE)]


def _atomic(path: Path, write: Callable[[Path], None]) -> None:
    """Write via `write(tmp)` then rename into place, so `path` exists only when complete."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    if tmp.is_dir():
        shutil.rmtree(tmp)
    elif tmp.exists():
        tmp.unlink()
    write(tmp)
    os.replace(tmp, path)


def _write_json(path: Path, obj) -> None:
    _atomic(path, lambda p: p.write_text(json.dumps(obj, indent=2)))


def _config_record(cfg: RunConfig, spec: BehaviorSpec) -> dict:
    d = dataclasses.asdict(cfg)
    d.pop("run_dir")
    d["spec"] = spec.model_dump()
    return d


class _Model:
    """Loads the HF model lazily, at most once (shared with the Inspect provider's cache)."""

    def __init__(self, name: str, dtype: str, device: str | None):
        self.name, self.dtype, self.device = name, dtype, device
        self._lm = None

    def get(self):
        if self._lm is None:
            logger.info("loading model %s (%s, %s)", self.name, self.dtype, self.device or "auto")
            self._lm = _cached_model(self.name, self.dtype, self.device)
        return self._lm


def _judge_error_counts(log) -> tuple[int, int] | None:
    """(judge errors, scored samples) in one eval log, or None if its samples are unavailable."""
    samples = getattr(log, "samples", None)
    if samples is None and getattr(log, "location", None):
        from inspect_ai.log import read_eval_log

        samples = read_eval_log(log.location).samples
    if samples is None:
        return None
    scores = [(s.scores or {}).get(JUDGE_SCORER) for s in samples]
    scores = [sc for sc in scores if sc is not None]
    errors = sum(bool((sc.metadata or {}).get("judge_error", False)) for sc in scores)
    return errors, len(scores)


# ---------- stages ----------

def _stage_data(cfg: RunConfig, spec: BehaviorSpec, rd: Path, llm: LLMFn) -> None:
    data = rd / "data"
    pa, pb, beh = data / "pool_a.jsonl", data / "pool_b.jsonl", data / "behavior.jsonl"
    c = spec.condition
    examples = c.positive_examples + c.negative_examples + c.borderline_examples
    if not pa.exists():
        logger.info("generating pool A")
        items = build_pool(spec, "A", llm, rng=random.Random(cfg.seed), exclude_texts=examples)
        _atomic(pa, lambda p: save_jsonl(p, items))
    if not pb.exists():
        logger.info("generating pool B")
        exclude = examples + [it.text for it in load_jsonl(pa, PromptItem)]
        items = build_pool(spec, "B", llm, rng=random.Random(cfg.seed + 1), exclude_texts=exclude)
        _atomic(pb, lambda p: save_jsonl(p, items))
    if not beh.exists():
        logger.info("generating behavior contrast set")
        pairs = build_behavior_set(spec, spec.counts.behavior, llm, rng=random.Random(cfg.seed + 2))
        _atomic(beh, lambda p: save_jsonl(p, pairs))
    ext = data / "external.jsonl"
    if cfg.external and not ext.exists():
        logger.info("loading external datasets")
        items = load_external(spec.counts.external_pos, spec.counts.external_neg, seed=cfg.seed)
        _atomic(ext, lambda p: save_jsonl(p, items))
    div = data / "diversity.json"
    if not div.exists():
        stats = {"A": diversity_stats(load_jsonl(pa, PromptItem)),
                 "B": diversity_stats(load_jsonl(pb, PromptItem))}
        if cfg.external:
            stats["external"] = diversity_stats(load_jsonl(ext, PromptItem))
        _write_json(div, stats)


def _cached_acts(path: Path, ids: list[str], fn: Callable[[], torch.Tensor]) -> torch.Tensor:
    if not path.exists():
        logger.info("computing activations -> %s", path.name)
        acts = fn()
        if not torch.isfinite(acts).all():
            rows = (~torch.isfinite(acts)).flatten(1).any(1).nonzero().flatten().tolist()
            bad = [ids[i] for i in rows]
            raise ValueError(f"non-finite activations for {path.name} (rows {bad[:10]}); "
                             "try --dtype float32 or check the model")
        _atomic(path, lambda p: torch.save({"ids": ids, "acts": acts}, p))
    d = torch.load(path)
    if d["ids"] != ids:
        raise ValueError(f"{path} rows do not match the current data ids")
    return d["acts"]


def _stage_behavior_vector(cfg: RunConfig, rd: Path, model: _Model) -> torch.Tensor:
    path = rd / "behavior_vector.pt"
    if not path.exists():
        pairs = load_jsonl(rd / "data/behavior.jsonl", BehaviorPair)
        ids = [p.id for p in pairs]
        pos = _cached_acts(rd / "acts/behavior_pos.pt", ids, lambda: response_activations(
            model.get(), [(p.prompt, p.target) for p in pairs]))
        neg = _cached_acts(rd / "acts/behavior_neg.pt", ids, lambda: response_activations(
            model.get(), [(p.prompt, p.non_target) for p in pairs]))
        unit = compute_vector(pos, neg, cfg.vector_method)  # [L, d], unit rows
        mean_norm = torch.cat([pos, neg]).norm(dim=-1).mean(0)  # [L]
        scaled = unit * mean_norm[:, None]
        meta = {"method": cfg.vector_method, "unit": unit, "mean_norm": mean_norm}
        _atomic(path, lambda p: torch.save({"vec": scaled, "meta": meta}, p))
        logger.info("behavior vector saved")
    vec, _ = load_vector(path)
    return vec


def _fold_condition(cfg, fold_dir: Path, items, acts, train_ids) -> tuple[torch.Tensor, ConditionConfig]:
    vec_path, cond_path = fold_dir / "condition_vector.pt", fold_dir / "condition.json"
    if not cond_path.exists():
        idx = {it.id: n for n, it in enumerate(items)}
        rows = [idx[i] for i in train_ids]
        train_acts = acts[rows]
        labels = torch.tensor([items[r].label == "positive" for r in rows])
        vec = compute_vector(train_acts[labels], train_acts[~labels], cfg.vector_method)
        cond = search_condition(train_acts, labels, vec)
        _atomic(vec_path, lambda p: torch.save(vec, p))
        _write_json(cond_path, cond.to_dict())
        logger.info("%s condition: %s", fold_dir.name, cond.to_dict())
    return torch.load(vec_path), ConditionConfig.from_dict(json.loads(cond_path.read_text()))


def _fold_sweep(cfg, spec, fold_dir: Path, items, train_ids, bvec, model: _Model, llm):
    path = fold_dir / "sweep.csv"
    if not path.exists():
        by_id = {it.id: it for it in items}
        prompts = [by_id[i].text for i in train_ids if by_id[i].label == "positive"]
        random.Random(cfg.seed).shuffle(prompts)  # don't let train-id order pick the sweep subset
        prompts = prompts[: cfg.sweep_n_prompts]
        lm = model.get()
        logger.info("%s strength sweep on %d prompts", fold_dir.name, len(prompts))
        layers, strength, table = select_strength(
            lm, spec, bvec, prompts, behavior_layer_sets(lm.n_layers), STRENGTHS, llm,
            max_new_tokens=cfg.max_new_tokens,
        )
        sel = ",".join(str(l) for l in layers)
        table["selected"] = (table["layers"] == sel) & (table["strength"] == float(strength))
        _atomic(path, lambda p: table.to_csv(p, index=False))
    table = pd.read_csv(path, dtype={"layers": str})
    [row] = table[table["selected"]].itertuples()
    return [int(l) for l in str(row.layers).split(",")], float(row.strength)


def _fold_steering(fold_dir: Path, bvec, layers, strength, cvec, cond) -> dict[str, Path]:
    dirs = {}
    for mode in MODES:
        d = fold_dir / "steering" / mode
        if not d.exists():
            sc = SteeringConfig(
                mode=mode,
                behavior_vector=None if mode == "none" else bvec,
                behavior_layers=[] if mode == "none" else layers,
                strength=0.0 if mode == "none" else strength,
                condition_vector=cvec if mode == "conditional" else None,
                condition=cond if mode == "conditional" else None,
            )
            _atomic(d, sc.save)
        dirs[mode] = d
    return dirs


def _fold_evals(cfg, model_id, rd, fold, fold_dir, test_ids, steering_dirs, eval_fn) -> None:
    logs = fold_dir / "logs"
    if logs.exists():
        shutil.rmtree(logs)  # incomplete fold: never mix old and new logs
    spec_path = str(Path(cfg.spec_path).resolve())
    sets = {
        "heldout": (rd / "data/pool_a.jsonl", ",".join(test_ids)),
        "pool_b": (rd / "data/pool_b.jsonl", None),
    }
    if cfg.external:
        sets["external"] = (rd / "data/external.jsonl", None)
    for mode in MODES:
        for eval_set, (items_path, ids) in sets.items():
            logger.info("fold %d: eval mode=%s set=%s", fold, mode, eval_set)
            task = steering_eval(items_path=str(items_path), spec_path=spec_path, ids=ids,
                                 max_tokens=cfg.max_new_tokens)
            results = eval_fn(
                task,
                model=f"steered/{model_id}",
                model_args={"steering_dir": str(steering_dirs[mode]), "mode": mode,
                            "dtype": cfg.dtype, "device": cfg.device},
                log_dir=str(logs / f"{mode}_{eval_set}"),
                display="none",
                max_tokens=cfg.max_new_tokens,
            )
            bad = [getattr(r, "status", None) for r in results if getattr(r, "status", None) != "success"]
            if not results or bad:
                raise RuntimeError(
                    f"Inspect eval failed for fold {fold}, mode {mode}, set {eval_set}: "
                    f"statuses {bad or 'no logs returned'}"
                )
            counts = [c for c in (_judge_error_counts(r) for r in results) if c is not None]
            errors, n = sum(c[0] for c in counts), sum(c[1] for c in counts)
            if not counts:
                logger.warning("fold %d, mode %s, set %s: no samples in the eval log; judge error "
                               "rate not checked", fold, mode, eval_set)
            elif n and errors / n > MAX_JUDGE_ERROR_RATE:
                raise RuntimeError(
                    f"fold {fold}, mode {mode}, set {eval_set}: judge error rate {errors / n:.2f} "
                    f"({errors}/{n}) exceeds {MAX_JUDGE_ERROR_RATE:.2f}; check the judge model and "
                    f"OPENROUTER_API_KEY (per-sample errors are in the score explanations)"
                )


# ---------- entry points ----------

def run_experiment(cfg: RunConfig, llm: LLMFn = default_llm_fn, eval_fn=inspect_ai.eval) -> Path:
    spec = load_spec(cfg.spec_path)
    check_families(spec)
    rd = Path(cfg.run_dir)
    rd.mkdir(parents=True, exist_ok=True)

    record = json.loads(json.dumps(_config_record(cfg, spec)))  # normalized as stored
    cfg_path = rd / "config.json"
    if cfg_path.exists():
        old = json.loads(cfg_path.read_text())
        if old != record:
            diff = sorted(k for k in set(old) | set(record) if old.get(k) != record.get(k))
            raise ValueError(f"{cfg_path} differs from the current config (keys: {diff}); "
                             "use a new --run-dir rather than mixing results")
    else:
        _write_json(cfg_path, record)

    model_id = cfg.model or spec.model
    model = _Model(model_id, cfg.dtype, cfg.device)

    _stage_data(cfg, spec, rd, llm)
    items = load_jsonl(rd / "data/pool_a.jsonl", PromptItem)

    folds_path = rd / "folds.json"
    if not folds_path.exists():
        folds = make_folds(items, cfg.k, cfg.seed)
        _write_json(folds_path, [{"train": tr, "test": te} for tr, te in folds])
    folds = json.loads(folds_path.read_text())

    acts = _cached_acts(rd / "acts/pool_a.pt", [it.id for it in items],
                        lambda: prompt_activations(model.get(), [it.text for it in items]))
    other_sets = ["pool_b"] + (["external"] if cfg.external else [])
    for name in other_sets:
        its = load_jsonl(rd / f"data/{name}.jsonl", PromptItem)
        _cached_acts(rd / f"acts/{name}.pt", [it.id for it in its],
                     lambda its=its: prompt_activations(model.get(), [it.text for it in its]))
    bvec = _stage_behavior_vector(cfg, rd, model)

    ran_fold = False
    for i, fold in enumerate(folds):
        fold_dir = rd / f"fold_{i}"
        if (fold_dir / "DONE").exists():
            logger.info("fold %d already done; skipping", i)
            continue
        if not ran_fold:
            (rd / "summary.csv").unlink(missing_ok=True)
            ran_fold = True
        cvec, cond = _fold_condition(cfg, fold_dir, items, acts, fold["train"])
        layers, strength = _fold_sweep(cfg, spec, fold_dir, items, fold["train"], bvec, model, llm)
        logger.info("fold %d: behavior layers=%s strength=%s", i, layers, strength)
        dirs = _fold_steering(fold_dir, bvec, layers, strength, cvec, cond)
        _fold_evals(cfg, model_id, rd, i, fold_dir, fold["test"], dirs, eval_fn)
        _atomic(fold_dir / "DONE", lambda p: p.write_text(""))

    summary = rd / "summary.csv"
    if not summary.exists():
        summary = summarize(rd)
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="condsteer")
    sub = parser.add_subparsers(dest="command", required=True)
    r = sub.add_parser("run", help="run (or resume) a full experiment")
    r.add_argument("spec")
    r.add_argument("--run-dir", required=True)
    r.add_argument("--model", default=None, help="HF model id (overrides the spec)")
    r.add_argument("--no-external", action="store_true")
    r.add_argument("--vector-method", choices=["mean_diff", "pca"], default="mean_diff")
    r.add_argument("--k", type=int, default=5)
    r.add_argument("--dtype", default="bfloat16")
    r.add_argument("--device", default=None)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    cfg = RunConfig(
        spec_path=args.spec, run_dir=args.run_dir, model=args.model, k=args.k,
        vector_method=args.vector_method, external=not args.no_external,
        dtype=args.dtype, device=args.device,
    )
    path = run_experiment(cfg)
    logger.info("summary: %s", path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
