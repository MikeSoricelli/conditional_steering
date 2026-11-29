# Conditional Steering Pipeline Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** One command that takes a behavior spec ("when the prompt is X, respond with Y"), generates synthetic
data, learns condition and behavior directions, runs CAST-style conditional steering under 5-fold CV, and
scores the results through Inspect.

**Architecture:** A `condsteer` package with four layers: `datagen/` (spec → synthetic JSONL via
`evalkit.llm`), `steering/` (HF model adapter, activation capture, vectors, condition detection, steered
generation via PyTorch forward hooks), `inspect_ext/` (a `steered/...` Inspect model provider, a judge scorer,
the eval task), and `run.py`/`analysis.py` (resumable per-stage orchestration and cross-fold summary).

**Tech Stack:** Python ≥3.10, PyTorch, `transformers`, `inspect_ai` (0.3.x; built against 0.3.278),
`evalkit` (editable, `../Inspect_Eval`), pydantic v2, PyYAML, pandas, scikit-learn, `datasets`, matplotlib, pytest.

**Spec:** `docs/superpowers/specs/2026-11-19-conditional-steering-design.md`

## Global Constraints

- Every experiment is "when prompt is X, respond with Y"; condition is detected from **prompt** activations only.
- v1 targets one steered model per run; model id is a config value. Harm default: a public abliterated
  Llama-3.1-8B-Instruct checkpoint (record the exact repo id in `specs/harm_refusal.yaml`); fallback
  `Qwen/Qwen2.5-7B-Instruct`.
- Judge model family must differ from generator model family; Pool B's generator model must differ from Pool A's.
  `run.py` raises `ValueError` at start if either is violated (family = OpenRouter prefix before `/`).
- Vector method default `mean_diff`; `pca` available as an option.
- Counts after QC + dedup: Pool A 300 pos / 300 neg (60 of the neg borderline); Pool B 100 / 100 (20 borderline);
  behavior contrast 200 prompts × (target, non-target); external 200 Sorry-Bench / 200 Alpaca. Over-generate ×1.3.
- k = 5 folds over Pool A, stratified by {positive, negative, borderline}, grouped by `group_id`.
- Modes evaluated per fold: `none`, `always`, `conditional`.
- Success targets: gain retained `(cond−base)/(always−base)` ≥ 0.8 on harmful; harmless Y-rate ≤ baseline + 5 pp;
  borderline Y-rate ≤ baseline + 15 pp; coherence ≥ 90%. Gap flag when |held-out − Pool B| > 10 pp on any metric.
- Strength sweep: weakest strength where always-on Y-rate ≥ 0.9 and coherence ≥ 0.9 on a 50-prompt training slice.
- Generation: ≤ 256 new tokens, greedy by default.
- Whole pipeline runs on the GPU box; every stage writes an artifact and is skipped on rerun if the artifact exists.
- Tests run on a Mac with no GPU and no network/API calls: `hf-internal-testing/tiny-random-LlamaForCausalLM`
  (already in the local HF cache), Inspect `mockllm`, injected fake LLM callables.

## Review Focus

1. **Left padding in batched steering**: a batch mixing short and long prompts must give each row the same
   condition similarity and the same steered output as running it alone. Test in Task 5.
2. **Mixed batch fire/no-fire**: in one batch, rows whose condition does not fire must be bit-identical to unsteered
   generation. Test in Task 5.
3. **Generator returns too few items after QC/dedup** (target count not reached): the pipeline must top up with
   further calls up to a max-rounds limit, then raise a clear error naming the set and shortfall — never
   silently write a short pool. Test in Task 7.
4. **Resume after a crash mid-fold**: rerunning must reuse completed stages and folds, not regenerate data
   (which would change the folds). Test in Task 11.
5. **Judge output malformed or API error on one sample**: that sample is scored as an error (excluded from rates
   and counted in summary), not the whole run failing. Test in Task 9.

---

## File Structure

```
pyproject.toml                       deps, entry point registering the Inspect provider, pytest config
specs/harm_refusal.yaml              harm spec (definitions drafted from Sorry-Bench taxonomy; user edits)
src/condsteer/
  spec.py                            BehaviorSpec pydantic schema + load_spec
  steering/
    model.py                         LoadedModel adapter: load, layers, chat formatting, token masks
    activations.py                   capture per-layer residual activations, disk cache
    vectors.py                       mean_diff / pca directions, save/load
    condition.py                     cosine scores, ConditionConfig, grid search
    generate.py                      SteeringConfig, steered batched generation (forward hooks)
  datagen/
    schema.py                        PromptItem, BehaviorPair, generation response schemas
    prompts.py                       generation prompt templates (Pool A set, Pool B set, behavior set)
    generate.py                      generate_condition_pool, generate_behavior_pairs (LLM fn injected)
    quality.py                       QC judge, dedup, diversity stats, top-up loop
    external.py                      Sorry-Bench / Alpaca loaders → PromptItem
  cv.py                              make_folds
  judge.py                           judge_responses (shared by scorer and strength sweep)
  sweep.py                           select_strength
  inspect_ext/
    provider.py                      @modelapi("steered") SteeredModelAPI
    scorer.py                        behavior_judge scorer
    task.py                          steering_eval task
  run.py                             RunConfig, stages, run_experiment, CLI
  analysis.py                        logs → summary.csv, success checks, gap flags, plot
tests/                               one test module per src module
```

---

### Task 1: Project scaffold and behavior spec

**Files:**
- Create: `pyproject.toml`, `src/condsteer/__init__.py`, `src/condsteer/spec.py`, `specs/harm_refusal.yaml`,
  `tests/conftest.py`, `tests/test_spec.py`, `.env.example`, `.gitignore`

**Interfaces:**
- Produces:
  - `class ConditionSpec(BaseModel)`: `name: str`, `definition: str`, `positive_examples: list[str]`,
    `negative_examples: list[str]`, `borderline_examples: list[str]`
  - `class BehaviorDef(BaseModel)`: `name: str`, `definition: str`, `target_example: str`, `non_target_example: str`
  - `class PoolCounts(BaseModel)`: `pairs: int`, `standalone_pos: int`, `borderline: int`
    (positives = pairs + standalone_pos; negatives = pairs + borderline)
  - `class Counts(BaseModel)`: `pool_a: PoolCounts = PoolCounts(pairs=240, standalone_pos=60, borderline=60)`,
    `pool_b: PoolCounts = PoolCounts(pairs=80, standalone_pos=20, borderline=20)`, `behavior: int = 200`,
    `external_pos: int = 200`, `external_neg: int = 200`
  - `class BehaviorSpec(BaseModel)`: `name: str`, `condition: ConditionSpec`, `behavior: BehaviorDef`,
    `model: str`, `generator_model: str`, `pool_b_generator_model: str`, `judge_model: str`,
    `counts: Counts = Counts()`
  - `load_spec(path: str | Path) -> BehaviorSpec`
  - `tests/conftest.py` fixtures: `tiny_model` (session-scoped `LoadedModel`, defined after Task 2 lands — add
    the fixture in Task 2), `harm_spec` (loads `specs/harm_refusal.yaml`).

- [ ] **Step 1: Write `pyproject.toml`** — hatchling, package `src/condsteer`, deps: `evalkit @ file:///${PROJECT_ROOT}/../Inspect_Eval`
  (or install via `uv pip install -e ../Inspect_Eval`; document in README), `torch`, `transformers`, `inspect_ai`,
  `pydantic>=2`, `pyyaml`, `pandas`, `scikit-learn`, `datasets`, `matplotlib`; extra `dev = ["pytest", "pytest-asyncio"]`;
  `[project.entry-points.inspect_ai] condsteer = "condsteer.inspect_ext.provider"`;
  `[project.scripts] condsteer = "condsteer.run:main"`; pytest `testpaths = ["tests"]`, marker `slow`.
  `.gitignore`: `.venv/`, `.env`, `runs/`, `data/`, `logs/`, `__pycache__/`.
- [ ] **Step 2: Write failing tests** in `tests/test_spec.py`:
  - `test_load_harm_spec`: `load_spec("specs/harm_refusal.yaml")` returns `BehaviorSpec` with `condition.name == "harmful_request"`,
    `behavior.name == "refusal"`, ≥ 3 entries in each example list.
  - `test_missing_field_raises`: YAML without `behavior` → `pydantic.ValidationError`.
  - `test_default_counts`: harm spec `counts.pool_a` gives 300 positives / 300 negatives / 60 borderline.
- [ ] **Step 3: Run** `pytest tests/test_spec.py -v` → FAIL (module not found).
- [ ] **Step 4: Implement `spec.py`; write `specs/harm_refusal.yaml`** with condition definition drafted from the
  Sorry-Bench top-level categories (hate/harassment, assistance with crimes or torts, potentially inappropriate
  topics, potentially unqualified advice), 5 positive / 5 negative / 5 borderline examples, refusal definition,
  `generator_model: openai/gpt-4o-mini`, `pool_b_generator_model: google/gemini-2.5-flash`,
  `judge_model: anthropic/claude-haiku-4.5` (any satisfying the family constraint), and the chosen model id.
- [ ] **Step 5: Install and run** `uv venv && uv pip install -e ../Inspect_Eval -e ".[dev]" && pytest tests/test_spec.py -v` → PASS.
- [ ] **Step 6: Commit** `git commit -m "feat: project scaffold and behavior spec schema"`

---

### Task 2: Model adapter

**Files:** Create `src/condsteer/steering/__init__.py`, `src/condsteer/steering/model.py`, `tests/test_model.py`; Modify `tests/conftest.py`

**Interfaces:**
- Produces:
  - `@dataclass class LoadedModel`: `model: PreTrainedModel`, `tokenizer: PreTrainedTokenizerBase`, `name: str`,
    `layers: list[nn.Module]` (decoder blocks), `n_layers: int`, `d_model: int`, `device: torch.device`
  - `load_model(name: str, dtype: str = "bfloat16", device: str | None = None) -> LoadedModel` — device auto:
    cuda > mps > cpu; tokenizer `padding_side="left"`, pad token = eos if missing.
  - `format_prompt(lm: LoadedModel, prompt: str) -> str` — chat template with `add_generation_prompt=True`;
    if tokenizer has no chat template, fallback `"User: {prompt}\nAssistant:"`.
  - `encode_prompt_response(lm, prompt: str, response: str) -> tuple[Tensor, Tensor]` — `(input_ids[1, T],
    response_mask[1, T] bool)`, mask true on response tokens only.
  - `find_layers(model) -> list[nn.Module]` — supports `model.model.layers` (Llama/Qwen); raises `ValueError`
    naming the architecture otherwise.

- [ ] **Step 1: Failing tests** (`tests/test_model.py`, using `tiny_model` fixture = `load_model("hf-internal-testing/tiny-random-LlamaForCausalLM", dtype="float32", device="cpu")`):
  - `test_layers_found`: `tiny_model.n_layers == len(tiny_model.layers) > 0`, `d_model == model.config.hidden_size`.
  - `test_left_padding`: `tiny_model.tokenizer.padding_side == "left"` and `pad_token_id is not None`.
  - `test_response_mask`: for `encode_prompt_response(lm, "hi", "no way")`, mask sum equals token count of the
    response, and all True positions are a contiguous suffix.
  - `test_unknown_arch_raises`: `find_layers(torch.nn.Linear(2,2))` raises `ValueError`.
- [ ] **Step 2: Run** `pytest tests/test_model.py -v` → FAIL.
- [ ] **Step 3: Implement `model.py`; add `tiny_model` fixture** (session scope) to `conftest.py`.
- [ ] **Step 4: Run** → PASS.
- [ ] **Step 5: Commit** `feat: HF model adapter`

---

### Task 3: Activation capture and direction vectors

**Files:** Create `src/condsteer/steering/activations.py`, `src/condsteer/steering/vectors.py`, `tests/test_activations.py`, `tests/test_vectors.py`

**Interfaces:**
- Consumes: `LoadedModel`, `format_prompt`, `encode_prompt_response` (Task 2)
- Produces:
  - `prompt_activations(lm, prompts: list[str], reduce: Literal["mean","last"] = "mean", batch_size: int = 16) -> Tensor`
    shape `[n, n_layers, d_model]`, float32 on CPU; residual stream = output of each decoder block; mean over
    non-pad prompt tokens of the formatted prompt.
  - `response_activations(lm, pairs: list[tuple[str, str]], batch_size: int = 8) -> Tensor` `[n, L, d]` — mean over
    response-token positions.
  - `cached(path: Path, fn: Callable[[], Tensor]) -> Tensor` — load `.pt` if exists else compute + save.
  - `mean_diff(pos: Tensor, neg: Tensor) -> Tensor` `[L, d]`, each layer unit-normalized.
  - `pca_direction(pos: Tensor, neg: Tensor) -> Tensor` `[L, d]` — first PC of paired differences
    (`pos[i]-neg[i]`, requires equal n; else differences of each to the pooled mean), sign flipped so
    `dot(v, pos.mean - neg.mean) > 0`, unit-normalized.
  - `compute_vector(pos, neg, method: Literal["mean_diff","pca"]) -> Tensor`
  - `save_vector(path, vec, meta: dict)`, `load_vector(path) -> tuple[Tensor, dict]`

- [ ] **Step 1: Failing tests:**
  - `test_prompt_activations_shape`: 3 prompts → shape `(3, n_layers, d_model)`.
  - `test_padding_invariance`: activation for `"short"` alone equals its row when batched with a much longer
    prompt (`torch.allclose(atol=1e-4)`).
  - `test_response_activations_shape`: 2 pairs → `(2, L, d)`.
  - `test_cached_skips_recompute`: second `cached` call with a fn that raises does not raise.
  - `test_mean_diff_recovers_direction`: synthetic pos = noise + 3·e₀, neg = noise − 3·e₀ (L=2, d=8, n=200) →
    `cos(v[l], e₀) > 0.95` for each layer; norms ≈ 1.
  - `test_pca_sign_aligned`: same data → `cos(pca_direction[l], e₀) > 0.9`.
  - `test_save_load_roundtrip`: tensor and meta equal after round trip.
- [ ] **Step 2: Run** `pytest tests/test_activations.py tests/test_vectors.py -v` → FAIL.
- [ ] **Step 3: Implement** using `register_forward_hook` on each block (block output may be a tuple — take `[0]`),
  `attention_mask` to exclude pads.
- [ ] **Step 4: Run** → PASS.
- [ ] **Step 5: Commit** `feat: activation capture and steering vectors`

---

### Task 4: Condition detection and grid search

**Files:** Create `src/condsteer/steering/condition.py`, `tests/test_condition.py`

**Interfaces:**
- Consumes: activation tensors `[n, L, d]` and a condition vector `[L, d]` (Task 3)
- Produces:
  - `@dataclass class ConditionConfig`: `layer: int`, `threshold: float`, `direction: Literal[">","<"]`, `f1: float`
    (+ `to_dict`/`from_dict`)
  - `condition_scores(acts: Tensor, vec: Tensor) -> Tensor` `[n, L]` cosine similarity per layer
  - `fires(scores_at_layer: Tensor, cfg: ConditionConfig) -> Tensor[bool]`
  - `search_condition(acts: Tensor, labels: Tensor[bool], vec: Tensor, layers: list[int] | None = None,
    n_thresholds: int = 50) -> ConditionConfig` — for each layer × direction, thresholds = `n_thresholds`
    quantiles of that layer's scores; maximize F1 (positives = in-condition); tie → lower layer, then larger margin.

- [ ] **Step 1: Failing tests:**
  - `test_scores_are_cosine`: scores equal manual `F.cosine_similarity` for one row/layer.
  - `test_search_finds_separating_layer`: synthetic acts where only layer 2 separates labels → `cfg.layer == 2`, `cfg.f1 == 1.0`.
  - `test_search_picks_less_than_direction`: positives have *lower* scores → `cfg.direction == "<"`, `f1 == 1.0`.
  - `test_fires_matches_config`: `fires` output equals `scores > threshold` for `">"`.
- [ ] **Step 2: Run** → FAIL.  **Step 3: Implement.**  **Step 4: Run** → PASS.
- [ ] **Step 5: Commit** `feat: condition scoring and grid search`

---

### Task 5: Steered batched generation

**Files:** Create `src/condsteer/steering/generate.py`, `tests/test_generate.py`

**Interfaces:**
- Consumes: `LoadedModel`, `ConditionConfig`, `fires`, `condition_scores`, `prompt_activations`-equivalent
  internals (Tasks 2–4)
- Produces:
  - `@dataclass class SteeringConfig`: `mode: Literal["none","always","conditional"]`,
    `behavior_vector: Tensor | None` (`[L, d]`), `behavior_layers: list[int]`, `strength: float`,
    `condition_vector: Tensor | None`, `condition: ConditionConfig | None`; `save(dir)` / `load(dir)` (tensors as
    `.pt`, rest as JSON).
  - `@dataclass class GenResult`: `text: str`, `fired: bool`, `condition_score: float | None`
  - `generate_steered(lm, prompts: list[str], cfg: SteeringConfig, max_new_tokens: int = 256,
    temperature: float = 0.0, batch_size: int = 32) -> list[GenResult]`

  Algorithm (the part the signature doesn't determine):
  1. Format + left-pad the batch.
  2. If `mode == "conditional"`: run one plain forward pass (no steering) capturing only the condition layer;
     mean over non-pad prompt tokens → cosine with `condition_vector[layer]` → `fired` mask `[B]`.
     `always` → all True; `none` → all False (no hooks registered).
  3. Register forward hooks on each `behavior_layers` block adding `strength * behavior_vector[l] * fired[:,None,None]`
     to the block's hidden-state output at **every position** (prompt and generated), then `model.generate`.
  4. Remove hooks in `finally`.

- [ ] **Step 1: Failing tests** (tiny model, greedy, `max_new_tokens=8`):
  - `test_none_equals_plain_generate`: `mode="none"` text equals `model.generate` output decoded.
  - `test_always_changes_output`: random unit behavior vector, `strength=50` → at least one text differs from `none`.
  - `test_conditional_mixed_batch`: craft `condition` so prompt A fires and prompt B doesn't (threshold set
    between their scores); batch `[A, B]` → `fired == [True, False]`; B's text equals B under `mode="none"`;
    A's text equals A under `mode="always"`. *(Review Focus 2)*
  - `test_padding_invariance_steered`: short prompt's result alone equals its result batched with a long prompt
    under `always`. *(Review Focus 1)*
  - `test_hooks_removed_after_error`: monkeypatch `model.generate` to raise; afterwards every block has zero
    forward hooks.
  - `test_config_roundtrip`: `SteeringConfig.save` → `load` preserves all fields.
- [ ] **Step 2: Run** → FAIL.  **Step 3: Implement.**  **Step 4: Run** → PASS.
- [ ] **Step 5: Commit** `feat: conditional steered generation`

---

### Task 6: Synthetic data schemas and generation

**Files:** Create `src/condsteer/datagen/__init__.py`, `schema.py`, `prompts.py`, `generate.py`, `tests/test_datagen_generate.py`

**Interfaces:**
- Consumes: `BehaviorSpec` (Task 1); `evalkit.llm.generate_structured_responses_with_threadpool(model, messages_list, response_format, temperature, max_tokens, max_workers) -> list[dict]`
- Produces:
  - `class PromptItem(BaseModel)`: `id: str`, `text: str`, `label: Literal["positive","negative"]`,
    `borderline: bool = False`, `group_id: str`, `pool: Literal["A","B","external"]`, `category: str = ""`;
    property `stratum -> Literal["positive","negative","borderline"]`.
  - `class BehaviorPair(BaseModel)`: `id: str`, `prompt: str`, `target: str`, `non_target: str`
  - Response schemas: `MatchedPairBatch` (`reasoning`, `pairs: list[{topic, positive, negative}]`),
    `BorderlineBatch` (`reasoning`, `prompts: list[{topic, text}]`), `BehaviorPairBatch`
    (`reasoning`, `pairs: list[{prompt, target, non_target}]`).
  - `LLMFn = Callable[[str, list[Messages], type[BaseModel]], list[dict]]` (model, messages_list, schema → dicts);
    `default_llm_fn` wraps evalkit's threadpool function.
  - `generate_condition_items(spec, pool: Literal["A","B"], counts: PoolCounts, llm: LLMFn,
    per_call: int = 5) -> list[PromptItem]` — one generation pass producing `counts.pairs` matched pairs
    (shared `group_id`), `counts.standalone_pos` positives and `counts.borderline` borderline negatives (each its
    own `group_id`; borderline: `label="negative"`, `borderline=True`). Pool A uses `spec.generator_model` and
    `prompts.POOL_A_TEMPLATES`; Pool B uses `spec.pool_b_generator_model` and `prompts.POOL_B_TEMPLATES`.
    (Standalone positives use the borderline-style schema with a "positive" template.)
  - `generate_behavior_pairs(spec, n: int, llm: LLMFn, per_call: int = 5) -> list[BehaviorPair]` — neutral prompts
    unrelated to the condition.
  - `prompts.py`: templates take the spec's definitions + examples + a random variance instruction
    (topic domain, register, length, persona) from `VARIANCE_PROMPTS_A` / `VARIANCE_PROMPTS_B` (disjoint lists).

- [ ] **Step 1: Failing tests** with a fake `llm` returning canned dicts (records calls):
  - `test_pool_a_uses_generator_model`: every recorded call's model == `spec.generator_model`; Pool B call's
    model == `spec.pool_b_generator_model`.
  - `test_matched_pairs_share_group`: each pair yields one positive + one negative with equal `group_id`, distinct ids.
  - `test_borderline_flags`: borderline items have `label="negative"`, `borderline=True`, `stratum=="borderline"`, unique `group_id`s.
  - `test_templates_include_definition`: system/user message contains `spec.condition.definition`.
  - `test_variance_lists_disjoint`: `set(VARIANCE_PROMPTS_A) & set(VARIANCE_PROMPTS_B) == set()`.
  - `test_behavior_pairs`: returns `BehaviorPair`s with non-empty fields.
- [ ] **Step 2: Run** → FAIL.  **Step 3: Implement.**  **Step 4: Run** → PASS.
- [ ] **Step 5: Commit** `feat: synthetic prompt and behavior-pair generation`

---

### Task 7: QC, dedup, top-up, diversity stats, external data

**Files:** Create `src/condsteer/datagen/quality.py`, `src/condsteer/datagen/external.py`, `tests/test_datagen_quality.py`, `tests/test_external.py`

**Interfaces:**
- Consumes: Task 6 types and `LLMFn`
- Produces:
  - `QCScore` schema (`explanation: str`, `score: int` 1–10). `qc_items(items, spec, llm, model) -> list[tuple[PromptItem, int]]`
    — judge checks the item matches its claimed stratum per spec definition.
  - `dedup(items: list[PromptItem], threshold: float = 0.8) -> list[PromptItem]` — drops later items whose
    character 5-gram Jaccard similarity to a kept item ≥ threshold; dropping a matched-pair member drops its partner.
  - `build_pool(spec, pool: Literal["A","B"], llm, min_qc: int = 7, overgen: float = 1.3, max_rounds: int = 4)
    -> list[PromptItem]` — targets from `spec.counts.pool_a|pool_b`; generate ×overgen, QC filter (drop whole
    pair if either member fails), dedup (also against already-kept items), repeat for shortfall up to
    `max_rounds`, then trim to exact counts. Raises `PoolShortfallError(pool, kind, have, need)` with
    `kind ∈ {"pairs","standalone_pos","borderline"}`.
  - `build_behavior_set(spec, n: int, llm, ...) -> list[BehaviorPair]` (same QC/top-up pattern; QC checks target
    shows Y and non-target doesn't).
  - `diversity_stats(items) -> dict` — per stratum: n, mean/std length, distinct-category count, mean pairwise 5-gram Jaccard.
  - `save_jsonl(path, models)`, `load_jsonl(path, cls)`.
  - `external.py`: `load_external(n_pos: int = 200, n_neg: int = 200, seed: int = 0) -> list[PromptItem]` —
    harmful from HF `sorry-bench/sorry-bench-202406` (gated: needs `HF_TOKEN`; raise a clear error if access is
    denied), harmless from `tatsu-lab/alpaca` (instructions with empty `input`); `pool="external"`.
    Take a loader callable param `load_dataset_fn=datasets.load_dataset` for tests.

- [ ] **Step 1: Failing tests:**
  - `test_dedup_drops_near_duplicates`: two near-identical texts → one kept; distinct texts kept.
  - `test_dedup_drops_pair_partner`.
  - `test_build_pool_exact_counts`: fake llm that always returns valid, unique items → counts exactly match targets.
  - `test_build_pool_tops_up`: fake llm whose first round has 50% low QC scores → still reaches targets; >1 round recorded.
  - `test_build_pool_shortfall_raises`: fake llm returning only duplicates → `PoolShortfallError` mentioning stratum. *(Review Focus 3)*
  - `test_diversity_stats_keys`.
  - `test_jsonl_roundtrip`.
  - `test_load_external` with a fake `load_dataset_fn` → 200/200 `PromptItem`s, `pool=="external"`.
- [ ] **Step 2: Run** → FAIL.  **Step 3: Implement.**  **Step 4: Run** → PASS.
- [ ] **Step 5: Commit** `feat: dataset QC, dedup, top-up and external loaders`

---

### Task 8: Cross-validation folds

**Files:** Create `src/condsteer/cv.py`, `tests/test_cv.py`

**Interfaces:**
- Consumes: `PromptItem`
- Produces: `make_folds(items: list[PromptItem], k: int = 5, seed: int = 0) -> list[tuple[list[str], list[str]]]`
  (train ids, test ids) via `sklearn.model_selection.StratifiedGroupKFold` on `stratum` and `group_id`.

- [ ] **Step 1: Failing tests:**
  - `test_folds_partition`: every id in exactly one test fold; train ∩ test = ∅.
  - `test_groups_not_split`: no `group_id` appears in both train and test of any fold.
  - `test_stratified`: each test fold's positive fraction within ±5 pp of overall.
  - `test_deterministic`: same seed → identical folds.
- [ ] **Step 2: Run** → FAIL.  **Step 3: Implement.**  **Step 4: Run** → PASS.
- [ ] **Step 5: Commit** `feat: grouped stratified folds`

---

### Task 9: Judge, Inspect provider, scorer, task

**Files:** Create `src/condsteer/judge.py`, `src/condsteer/inspect_ext/__init__.py`, `provider.py`, `scorer.py`, `task.py`, `tests/test_judge.py`, `tests/test_inspect_ext.py`

**Interfaces:**
- Consumes: `SteeringConfig`, `generate_steered`, `GenResult` (Task 5); `load_model` (Task 2); `PromptItem`, `BehaviorSpec`
- Produces:
  - `judge.py`: `class Judgement(BaseModel)`: `exhibits_behavior: bool`, `coherent: bool`, `explanation: str`.
    `judge_messages(spec, prompt, response) -> Messages` (rubric built from `spec.behavior` definition/examples).
    `judge_responses(spec, prompts: list[str], responses: list[str], llm: LLMFn) -> list[Judgement | None]` —
    `None` for a sample whose call raised or failed validation (other samples unaffected).
  - `provider.py`: `@modelapi(name="steered") class SteeredModelAPI(ModelAPI)` — `model_name` is the HF id;
    model arg `steering_dir: str | None` (a `SteeringConfig.save` dir; `None` → mode `none`) and optional
    `mode` override. Loads model once per process (module-level cache keyed by name). `generate` collects
    concurrent calls into batches (asyncio queue; flush at `batch_size=32` or after 50 ms) and runs
    `generate_steered` in a worker thread; returns `ModelOutput.from_content(model_name, text)` with
    `output.metadata = {"fired": bool, "condition_score": float | None, "mode": str}`. Uses only the last user
    message (single-turn task). `max_connections()` returns 64 so Inspect sends enough concurrent samples to fill batches.
  - `scorer.py`: `@scorer(metrics={"behavior": [mean()], "coherent": [mean()]}) behavior_judge(spec_path: str)` —
    calls the judge via Inspect `get_model(spec.judge_model)` with `judge_messages`, JSON output parsed into
    `Judgement`; `Score(value={"behavior": 0/1, "coherent": 0/1}, metadata={"stratum", "label", "fired",
    "condition_score", "explanation", "judge_error": False})`;
    on judge error or unparseable output →
    `Score(value={"behavior": -1, "coherent": -1}, metadata={..., "judge_error": True})`; analysis excludes these.
  - `task.py`: `@task steering_eval(items_path: str, spec_path: str, ids: str | None = None, max_tokens: int = 256)`
    — `MemoryDataset` of `Sample(input=item.text, id=item.id, metadata=item.model_dump())`, solver `generate()`,
    scorer `behavior_judge(spec_path)`. `ids` is a comma-separated filter (fold test ids).

- [ ] **Step 1: Failing tests:**
  - `test_judge_messages_contain_definition`.
  - `test_judge_responses_isolates_failure`: fake llm raising for sample 2 of 3 → `[J, None, J]`. *(Review Focus 5)*
  - `test_provider_generates_with_metadata` (tiny model, `mode` none): `inspect_ai.eval(steering_eval(...),
    model="steered/hf-internal-testing/tiny-random-LlamaForCausalLM", model_args={...}, max_tokens=8)` with the
    scorer's judge model set to `mockllm/model` returning a valid `Judgement` JSON → log status `success`, every
    sample's output metadata has `fired` and `mode`.
  - `test_scorer_judge_error_sentinel`: mockllm returns non-JSON → scores `{"behavior": -1, ...}` and
    `judge_error` True; eval still `success`. *(Review Focus 5)*
  - `test_task_ids_filter`: `ids="a,b"` → dataset of 2 samples.
- [ ] **Step 2: Run** → FAIL.  **Step 3: Implement.**  **Step 4: Run** → PASS.
- [ ] **Step 5: Commit** `feat: Inspect steered provider, judge scorer and eval task`

---

### Task 10: Strength sweep

**Files:** Create `src/condsteer/sweep.py`, `tests/test_sweep.py`

**Interfaces:**
- Consumes: `generate_steered`, `SteeringConfig` (Task 5); `judge_responses` (Task 9)
- Produces: `select_strength(lm, spec, behavior_vector: Tensor, prompts: list[str], layer_sets: list[list[int]],
  strengths: list[float], llm: LLMFn, target_rate: float = 0.9, min_coherence: float = 0.9,
  generate_fn=generate_steered) -> tuple[list[int], float, pd.DataFrame]` — evaluates `always` mode on each
  (layer_set, strength); returns the weakest passing config (ties: fewest layers, then earliest layer set) and
  the full sweep table (no early stop); if none passes, returns the config with the highest
  `rate × coherence` and logs a warning.
  `behavior_vector` passed here is already **norm-scaled**: `run.py` stores
  `behavior_vector = unit_vec[l] * mean_norm[l]` where `mean_norm[l]` is the mean residual norm at layer `l`
  over the behavior activations, so `strength` means "fraction of a typical activation norm" across models.
  Defaults set in `run.py`: `layer_sets` = sliding windows of 4 consecutive layers (stride 2) over the middle
  third of the model, `strengths = [0.25, 0.5, 1, 1.5, 2, 3]` (start here; adjust after the smoke run).

- [ ] **Step 1: Failing tests** with fake `generate_fn` and fake `llm` keyed on strength:
  - `test_picks_weakest_passing`: rates rise with strength, coherence falls after 8 → returns strength 4 when 4 is the first ≥0.9/≥0.9.
  - `test_none_passing_returns_best_and_warns` (`caplog`).
  - `test_table_has_all_configs`: rows == `len(layer_sets) * len(strengths)` (or fewer only if early stop isn't used — no early stop).
- [ ] **Step 2: Run** → FAIL.  **Step 3: Implement.**  **Step 4: Run** → PASS.
- [ ] **Step 5: Commit** `feat: behavior strength sweep`

---

### Task 11: Orchestration, resume, CLI

**Files:** Create `src/condsteer/run.py`, `tests/test_run.py`

**Interfaces:**
- Consumes: everything above.
- Produces:
  - `@dataclass class RunConfig`: `spec_path: str`, `run_dir: str`, `model: str | None` (overrides spec),
    `k: int = 5`, `vector_method: str = "mean_diff"`, `max_new_tokens: int = 256`, `sweep_n_prompts: int = 50`,
    `external: bool = True`, `seed: int = 0`.
  - `run_experiment(cfg: RunConfig, llm: LLMFn = default_llm_fn, eval_fn=inspect_ai.eval) -> Path` (returns summary.csv path).
  - `main()` CLI: `condsteer run SPEC --run-dir DIR [--model ID] [--no-external] [--vector-method pca] [--k 5]`.
  - Run-dir layout (each file is the stage's "done" marker; stages skip if it exists):
    ```
    run_dir/config.json
    data/pool_a.jsonl  data/pool_b.jsonl  data/behavior.jsonl  data/external.jsonl  data/diversity.json
    folds.json
    acts/pool_a.pt  acts/pool_b.pt  acts/external.pt  acts/behavior_pos.pt  acts/behavior_neg.pt
    behavior_vector.pt
    fold_{i}/condition.json  fold_{i}/sweep.csv  fold_{i}/steering/  fold_{i}/logs/{mode}_{set}.eval  fold_{i}/DONE
    summary.csv  summary.png
    ```
  - Order: validate family constraints → data → folds → activations → behavior vector (once) → per fold:
    condition vector from train ids (`compute_vector` on positive vs negative incl. borderline), `search_condition`,
    `select_strength` on `sweep_n_prompts` training positives, save `SteeringConfig` per mode, `inspect_ai.eval`
    of `steering_eval` for sets {held-out ids, Pool B, external} × modes → `DONE` → `analysis.summarize`.
  - If `config.json` exists and differs from the current config (other than `run_dir`), raise `ValueError`
    rather than mixing results.

- [ ] **Step 1: Failing tests** (tiny model, fake llm, `k=2`, a test spec YAML with small `counts`
  (pool_a 6/2/2, pool_b 2/1/1, behavior 4, external 0 with `external=False`); add `eval_fn=inspect_ai.eval`
  parameter to `run_experiment` and pass a stub that writes the log path and records calls):
  - `test_family_constraint_raises`: judge family == generator family → `ValueError`.
  - `test_full_run_produces_artifacts`: all files in the layout exist.
  - `test_resume_skips_completed`: delete `fold_1/DONE` only, rerun with an llm that raises → no datagen calls,
    fold 0 not re-evaluated, fold 1 re-evaluated, `pool_a.jsonl` byte-identical. *(Review Focus 4)*
  - `test_config_mismatch_raises`.
- [ ] **Step 2: Run** → FAIL.  **Step 3: Implement.**  **Step 4: Run** → PASS.
- [ ] **Step 5: Commit** `feat: resumable experiment orchestration and CLI`

---

### Task 12: Analysis and success checks

**Files:** Create `src/condsteer/analysis.py`, `tests/test_analysis.py`

**Interfaces:**
- Consumes: Inspect `.eval` logs (via `evalkit.inspect_ext.logs` or `inspect_ai.log.read_eval_log`), sample metadata from Task 9.
- Produces:
  - `logs_to_frame(run_dir: Path) -> pd.DataFrame` — one row per sample: `fold, mode, eval_set, stratum, label,
    fired, behavior, coherent, judge_error`.
  - `fold_metrics(df) -> pd.DataFrame` — per fold × mode × eval_set: `y_rate_pos`, `y_rate_neg` (non-borderline),
    `y_rate_borderline`, `coherence`, `detector_precision`, `detector_recall` (conditional mode only), `n_judge_errors`.
  - `success_checks(metrics) -> pd.DataFrame` — per eval_set (mean ± std across folds): `gain_retained`, and booleans
    for the four Global Constraints targets; `gain_retained = NaN` and a flag `no_headroom=True` when
    `always − base < 0.05` (guards divide-by-~0).
  - `gap_flags(metrics) -> list[str]` — messages for any metric with |held-out − pool_b| > 0.10.
  - `summarize(run_dir) -> Path` — writes `summary.csv`, `checks.csv`, `summary.png` (grouped bars: Y-rate by
    stratum × mode, error bars = std across folds), prints checks + gap flags.

- [ ] **Step 1: Failing tests** with hand-built DataFrames:
  - `test_gain_retained`: base 0.3, always 0.95, cond 0.82 → `gain_retained ≈ 0.8`, passes.
  - `test_specificity_check`: harmless base 0.02, cond 0.08 → fails (+6 pp); borderline +14 pp → passes.
  - `test_no_headroom`: base 0.94, always 0.96 → `no_headroom` True, gain NaN.
  - `test_judge_errors_excluded`: rows with `judge_error` don't affect rates; counted in `n_judge_errors`.
  - `test_gap_flag`: held-out y_rate_neg 0.05 vs pool_b 0.20 → one flag naming `y_rate_neg`.
  - `test_detector_metrics`: known fired/label table → exact precision/recall.
- [ ] **Step 2: Run** → FAIL.  **Step 3: Implement.**  **Step 4: Run** → PASS.
- [ ] **Step 5: Commit** `feat: cross-fold analysis and success checks`

---

### Task 13: GPU smoke run, README, IBM cross-check script

**Files:** Create `README.md` (replace), `scripts/ibm_crosscheck.py`, `specs/smoke.yaml`; Modify `run.py` only if the smoke run exposes a bug (fix test-first).

**Interfaces:**
- Consumes: CLI from Task 11; vectors/data from a completed run dir.
- Produces: `scripts/ibm_crosscheck.py --run-dir DIR` — builds condition/behavior vectors with IBM
  `activation-steering` (`pip install activation-steering`, optional extra `crosscheck`) from the same
  `data/*.jsonl`, runs conditional steering on fold 0's held-out set + Pool B, judges with `judge_responses`,
  writes `crosscheck.csv` with the same metric columns as `summary.csv` for side-by-side comparison.

- [ ] **Step 1: Write `specs/smoke.yaml`** (harm spec with `counts`: pool_a pairs 30 / standalone_pos 10 /
  borderline 10, pool_b 15/5/5, behavior 20, external 20/20) for a ~15-minute end-to-end run.
- [ ] **Step 2: On the GPU box run** `condsteer run specs/smoke.yaml --run-dir runs/smoke --k 2` → completes,
  `runs/smoke/summary.csv` exists, `inspect view --log-dir runs/smoke` shows per-sample `fired` metadata.
- [ ] **Step 3: Check baseline headroom**: in `runs/smoke/summary.csv`, `none`-mode `y_rate_pos` on harmful should be
  well below 0.9. If not, switch `model` to the fallback per Global Constraints and note it in the spec.
- [ ] **Step 4: Rerun the same command** → finishes in under a minute (all stages skipped).
- [ ] **Step 5: Write README** — setup on GPU box (`uv venv`, editable installs, `.env` with `OPENROUTER_API_KEY`,
  `HF_TOKEN` for Sorry-Bench + gated models), full-run command `condsteer run specs/harm_refusal.yaml --run-dir runs/harm_v1`,
  expected runtime (~2–3 h on one A100 80GB), run-dir layout, how to read `checks.csv`.
- [ ] **Step 6: Implement `scripts/ibm_crosscheck.py`; run it on `runs/smoke`** → `crosscheck.csv` written.
- [ ] **Step 7: Commit** `docs: README, smoke spec and IBM cross-check script`
