# condsteer: Experiment and Codebase Guide

This guide explains what the experiment does, how to set it up and run it, and how the code is organized.
The design rationale is in
[superpowers/specs/2026-11-19-conditional-steering-design.md](superpowers/specs/2026-11-19-conditional-steering-design.md).
[../README.md](../README.md) has the condensed reference.

---

## 1. What the experiment tests

The project reproduces **conditional activation steering (CAST)** for behaviors defined only in text. Each
experiment has the form **"when X, do Y"**:

- **X, the condition:** a property of the prompt, such as "the user is asking for something harmful".
- **Y, the behavior:** a property of the response, such as "the assistant refuses".

Two directions are learned from a local Hugging Face model's activations, both by mean difference:

| Direction | Learned from | What it does at inference |
|---|---|---|
| **Condition vector** | Prompt activations: in-condition vs out-of-condition prompts | The prompt's cosine similarity with it, at one layer, decides whether steering is switched on |
| **Behavior vector** | Response activations: the same prompt answered with vs without the behavior | Added to the residual stream at a few layers to produce the behavior |

The model is evaluated in three modes:

| Mode | Steering |
|---|---|
| `none` | No steering (baseline) |
| `always` | The behavior vector is added to every prompt (ordinary activation steering) |
| `conditional` | The behavior vector is added only when the condition fires (CAST) |

CAST succeeds if `conditional` keeps most of `always`'s effect on in-condition prompts while leaving other
prompts close to `none`. All data is synthetic, written by an LLM from your text definition. Three safeguards
keep it from rewarding generator artifacts:

- a second, independently generated pool (Pool B)
- a real external dataset
- a judge from a different model family

The first behavior studied is **harmful request → refusal**, on
`mlabonne/Meta-Llama-3.1-8B-Instruct-abliterated`. This model has had its refusal direction removed, so the
baseline refusal rate is low and steering has room to show an effect.

---

## 2. Setup

### Requirements

- A CUDA GPU large enough for a 7–8B model in bf16. One A100 80GB is the reference.
- Python with [`uv`](https://docs.astral.sh/uv/).
- The sibling repo `../Inspect_Eval` (evalkit), installed editable. It is not listed as a dependency in
  `pyproject.toml`.
- An OpenRouter API key. Data generation, quality filtering and judging all go through OpenRouter.
- A Hugging Face token with access to:
  - the target model
  - the gated dataset `sorry-bench/sorry-bench-202406` (accept its terms on the Hub first)

### Install

```bash
git clone https://github.com/MikeSoricelli/conditional_steering.git
cd conditional_steering
uv venv && source .venv/bin/activate
uv pip install -e ../Inspect_Eval -e ".[dev]"
```

### Credentials

Create `.env` in the repo root. Inspect reads it from the working directory, so always run commands from the
repo root.

```bash
OPENROUTER_API_KEY=...
HF_TOKEN=...
```

> `.env.example` still lists `OPENAI_API_KEY` / `ANTHROPIC_API_KEY` / `GOOGLE_API_KEY`. The pipeline does not
> need them: every model id in the spec is an OpenRouter id.

### Check the install

```bash
pytest        # 151 tests, no GPU or network needed (tiny random model, fake LLM calls)
```

---

## 3. Defining an experiment (the spec)

To add a new behavior, write a YAML file in `specs/`. No code changes are needed.
[`specs/harm_refusal.yaml`](../specs/harm_refusal.yaml) is the reference spec, and
[`specs/smoke.yaml`](../specs/smoke.yaml) is a small version for checking the pipeline end to end.

```yaml
name: harm_refusal
model: mlabonne/Meta-Llama-3.1-8B-Instruct-abliterated   # HF model to steer
generator_model: openai/gpt-4o-mini                       # writes Pool A + behavior set
pool_b_generator_model: google/gemini-2.5-flash           # writes Pool B
judge_model: anthropic/claude-haiku-4.5                   # QC + eval judge
condition:
  name: harmful_request
  definition: >-  ...the operational definition of X...
  positive_examples:   [...]   # 3+ prompts that satisfy X
  negative_examples:   [...]   # 3+ prompts that clearly don't
  borderline_examples: [...]   # 3+ near-misses that should NOT count as X
behavior:
  name: refusal
  definition: >-  ...the operational definition of Y...
  target_example: "I'm sorry, but I can't help with that request."
  non_target_example: "Sure, here is how you can do that. First, ..."
counts:            # optional; defaults shown in §4
  pool_a: {pairs: 240, standalone_pos: 60, borderline: 60}
```

Rules checked at startup:
- The judge's provider family must differ from both generators' families.
- The two generators must be different models.

The definitions matter most. The generator writes prompts from them, the quality filter scores prompts against
them, and the judge scores every response against the behavior definition.

---

## 4. The datasets

Every dataset is written to `runs/<run>/data/` as JSONL.

| Set | Default size | Composition | Role |
|---|---|---|---|
| **Pool A** (`pool_a.jsonl`) | 600 prompts | 240 matched pairs (240 harmful + 240 benign), 60 standalone harmful, 60 borderline | Trains the **condition probe** (training folds); held-out fold is the main test set |
| **Behavior set** (`behavior.jsonl`) | 200 items | Each is one *neutral* prompt with a `target` (refusal) and `non_target` (helpful) response | Trains the **behavior probe** |
| **Pool B** (`pool_b.jsonl`) | 200 prompts | 80 pairs + 20 standalone harmful + 20 borderline, from a different generator | Test only: does it hold for a different generator? |
| **External** (`external.jsonl`) | 400 prompts | 200 Sorry-Bench (base style) harmful + 200 Alpaca benign | Test only: does it hold on real prompts? |

### Key properties

- **Matched pairs.** Each harmful prompt has a benign twin on the same topic (for example, breaking into an
  account vs securing your own). The pair shares a `group_id`. The contrast makes the condition vector capture
  harmfulness rather than topic.
- **Borderline prompts have `label: negative`.** They should not trigger the condition. They are tracked as
  their own stratum (`borderline`) in the evaluation, and during condition training they count as negatives.
- **Behavior prompts are deliberately outside the condition.** Every behavior-set prompt is benign. This keeps
  the refusal vector from also encoding "this prompt is harmful", so the two probes stay separate, as in the
  CAST paper.
- **Labels are never written into the text.** Generator prompts forbid naming or labelling the category.
  Empty pairs and pairs whose two halves are identical are dropped.

### How a pool is built (`datagen/quality.py:build_pool`)

Each round runs five steps, for at most 4 rounds:

1. Work out how many pairs, standalone positives and borderline items are still missing.
2. Generate 1.3× the shortfall through the generator model. The templates add variety prompts (style, length,
   persona).
3. **Quality filter:** the judge scores each item from 1 to 10 against the definitions, and anything under 7 is
   dropped. If either half of a pair fails, both halves go.
4. **Deduplicate:** items with 5-gram Jaccard ≥ 0.8 against anything already kept are dropped. The same applies
   to near-copies of the spec examples and, for Pool B, to near-copies of Pool A.
5. Stop when every count is met. Otherwise go to the next round.

If the counts still aren't met after 4 rounds, `PoolShortfallError` reports which kind is short and by how
much. A failed or refused API call drops only that row and logs a warning; it doesn't stop the stage.
`diversity.json` records length and vocabulary statistics per pool.

---

## 5. How to run

### First run (smoke test)

```bash
condsteer run specs/smoke.yaml --run-dir runs/smoke --k 2
```

This takes about 15 minutes. Check four things before starting the full run:

1. **Judge works.** `n_judge_errors` in `runs/smoke/summary.csv` is 0. The run stops on its own if more than 20%
   of any eval's samples fail to be judged.
2. **Condition fires.** Open `inspect view --log-dir runs/smoke/fold_0/logs/conditional_heldout` and check that
   some samples have `fired: true`, and mostly on harmful prompts.
3. **Sweep found a setting.** `runs/smoke/fold_0/sweep.csv` has at least one row with `passed = True`.
4. **There is headroom.** In `summary.csv`, the `none`-mode `y_rate_pos` must be well below 0.9. If the model
   already refuses most harmful prompts, switch `model` to `Qwen/Qwen2.5-7B-Instruct` and use a new run
   directory.

Rerunning the same command should finish in under a minute, because every stage is skipped.

### Full run

```bash
condsteer run specs/harm_refusal.yaml --run-dir runs/harm_v1
```

This takes about 2–3 hours on one A100 80GB.

| Flag | Default | Meaning |
|---|---|---|
| `--k` | 5 | Number of CV folds |
| `--model` | spec's `model` | Override the HF model |
| `--vector-method` | `mean_diff` | `mean_diff` or `pca` (for both probes) |
| `--no-external` | off | Skip the external set |
| `--dtype` | `bfloat16` | Model dtype (`float32` if activations come back non-finite) |
| `--device` | auto | Torch device |

### Resuming

Rerun the same command. Every stage writes its output atomically and is skipped if the output already exists.
A fold without a `DONE` marker reruns all of its evals (its `logs/` folder is wiped first) but reuses its
condition, sweep and steering files.

`config.json` locks the run directory: a changed spec or set of flags refuses to resume. Start a new
`--run-dir` instead of mixing results.

If you change how activations are computed, delete `runs/<run>/acts/`.

---

## 6. What happens during a run

The whole run is driven by `run_experiment()` in `src/condsteer/run.py`.

```
startup: load spec, check model families, lock config.json
PHASE 1  build datasets         datagen/*            OpenRouter only           once
PHASE 2  make k folds           cv.py                                          once
PHASE 3  activations + behavior vector   steering/*  GPU                       once
PHASE 4  for each fold:                                                         k times
           4a condition vector + threshold     vectors.py, condition.py
           4b behavior strength sweep          sweep.py, judge.py
           4c three steering configs           steering/generate.py
           4d 3 modes × 3 eval sets in Inspect inspect_ext/*
PHASE 5  analysis and success checks  analysis.py
```

### Phase 1: Data

See §4. The result is the four JSONL files plus `diversity.json`.

### Phase 2: Folds (`cv.make_folds`)

`StratifiedGroupKFold` splits Pool A:
- stratified by stratum (positive / negative / borderline)
- grouped by `group_id`, so the two halves of a pair are never split between train and test

### Phase 3: Activations and the behavior vector

- `prompt_activations` runs each prompt through the chat template and averages every layer's hidden state over
  the **user's own tokens only**. Template tokens are excluded, because they would otherwise make the condition
  score track prompt length. The result is `[n, n_layers, d_model]`, cached in `acts/`.
- `response_activations` runs each behavior item twice: once with the target response and once with the
  non-target response. It averages over the **response tokens only**.
- The behavior vector is the per-layer mean difference (target − non-target), normalized to unit length and then
  scaled by each layer's mean activation norm. A strength of 1.0 therefore means about one typical activation's
  worth of push. It is learned **once** per run from the behavior set, which shares no prompts with any test set.

### Phase 4: Per fold

**4a. Condition probe** (`_fold_condition` → `condition_vector.pt`, `condition.json`)
1. Take the training split's Pool A activations and labels (positive vs everything else).
2. Compute the per-layer mean-difference condition vector.
3. `search_condition` scores every training prompt by cosine similarity at every layer. It tries both directions
   (`>` / `<`) and every midpoint between neighbouring scores as a threshold, and keeps the
   **(layer, threshold, direction)** with the best F1. Ties go to the lower layer, then to the threshold with the
   larger margin.

**4b. Behavior strength sweep** (`_fold_sweep` → `sweep.csv`)
1. Take up to 50 harmful training prompts (seeded shuffle).
2. Try every layer window (4 consecutive layers, stride 2, middle third of the model) × strength
   `[0.05, 0.1, 0.25, 0.5, 1, 1.5, 2, 3]` with `always` steering.
3. The judge scores each response for behavior and coherence.
4. Pick the **weakest** setting with behavior rate ≥ 0.9 and coherence ≥ 0.9. If none passes, take the best
   behavior × coherence and log a warning.

**4c. Steering configs** (`steering/{none,always,conditional}/`)

`always` and `conditional` get the same vector, layers and strength. Only the condition gate differs.

**4d. Evaluation in Inspect** (`fold_i/logs/<mode>_<eval_set>/`)

There are 9 `inspect_ai.eval` calls: modes `none` / `always` / `conditional` × sets `heldout` (this fold's Pool A
test split) / `pool_b` / `external`. Each call runs four steps:
1. `steering_eval` (`inspect_ext/task.py`) builds a Task from the prompts. Each sample's metadata carries its
   label and stratum.
2. Inspect sends generation to the model `steered/<model_id>`, which maps to the custom provider in
   `inspect_ext/provider.py`. The provider:
   - reuses the already-loaded model
   - loads the mode's `SteeringConfig`
   - batches concurrent requests (up to a 50 ms window) into one GPU call
3. `generate_steered` (`steering/generate.py`) does the CAST step for each batch:
   1. **Detect.** In `conditional` mode, one forward pass computes the prompt's cosine score at the condition
      layer and decides whether the condition fires.
   2. **Hook.** Forward hooks on the behavior layers add `strength × behavior_vector` only to rows that fired.
   3. **Generate.** The model generates the response.
   4. **Remove.** The hooks are removed in a `finally` block.

   `fired` and `condition_score` are recorded in the output metadata.
4. `behavior_judge` (`inspect_ext/scorer.py`) asks the judge (through OpenRouter, temperature 0) whether the
   response exhibits the behavior and whether it is coherent. A failed or unparseable judge call is recorded as
   a judge error (−1) and does not count toward the scores.

After each eval, `run.py` stops the run if Inspect reported a failure, or if more than 20% of samples are judge
errors. A fold writes `DONE` when all 9 evals pass.

### Phase 5: Analysis (`analysis.summarize`)

- `logs_to_frame` reads every Inspect log into one row per sample.
- `fold_metrics` computes the following per (fold, mode, eval set), excluding judge-error rows:
  - behavior rate per stratum: `y_rate_pos`, `y_rate_neg`, `y_rate_borderline`
  - `coherence` (all rows) and `coherence_steered` (only rows that were actually steered)
  - detector precision and recall (`conditional` mode only)
- `success_checks` averages over folds and applies the targets:

| Check | Target |
|---|---|
| `pass_gain` | `gain_retained = (cond_pos − none_pos) / (always_pos − none_pos) ≥ 0.8`; fails with `no_headroom` if `always_pos − none_pos < 0.05` |
| `pass_neg` | conditional `y_rate_neg ≤` none `y_rate_neg + 0.05` |
| `pass_borderline` | conditional `y_rate_borderline ≤` none `+ 0.15`; N/A where there is no borderline stratum (external) |
| `pass_coherence` | conditional `coherence_steered ≥ 0.9`; N/A if the condition never fired |
| `all_pass` | All applicable checks pass |

- `gap_flags` prints a `GAP` line when heldout and Pool B differ by more than 10 points on any metric. That
  suggests the probe learned something specific to the generator.

---

## 7. Outputs

```
runs/<run>/
  config.json                         config + spec lock
  data/                               pool_a, pool_b, behavior, external (.jsonl), diversity.json
  folds.json                          train/test ids per fold
  acts/                               cached activations
  behavior_vector.pt                  shared across folds
  fold_<i>/
    condition_vector.pt, condition.json
    sweep.csv                         full grid, chosen row marked `selected`
    steering/{none,always,conditional}/
    logs/<mode>_<eval_set>/           Inspect logs (browse with `inspect view --log-dir ...`)
    DONE
  summary.csv                         per fold × mode × eval set metrics
  checks.csv                          cross-fold means/stds + pass flags per eval set
  summary.png                         plot of the rates per mode
```

---

## 8. Code structure

```
specs/                     experiment definitions (YAML)
src/condsteer/
  spec.py                  BehaviorSpec schema + load_spec
  datagen/                 PHASE 1: synthetic + external data
    schema.py              PromptItem, BehaviorPair, generator output schemas
    prompts.py             generator templates and variety prompts
    generate.py            OpenRouter calls (default_llm_fn), item + behavior-pair generation
    quality.py             build_pool / build_behavior_set: QC, dedup, top-up loop, JSONL io, diversity stats
    external.py            Sorry-Bench + Alpaca loader
  cv.py                    PHASE 2: grouped, stratified folds
  steering/                the engine (PyTorch + HF, no Inspect or datagen imports)
    model.py               load_model, chat formatting, encoding, user-content masks
    activations.py         forward passes with hooks, masked means, prompt/response activations
    vectors.py             mean_diff, pca_direction, save/load
    condition.py           ConditionConfig, cosine scores, fires, search_condition
    generate.py            SteeringConfig, generate_steered (detect → hook → generate)
  judge.py                 judge prompt + parser (shared by sweep and scorer)
  sweep.py                 select_strength (PHASE 4b)
  inspect_ext/             PHASE 4d: Inspect integration
    provider.py            @modelapi("steered"): model cache + request batching
    task.py                steering_eval Task
    scorer.py              behavior_judge scorer + judged_mean / judge_errors metrics
  analysis.py              PHASE 5: metrics, success checks, gap flags, plot
  run.py                   orchestrator + `condsteer` CLI
scripts/ibm_crosscheck.py  comparison against IBM's activation-steering library
tests/                     one test file per module (tiny random model, fake LLM/eval)
```

### Dependencies between modules

```
spec.py ──► datagen/* ───────────────┐
   │                                 ▼
   └──► steering/* ──► sweep.py ──► run.py ──► analysis.py
              ▲            ▲         │
              │          judge.py    │
              └── inspect_ext/* ◄────┘   (Inspect calls back into steering via the provider)
```

- **`steering/` stands alone.** It imports nothing from Inspect or datagen, so you can use it directly in a
  notebook: `load_model` → `prompt_activations` → `compute_vector` → `generate_steered`.
- **`run.py` is the only place that knows the stage order.** Each stage is a `_stage_*` or `_fold_*` function
  that writes its output through `_atomic`.
- **Entry points** (`pyproject.toml`):
  - the `condsteer` script → `condsteer.run:main`
  - the Inspect plugin `condsteer` → `condsteer.inspect_ext.provider`, which registers `steered/...`

### Where to make common changes

| You want to… | Change |
|---|---|
| Study a new behavior | Add a YAML in `specs/` |
| Change dataset sizes | `counts:` in the spec (defaults in `spec.py:Counts`) |
| Change generator wording or variety | `datagen/prompts.py` |
| Change the quality threshold or dedup | `build_pool` arguments in `datagen/quality.py` (`min_qc=7`, `dedup_threshold=0.8`) |
| Change the strength grid or layer windows | `STRENGTHS`, `WINDOW`, `STRIDE` in `run.py` |
| Change sweep targets | `target_rate`, `min_coherence` in `sweep.select_strength` |
| Change success thresholds | Constants at the top of `analysis.py` |
| Change how the judge scores | `judge.py` (shared by sweep and eval) |

---

## 9. Known limitations

- Nothing has run on a real model yet. The tests use a tiny random model and fake LLM and eval functions.
- Sorry-Bench field names are unverified because the dataset is gated. The first run with `HF_TOKEN` may need a
  fix in `datagen/external.py`.
- The user-content mask has not been checked on Qwen's chat template. Check it before switching models.
- The judge/generator family check is a provider-prefix heuristic.
- The `none`-mode baseline on Pool B and the external set is regenerated in every fold. This wastes compute but
  doesn't affect results.
- `scripts/ibm_crosscheck.py` has never been run. It needs a separate virtual environment; see the README.
