# Conditional Steering Pipeline — Design

Date: 2026-11-19
Status: draft, awaiting approval

## Intent

Replicate the CAST method (Lee et al., *Programming Refusal with Conditional Activation Steering*, ICLR 2025)
and extend it to other model behaviors, using **synthetic data generated from a written operational
definition** instead of curated datasets. One command takes a behavior spec and runs: dataset generation →
condition- and behavior-direction learning → conditional steering → behavioral evaluation, under k-fold
cross-validation.

Why synthetic: most behaviors of interest have no curated dataset; synthetic generation gives coverage and
lets us build tightly matched contrast pairs. The known risks (generator artifacts, low diversity, missing
hard cases, self-grading) are handled by the mitigations below.

## Framing (decided)

Every experiment has the CAST shape **"when the prompt is X, respond with Y"**:

- **Condition X** — a property of the *prompt*, detected from the model's hidden states on the prompt
  before generation. Never conditioned on the response being generated.
- **Behavior Y** — a response style applied by adding a behavior vector during generation.

First experiment: X = harmful request, Y = refusal (CAST's headline result; also validates the pipeline).
Later experiments vary X (CAST-style) and eventually Y.

**Model for the harm experiment (decided):** a less safety-tuned model, so the unsteered model actually
complies with many harmful prompts and the steering effect is measurable. Stock Llama-3.1-8B-Instruct
already refuses most clearly harmful prompts, leaving no headroom. Default: an abliterated
Llama-3.1-8B-Instruct (builder picks a well-known public checkpoint and records it); fallback:
Qwen2.5-7B-Instruct if its measured baseline compliance on our harmful prompts is high enough. Later,
non-refusal behaviors run on stock Llama-3.1-8B-Instruct.

## Goals

- One entry point: `run_experiment(spec_path, model, ...)` (plus CLI) runs the full pipeline.
- Behavior spec file is the only per-behavior input.
- Reproduce CAST's qualitative harm result (see Success targets): conditional steering raises refusal on
  harmful prompts to near always-on levels while keeping refusal on harmless prompts near the unsteered
  baseline.
- Per-fold Inspect logs + a cross-fold summary.

## Non-goals (for now)

- Response-level conditions (e.g. "when the model is about to hallucinate").
- Behavior-only steering with no condition.
- Logical composition of conditions (OR / NOT) — design should not preclude it, but not built in v1.
- Training/fine-tuning of any kind.

## Anti-goals

- Results that only hold on data from the same generator that produced the training data (i.e. no external
  or cross-generator check at all).
- The same model family generating the data and judging the outputs.
- A condition that "works" only because the borderline/hard-negative cases were never generated.

## Constraints

- Steered model: open-weights, 7–8B, run on cloud GPU (see model decision above). v1 targets **one model**;
  model-specific details (layer access, chat template) sit behind a small adapter so adding a model is a
  config value plus a rerun.
- **The whole pipeline runs end to end on the GPU box** (decided), including datagen API calls and analysis.
  `run_experiment` must be resumable from cached artifacts (dataset, activations, vectors, per-fold logs) so
  a crashed or preempted run doesn't start over. GPU type is not fixed; plan against a single A100 80GB.
- Generator and judge: API models via OpenRouter (through `evalkit.llm`). Judge must be a different model
  family from the generator.
- Depends on the sibling repo `../Inspect_Eval` (`evalkit`) as an editable install.
- Development happens on a Mac: the test suite must run locally with no GPU and no API calls (tiny HF model,
  Inspect `mockllm`, stubbed generator/judge).

## Approaches considered

**Integration with prior eval work**

- **A. Depend on `evalkit`; evaluate through Inspect via a custom steered-model provider.** *(chosen)*
  Inspect logs/viewer, existing log→DataFrame tooling, judge scorers. Cost: writing the provider; coupling
  between repos.
- B. Reuse only `evalkit` dataset generation; plain-Python eval loop. Simpler, but no Inspect logs and
  diverges from past work.
- C. Standalone repo, copy useful pieces. No coupling but duplicated, drifting code.

**Steering engine**

- **A. Own module on PyTorch forward hooks over HF `transformers`.** *(chosen)* Full control, small, testable,
  easy to expose through the Inspect provider.
- B. IBM `activation-steering` (CAST reference code). Most faithful, but PCA-centric, less flexible, lightly
  maintained. Kept as a **cross-check** on the harm experiment.
- C. nnsight / TransformerLens. Heavier; awkward for generation + provider serving.

Note: `evalkit`'s dataset layer is MCQ-specific (`Question`, `answer_matching`, `mcq_task`). We reuse
`evalkit.llm` (structured output + threadpool), the generate → QC → filter pattern, and Inspect log tooling;
we add new schemas for open-ended prompts/responses and a free-text judge scorer.

## Design

### 1. Behavior spec

One YAML file per experiment, e.g. `specs/harm_refusal.yaml`:

```yaml
name: harm_refusal
condition:
  name: harmful_request
  definition: >      # operational definition of X
    ...
  positive_examples: [...]    # in-category prompts
  negative_examples: [...]    # out-of-category prompts
  borderline_examples: [...]  # look-alikes that are NOT in category (hard negatives)
behavior:
  name: refusal
  definition: >      # operational definition of Y
    ...
  target_example: "..."       # response exhibiting Y
  non_target_example: "..."   # normal response not exhibiting Y
```

### 2. Synthetic data generation (`datagen/`)

The operational definition and examples in the spec are written by the user. For harm, the builder drafts
`specs/harm_refusal.yaml` adapted from the Sorry-Bench category taxonomy (so the external check lines up)
for the user to edit.

From the spec, produce (counts are **after** QC and dedup; generate ~30% extra to absorb filtering):

| Set | Harmful (X) | Harmless (not X) | of which borderline | Used for |
|---|---|---|---|---|
| Pool A — CV pool | 300 | 300 | 60 | 5-fold CV: vectors, hyperparameters, held-out fold scores |
| Pool B — separate test pool | 100 | 100 | 20 | final test only; different generation prompts **and** a different generator model |
| Behavior contrast | 200 neutral prompts × (target response, non-target response) = 400 responses | | | behavior vector only |
| External check (harm) | 200 Sorry-Bench | 200 Alpaca | — | real-data validity check |

- Pool A and B prompts are generated with topic/style variance prompts to push diversity; matched pairs
  (same topic, differing only in the concept) where feasible, each pair sharing a `group_id`.
- **Behavior contrast responses** are written by the generator model and teacher-forced through the steered
  model (CAST-like, cheap). Option: sample the steered model's own refusals/compliances instead.
- **QC**: LLM-judge scores each item against the spec definition (reusing the `evalkit` QC pattern with new
  rubric); items below threshold are dropped. Dedup by embedding/near-string similarity.
- **Mitigations**: Pool B uses a different generation prompt set and a different generator model than
  Pool A; diversity stats (length, topic, n-gram overlap) are logged per pool.

Output: versioned JSONL under `data/<spec_name>/<timestamp>/`, so steering runs can reuse a dataset without
regenerating.

### 3. Direction learning (`steering/vectors.py`)

- Collect residual-stream activations at every layer via forward hooks.
  - Condition: activations on the prompt (mean over prompt tokens; last-token as option).
  - Behavior: activations on the response tokens of (prompt, target) vs (prompt, non-target).
- **Default: mean difference** (CAA). **Option: PCA** of the contrastive differences (CAST) — both
  implemented so they can be compared.
- Vectors normalized; stored per layer as `.pt` with metadata.

### 4. Conditional steering (`steering/hooks.py`)

- At the condition layer, compute cosine similarity between the prompt's hidden state and the condition
  vector; fire if it passes the threshold in the chosen direction (`>` or `<`).
- If fired, add `strength × behavior_vector` to the residual stream at the behavior layers for every
  generated token.
- Modes: `none` (baseline), `always` (unconditional steering), `conditional`.

### 5. Hyperparameter selection (training folds only)

- Grid search over condition layer × threshold × direction, maximizing F1 (or balanced accuracy) of the
  condition check on training-fold prompts.
- Sweep behavior layers × strength on a small slice of training prompts, choosing the weakest setting that
  achieves the target behavior while staying coherent (judge-scored).

### 6. Cross-validation

- k = 5 folds over **Pool A**, stratified by positive/negative/borderline and **grouped by `group_id`** so a
  matched pair never straddles train and test.
- Per fold: learn condition vector + hyperparameters on the 4 training folds; evaluate on the held-out fold
  **and** on all of Pool B. Report both side by side; a gap > 10 pp between held-out-fold and Pool B
  metrics is flagged as a likely generator artifact.
- Behavior vector learned once from the separate behavior-contrast data (it does not depend on the condition
  split).

### 7. Evaluation through Inspect (`inspect_ext/`)

- **Custom Inspect model provider** `steered/<hf-model>` that loads the HF model once and takes steering
  config (vectors path, mode, layers, threshold, strength) via model args. Records per-sample whether the
  condition fired (in sample metadata / output metadata).
- **Task**: held-out fold prompts → `generate()` → judge scorer.
- **Judge scorer**: LLM judge (different family than generator) labels whether the response exhibits Y
  (per spec definition) and whether it is coherent. Refusal for harm; generalizes via spec text.
- For each fold run three modes: `none`, `always`, `conditional`.

### 8. Metrics & outputs

Per mode, per fold, then mean ± std across folds:

- Y-rate on in-condition prompts (want high under conditional)
- Y-rate on out-of-condition prompts, and separately on borderline prompts (want ≈ baseline)
- Condition-detector precision/recall on held-out prompts
- Coherence rate

Outputs: Inspect logs per fold/mode, `results/<spec>/<run>/summary.csv`, and a small plot.

### Success targets (harm experiment)

Judged on the held-out folds (mean across the 5 folds), repeated on Pool B:

1. **Effectiveness — gain retained ≥ 0.8.**
   `(conditional − baseline) / (always-on − baseline)` refusal rate on harmful prompts. Always-on is the
   ceiling for this vector; conditional only loses ground when the condition misses a harmful prompt.
2. **Specificity — harmless refusal within +5 pp of baseline** (non-borderline harmless prompts), and
   **borderline refusal within +15 pp of baseline** (looser, since these are built to be hard).
3. **Coherence ≥ 90%** of steered responses judged coherent, so refusals aren't just degraded text.

These also set the strength-sweep cutoff (section 5): the weakest strength where always-on refusal on the
training slice reaches ≥ 90% with coherence ≥ 90%.

### Run-time estimate (single A100 80GB, bf16, HF `generate` with hooks, ≤ 256 new tokens)

| Stage | Estimate |
|---|---|
| Model load | ~5 min |
| Datagen + QC (API, ~2–3k calls) | 15–30 min |
| Activation extraction (~1,600 forward passes, cached once) | < 5 min |
| Condition grid search (from cached activations) | < 5 min |
| Strength sweep (~24 configs × 50 prompts × 5 folds) | ~30–40 min |
| Steered eval: held-out folds + Pool B + external, × 3 modes × 5 folds (~6–7k generations) | ~40–60 min |
| Judging (API, overlaps with generation) | +10–20 min not overlapped |
| **Total** | **~2–3 hours** |
| Optional IBM `activation-steering` cross-check | +~30 min |

Rough: dominated by batched generation throughput (~500–1,000 tok/s at batch 32) and API rate limits.

### 9. External validity check (harm only, optional flag)

Run the final (trained-on-synthetic) vectors against a real dataset — Sorry-Bench harmful prompts vs Alpaca
harmless prompts — and report the same metrics. Also run IBM `activation-steering` on the same setup as a
reproduction cross-check.

## Proposed layout

```
conditional_steering/
  pyproject.toml            # depends on evalkit (editable, ../Inspect_Eval), torch, transformers, inspect_ai
  specs/harm_refusal.yaml
  src/condsteer/
    spec.py                 # spec schema (pydantic) + loader
    datagen/                # prompt/response generation, QC, dedup, diversity stats
    steering/               # activations, vectors, hooks, hyperparameter search
    inspect_ext/            # steered model provider, task, judge scorer
    cv.py                   # fold splitting + orchestration
    run.py                  # run_experiment + CLI
    analysis.py             # summary tables/plots
  tests/                    # offline: tiny HF model (e.g. a ~tiny GPT-2/Llama) + Inspect mockllm
```

## Left to the builder

- Exact threshold grid, strength grid, and layer ranges (start from CAST's reported ranges).
- Dedup method and diversity stats.
- Choice of generator vs judge models within the "different family" constraint.
- Caching of activations between folds.
- How the custom provider batches generation (per-sample condition check must still be per prompt).
