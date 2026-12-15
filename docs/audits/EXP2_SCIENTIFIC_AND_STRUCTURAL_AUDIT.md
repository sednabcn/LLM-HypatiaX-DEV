# Exp2 Scientific and Structural Audit

**Repository:** `sednabcn/LLM-HypatiaX-DEV`  
**Workflow under review:** `.github/workflows/ci_runner_repro.yml`  
**Primary configuration:** `config/experiments.yml`  
**Audit focus:** scientific validity first; structural and reproducibility issues insofar as they affect scientific interpretation.  
**Status:** static source audit. No benchmark jobs were executed and no result artifacts were independently recomputed for this report.

---

## 1. Executive assessment

The repository contains a coherent, pre-existing Exp2 programme, but the code paths do not always evaluate the method named in the result, or the scientific quantity implied by the experiment label. The most consequential concerns are:

1. **The all-domain hybrid can deliberately bypass its neural component.** For Feynman physics domains marked `force_llm`, the method returns the LLM result and a synthetic zero/invalid NN metric. Such records must not be interpreted as evidence that a learned hybrid outperforms a baseline.
2. **The hybrid selection/evaluation boundary needs explicit verification.** The hybrid passes `X,y` into formula generation, evaluates candidate methods, and chooses/blends using R². The inspected method code does not itself establish whether those arrays are training-only or include held-out observations. If evaluation observations participate in selection or blend weighting, reported performance is optimistically selected. This audit does **not** assert leakage is proven; the caller-to-split trace and baseline delegate must be checked.
3. **The extrapolation protocol is one-dimensional in its ordering.** The comparative benchmark sorts samples by `X[:, 0]` and forms the far region from that ordering. For multivariate equations this is first-feature extrapolation, not general multivariate OOD extrapolation.
4. **The far-region evaluator is not consistently scoring the final predictor.** NN/fallback outputs are skipped by the formula-based far evaluator, while formula-capable methods are scored. A table that compares these values as if they came from the same end-to-end predictors is not method-comparable.
5. **A sign-flip correction changes the evaluated prediction after seeing the target.** The far-region R² helper also tries `-y_pred` when raw R² is negative and retains whichever score is better. This must not be presented as the predictor's raw performance.
6. **Several aggregation/resume shortcuts can silently alter the analysis population.** In particular, deduplication by test-case key can overwrite records, and resume completion checks based on file/count presence do not by themselves prove unique, complete coverage.

**Overall conclusion:** Exp2 results can be useful as exploratory evidence, but claims about hybrid contribution, extrapolation robustness, or cross-method superiority require qualification until the method identity, split boundary, predictor parity, and result provenance are made explicit. The existing experiment catalogue should remain intact; this report evaluates those existing choices and does not propose a new experiment programme.

---

## 2. Existing Exp2 experiment catalogue

The authoritative catalogue is `config/experiments.yml`. The relevant entries are:

| Existing ID | Catalogue description | Configured source directory | Audit interpretation |
|---|---|---|---|
| `exp2_feynman` | Feynman benchmark | `comparison_results/feynman-tests/exp2` | Core Feynman benchmark |
| `exp2_feynman_extrap` | extrapolation comparison | `comparison_results/feynman-tests/exp2_extrap` | Existing extrapolation comparison |
| `exp2_feynman_pca` | PCA 40/60 vs random 80/20 | `comparison_results/feynman-tests/exp2_pca_4060` | Split-strategy comparison |
| `exp2` | all-30 multi-domain | `comparison_results/feynman-tests/exp2_multi` | Multi-domain Feynman suite |
| `exp2_five` | five-system comparison (exp2 data) | `five_systems/exp2_five` | Cross-system comparison using Exp2 data |

Related workflows in the same runner/configuration, but not interchangeable with the core Exp2 IDs, include:

- `hybrid_all_domains`: LLM+NN all-domain workflow.
- `extrap`: OOD extrapolation workflow.
- `suppB`: noise-sweep.
- `suppB_sc`: sample-complexity.
- `suppA`: hybrid PySR + DeFi.

The CI workflow dispatch list includes `exp2_feynman`, `exp2_feynman_extrap`, `exp2`, and `exp2_feynman_pca`. The `exp2_five` catalogue entry is present in configuration, but is not listed as a dispatch choice in the inspected `ci_runner_repro.yml` input options. That is a workflow discoverability/operability difference, not evidence that the configured experiment does not exist.

---

## 3. Scientific findings

### S1 — Hybrid method identity is conditional, not uniform

**Evidence.** In `hypatiax/core/generation/hybrid_all_domains_llm_nn/hybrid_system_llm_nn_all_domains.py`, the `hybrid_predict` path has a `force_llm` override. When metadata sets `force_llm`, the LLM result is acceptable, and its R² is positive, the method returns with decision `llm`; the NN is skipped and the returned NN metrics are placeholders (R² 0, RMSE/MAE infinity). The code comments identify this flag as injected for Feynman physics domains, where a linear-space MLP is considered structurally unsuitable for some power-law forms.

**Scientific consequence.** A row labelled “hybrid” may in fact represent an LLM-only prediction. Aggregating these rows into a single hybrid cohort obscures the actual intervention and cannot establish that combining symbolic and neural methods produced the result.

**Assessment.** Confirmed method-identity issue. The override may be a defensible domain-specific engineering choice, but the result must preserve that distinction.

**Required interpretation/reporting.**
- Preserve the declared method name, but also report the actual execution path/decision for every equation: LLM-only override, NN-only/fallback, ensemble, or other path actually taken.
- Report the fraction of equations in each path, overall and by domain.
- Do not treat placeholder NN metrics as measured NN performance; encode them as not run/not applicable.
- Any claim about “hybrid gains” must be restricted to cases where both components genuinely contribute to the final prediction.

### S2 — Candidate selection and blend weighting may contaminate evaluation

**Evidence.** The inspected `hybrid_predict` path calls `generate_llm_formula(..., X=X, y=y_true)`, evaluates the generated formula against `X,y_true`, trains/evaluates the NN on the supplied `X,y_true`, and uses candidate R² values to choose LLM versus NN or construct an ensemble. The ensemble weights are derived from the candidate R² values. The same arrays are then used in the visible evaluation code.

**What is and is not established.** This method-level code establishes that the same function arguments feed candidate evaluation and selection. It does **not**, by itself, establish whether the caller passes only training data, a validation set, or the final test set. Therefore, test leakage is a material unresolved risk, not a proven finding from this inspection alone.

**Scientific consequence if the final test set is involved.** Selecting the best component, setting blend weights, or deciding whether to ensemble on the final evaluation observations makes the reported score a selected score rather than an independent estimate of generalization. The bias can be especially large when many candidate methods or blend choices are considered.

**Required verification.**
- Trace the benchmark caller from dataset construction through split creation to the call of `hybrid_predict`.
- Establish exactly which observations are passed as `X,y_true` at each call.
- Inspect the delegated `PureLLMBaseline.generate_formula` path to determine whether `X,y` are used for fitting, coefficient estimation, formula ranking, or any target-informed enrichment.
- Confirm that model selection and ensemble weights are determined without access to the final test targets.
- Keep the final test set out of all fitting, threshold selection, candidate ranking, and blend-weight calculation.

**Reporting status:** unresolved pending full caller-to-split trace. Do not state that test leakage has been demonstrated until that trace is complete.

### S3 — The extrapolation split is sorted by the first input coordinate

**Evidence.** In `run_comparative_suite_benchmark_v2.py`, `build_extrap_split()` orders observations with `np.argsort(X[:, 0])`, then partitions the sorted data into training and far-region observations. The far region is further bounded using the training maximum/range and a multiplier.

**Scientific consequence.** For a univariate equation, this can be a meaningful ordered extrapolation protocol. For a multivariate equation, it is specifically an extrapolation protocol along the first input coordinate. Other coordinates may remain within their training ranges, co-vary with the first coordinate, or be distributed in ways that do not test independent extrapolation. The protocol does not establish broad multidimensional OOD robustness.

**Required interpretation/reporting.**
- Describe the evaluated regime as first-feature/first-coordinate extrapolation where that is what the code constructs.
- Report the feature ordering and the train/far ranges used for each case.
- Avoid general claims of multivariate extrapolation based on this split alone.
- When comparing equations, state whether the first coordinate has a consistent physical meaning/order across cases; otherwise “first feature” is not a scientifically uniform axis.

### S4 — Far-region scores are not consistently calculated on the final method output

**Evidence.** The `compute_extrap_r2_far()` implementation documents that outputs tagged as NN architectures/fallbacks, `N/A`, or empty are skipped. Formula strings are evaluated for selected symbolic-capable methods, including `SymbolicEngineWithLLM` and `HybridDiscoverySystem v50_2`. As a result, NN/fallback rows can have missing far-region scores while formula-capable rows have numeric scores.

**Scientific consequence.** This is not an apples-to-apples comparison of the end-to-end predictors. A hybrid system's formula component may be scored even when the in-domain result came from an ensemble or NN path; alternatively, the final NN/hybrid predictor may not be scored at all. Missingness can also be method-dependent, so aggregate comparisons may select different subsets of equations for different methods.

**Required interpretation/reporting.**
- Evaluate the exact callable/predictor that produced the in-domain prediction, using the same interface and preprocessing in the far region.
- If a method cannot produce a far-region prediction, report it as a method failure or unavailable outcome with an explicit reason; do not silently drop it from a cross-method aggregate.
- Publish per-method denominators and the exact set of cases contributing to every aggregate.
- Do not label a symbolic subcomponent score as the score of the complete hybrid system.

### S5 — The far-region R² helper applies a post-hoc sign flip

**Evidence.** The `_far_r2()` helper computes raw R², and when it is negative it also computes R² using `-y_pred`. If the sign-flipped score is better, the helper returns that value.

**Scientific consequence.** Negating the prediction changes the model. It is not a harmless metric normalization: a formula with the wrong sign can appear to perform better after the evaluator repairs its output using the observed targets. The reported score no longer measures the predictor that was actually evaluated in the first place.

**Required interpretation/reporting.**
- Use raw, unmodified predictions for the primary R².
- If a sign-invariant diagnostic is scientifically desired, label it separately, retain the raw score, and define the diagnostic before examining results.
- Never silently replace raw model performance with the better of the two signs.

### S6 — The extrapolation error ratio needs its components alongside it

**Evidence.** `calculate_extrapolation_error` reports a percentage based on (100 \times RMSE_{far}/RMSE_{train}), returning no value when the training RMSE is non-positive.

**Scientific consequence.** The ratio is unstable when training RMSE is very small and can look extreme even when absolute far-region error is modest. Conversely, two methods with the same ratio may have very different absolute errors. Since the denominator is method-specific, the ratio also entangles extrapolation degradation with in-domain fit quality.

**Required interpretation/reporting.**
- Report `RMSE_train`, `RMSE_far`, and their ratio together.
- Retain the raw far-region error as a primary quantity.
- Explain the handling of zero/near-zero training RMSE and missing values.
- Avoid treating ratio thresholds as universal scientific categories without calibration to target scale and task.

### S7 — R² alone does not establish scientific equation recovery

**Evidence.** The benchmark/reporting paths place substantial emphasis on predictive R² and thresholds such as 0.9/0.99. The inspected scoring path does not establish that a high predictive score necessarily corresponds to recovery of the intended symbolic law.

**Scientific consequence.** Different expressions can be nearly indistinguishable on a restricted sample range. A model can interpolate accurately while having incorrect structure, constants, dimensions, sign, asymptotic behaviour, or physical constraints. This is particularly consequential in extrapolation and scientific-discovery claims.

**Required interpretation/reporting.**
- Separate predictive accuracy from symbolic/formula recovery.
- Where ground-truth equations are available, report a normalized symbolic-equivalence or parameter-recovery assessment in addition to prediction metrics.
- Check units/dimensional consistency, sign, domain restrictions, constants, singularities, and limiting behaviour where relevant to the equation.
- Treat numerical agreement on sampled points as evidence of fit, not proof of scientific discovery.

### S8 — Domain-specific exclusions change the estimand

**Evidence.** `run_hybrid_system_benchmark.py` defines a set of structurally intractable DeFi cases (including AMM arbitrage profit, Options Delta, Black-Scholes Call Price, Put option intrinsic, and Impermanent loss breakeven) that are excluded from its standard aggregate. The source also describes some cases as piecewise or collapsed to one side of a boundary.

**Scientific consequence.** Exclusion may be justified when the sample design makes a case degenerate or the target is structurally unsuitable for the evaluated method. However, the aggregate then estimates performance on the retained subset, not on the full benchmark. If exclusions differ by method or are not surfaced, aggregate comparisons can mislead.

**Required interpretation/reporting.**
- List exclusions and reasons adjacent to the headline aggregate.
- Report the number of included, excluded, failed, and missing cases.
- Ensure the same case inclusion rule is applied across methods.
- Do not silently generalize a filtered aggregate to the complete task set.

---

## 4. Structural and reproducibility findings

These are not merely code-quality observations: each can affect the population, method identity, or provenance of the scientific result.

### R1 — Deduplication by test-case key can overwrite distinct records

The hybrid benchmark's final report builds a dictionary keyed by `test_case`. If more than one legitimate record exists for a case (for example, distinct seed, shard, method run, or rerun), a later record can overwrite an earlier one. Unless the key is guaranteed unique by construction, this destroys provenance and can change aggregate results silently.

**Required control:** use a composite record identity that includes at least experiment, case, method/path, seed, split, and run identifier where applicable. If the analysis intentionally collapses repeats, define the aggregation rule explicitly and retain the underlying records.

### R2 — Resume checks based on file presence or record counts do not prove complete coverage

The benchmark runner's resume logic treats some output files with at least one record as complete and treats the extrapolation output as complete when the expected number of entries (73) is present. Existence/count checks do not prove that records are unique, belong to the current protocol/version, contain all expected cases, or were produced successfully rather than partially.

**Required control:** validate against the expected case-ID set, verify uniqueness and required fields, and record run/configuration provenance. A count of 73 is not sufficient if duplicate IDs can occur.

### R3 — Workflow sharding and checkpointing improve operability but need scientific provenance

The CI workflow uses a plan → worker matrix → per-shard artifacts architecture, checkpoint seeding, resume filters, and a safety-net extraction path. These mechanisms are useful for long-running jobs, but they introduce multiple paths by which records can enter a final result directory.

**Scientific risk:** partial, stale, duplicated, or cross-run records may be consolidated unless the result identity and provenance are checked at merge time.

**Required control:** every record should carry the experiment ID, source commit, workflow run ID, shard ID, task/case ID, seed, split definition, configuration hash, method version, and completion status. Consolidation should reject incompatible provenance rather than merge it silently.

### R4 — Workflow defaults are not a substitute for recording effective runtime settings

The inspected workflow exposes inputs such as seeds, sample count, shard count, and PySR settings; defaults include 200 Feynman samples, a 900-second method timeout, and a 1100-second Feynman timeout. Some shard counts are overridden by experiment-specific rules. The workflow also injects a reproducibility configuration at runtime.

**Scientific risk:** a workflow input value may differ from the effective value after overrides or environment/config loading. Reproduction requires the effective settings, not only the dispatch form values.

**Required control:** save the fully resolved configuration and effective seed list with every result bundle. Include timeout events and resource-limit failures in the result table rather than treating them as ordinary missing values.

### R5 — The experiment catalogue and workflow dispatch surface are not identical

`exp2_five` exists in `config/experiments.yml`, but it is not one of the listed dispatch choices in the inspected `ci_runner_repro.yml`. This may be intentional (for example, a post-processing-only or separately invoked workflow), but the route from the catalogue entry to a reproducible run should be documented.

**Required control:** document the supported execution entry point for every catalogue ID and validate that the workflow/config/runner mappings agree. This is a discoverability and reproducibility issue, not a scientific defect in the experiment itself.

### R6 — Missing values and failures must not disappear from method comparisons

The comparative far-region path can skip NN/fallback outputs. The hybrid report also distinguishes selected decision groups and has fallback metric fields. Across these paths, a numeric aggregate can conceal that methods were scored on different case subsets or that one method failed to produce a prediction.

**Required control:** publish a coverage matrix per method: attempted, completed, scored, skipped, timed out, invalid prediction, and excluded. Every metric should include its denominator and the case IDs behind it. Never convert “not evaluated” into a zero score or silently omit it.

### R7 — Randomness and cache independence require end-to-end verification

The all-domain implementation includes deterministic LLM-call handling where supported, a per-instance formula cache, and a `no_cache` option intended to keep PureLLM and Hybrid evaluations independent. The NN path accepts a seed, but its own comments note that the seed is not currently exposed by the relevant test set and that the winning path often bypasses NN.

**Scientific risk:** reproducibility of one component does not imply reproducibility of the full pipeline. API model/version changes, fallback paths, cache state, random NN initialization, data shuffling, and process-level seeds can all affect results.

**Required control:** record model/API identifier, prompt/version, cache setting, seed, package versions, and fallback usage per case. Ensure all stochastic components are seeded and that independent baseline/hybrid runs do not share cached target-informed outputs.

---

## 5. Exp2-specific interpretation

### `exp2_feynman`

Treat this as the core Feynman benchmark. The key questions are whether the same split and scoring population are used for all compared systems, whether formula generation receives training-only information, and whether the metric is computed on a genuinely held-out set. High R² should not be equated with equation recovery.

### `exp2_feynman_extrap`

Interpret the existing extrapolation comparison according to the actual split construction: first-feature ordering, far-region bounds, and the exact predictor being evaluated. The sign-flip behaviour and formula-only far evaluator are especially important here. A result table should show raw far R² and absolute far RMSE, plus train RMSE and the ratio, with coverage denominators.

### `exp2_feynman_pca`

This is configured as “PCA 40/60 vs random 80/20”. The split protocol is part of the scientific treatment, so comparisons must make clear that the two arms differ in split strategy and potentially in training fraction. A 40/60 PCA split and a random 80/20 split do not isolate the effect of PCA alone if the train/test proportions also differ. The CI workflow comments describe integrity gates for split application, protocol parity, and baseline locking; those gates are useful structural controls, but passing them does not by itself establish scientific equivalence of the two split conditions.

### `exp2`

The catalogue calls this “all-30 multi-domain”. Aggregate conclusions should be accompanied by per-domain and per-equation results. A pooled mean can hide systematic differences in equation structure, scale, domain difficulty, and method execution path.

### `exp2_five`

This is a five-system comparison using Exp2 data. Its scientific validity depends on identical case sets, target transformations, split definitions, and scoring interfaces across all five systems. A shared input dataset does not guarantee comparable evaluation if one system is scored through a formula parser, another through an NN output, and another through a different fallback path. The exact five-system runner/aggregator should be checked for consistent denominators and predictor parity before using its ranking as evidence of general superiority.

---

## 6. Priority of the existing audit findings

| Priority | Finding | Why it matters |
|---|---|---|
| Critical | S2: verify training/validation/test boundary for selection and blend weights | Potentially invalidates generalization estimates if test targets influence selection |
| Critical | S4: evaluate the final predictor consistently in extrapolation | Current far scores may not represent the method named in the table |
| Critical | S5: remove post-hoc sign flip from primary metric | Changes the predictor after observing target agreement |
| High | S1: expose actual LLM/NN/ensemble execution path | Prevents attributing LLM-only outcomes to hybridization |
| High | R1/R2/R3: preserve record identity and validate complete provenance | Prevents silent overwrites and mixed/partial aggregates |
| High | S3: accurately scope extrapolation claims | First-coordinate OOD is narrower than multidimensional extrapolation |
| High | S6: report absolute errors alongside ratio | Avoids unstable or misleading ratio-only interpretation |
| Medium | S7: separate symbolic recovery from predictive fit | Prevents overclaiming scientific discovery |
| Medium | S8/R6: publish exclusions, failures, and denominators | Makes the evaluated population transparent |
| Medium | R4/R5/R7: record effective configuration and execution entry points | Improves reproducibility and auditability |

---

## 7. Minimal corrections to the existing programme

These are corrections to interpretation, evaluation, and record integrity for the already configured Exp2 programme. They do not add or rename experiments.

1. **Make method identity explicit in outputs.** Persist the actual execution decision and whether each component was run and contributed. Represent skipped components as not applicable, not synthetic performance.
2. **Complete the split-boundary trace.** Follow the current benchmark call chain into `hybrid_predict` and `PureLLMBaseline.generate_formula`. Record which rows are used for fitting, selection, validation, and final scoring.
3. **Lock selection before final scoring.** Candidate choice and blend weights must be determined without final-test targets. Score once on the untouched test partition.
4. **Use one predictor interface for extrapolation.** Score the exact final callable for each method. If that is impossible for a method, report a failure/missing result with a reason and retain it in coverage denominators.
5. **Restore raw metric integrity.** Remove sign-flipped R² from the primary score. Report raw R², train RMSE, far RMSE, and ratio separately.
6. **Make split semantics explicit.** Label the current sorted split as first-feature extrapolation. Preserve per-case ranges and the feature used to order the data.
7. **Make aggregation lossless.** Preserve repeated runs and seeds; aggregate them only in a declared second step. Validate expected case IDs rather than relying on file existence or row counts.
8. **Publish coverage and exclusions.** Every table should include per-method denominators, failures, timeouts, skipped paths, and excluded cases with reasons.
9. **Persist effective provenance.** Store source commit, workflow run/shard, seed, resolved config, split, model/version, cache state, and method path alongside each result.
10. **Separate predictive and symbolic claims.** Present prediction metrics and formula-recovery/physical-validity checks as distinct outcomes.

---

## 8. Questions still requiring direct trace or result-level validation

The following are intentionally left open rather than guessed:

- Does the actual `exp2_feynman` caller pass training-only arrays or the final test arrays into `hybrid_predict`?
- Does the delegated PureLLM formula-generation path use `X,y` for coefficient fitting or target-informed refinement, and if so, on which split?
- Does the `exp2_feynman_extrap` report score the exact same predictor used for the corresponding in-domain result, or a formula-only reconstruction?
- Does `exp2_five` enforce identical cases, splits, transformations, and denominators across all five systems?
- Are the result files currently in the repository complete, unique, and generated from a single compatible protocol/configuration?
- Are seeds consistently propagated to every stochastic component in every active Exp2 execution path?

These require a complete call-chain inspection and/or artifact-level audit. They should not be answered from method names, comments, or aggregate tables alone.

---

## 9. Scope and limitations

This is a static source-code audit of the configured Exp2 workflow and the benchmark/hybrid paths inspected in the repository. It is not a rerun, statistical reanalysis, or independent verification of the numerical result files. The report distinguishes confirmed code behaviour from unresolved risks. In particular, data leakage is **not** declared proven without the caller-to-split trace.

The audit does not add experiments, alter the Exp2 design, or recommend replacing the existing programme. Its purpose is to establish what the current code actually evaluates and what claims the resulting measurements can support.

---

## 10. Source files reviewed

- [CI runner workflow](.github/workflows/ci_runner_repro.yml)
- [Experiment catalogue](config/experiments.yml)
- [Run dispatcher](run_all.sh)
- [Comparative suite benchmark](hypatiax/experiments/benchmarks/run_comparative_suite_benchmark_v2.py)
- [Hybrid system benchmark](hypatiax/experiments/benchmarks/run_hybrid_system_benchmark.py)
- [All-domain LLM+NN implementation](hypatiax/core/generation/hybrid_all_domains_llm_nn/hybrid_system_llm_nn_all_domains.py)

Repository links:
- https://github.com/sednabcn/LLM-HypatiaX-DEV/blob/master/.github/workflows/ci_runner_repro.yml
- https://github.com/sednabcn/LLM-HypatiaX-DEV/blob/master/config/experiments.yml
- https://github.com/sednabcn/LLM-HypatiaX-DEV/blob/master/run_all.sh
- https://github.com/sednabcn/LLM-HypatiaX-DEV/blob/master/hypatiax/experiments/benchmarks/run_comparative_suite_benchmark_v2.py
- https://github.com/sednabcn/LLM-HypatiaX-DEV/blob/master/hypatiax/experiments/benchmarks/run_hybrid_system_benchmark.py
- https://github.com/sednabcn/LLM-HypatiaX-DEV/blob/master/hypatiax/core/generation/hybrid_all_domains_llm_nn/hybrid_system_llm_nn_all_domains.py
