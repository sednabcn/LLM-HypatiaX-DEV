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


---

# Addendum — cross-experiment scientific investigation of the existing Exp2 programme

**Purpose of this addendum.** The first version concentrated too narrowly on the comparative runner and the all-domain LLM+NN predictor. This addendum evaluates the wider existing Exp2 programme against the five internal mechanism layers and the three evidence stages in the investigation brief. It does not create an experiment, rename an experiment, or replace the existing design. It also corrects several interpretations that become clearer when the Protocol-30, PCA, five-system, and symbolic-engine paths are read together.

## 11. Cross-experiment view: what the existing programme can and cannot answer

| Existing protocol / result stream | What it already probes | Current scientific value | Main limitation in the inspected implementation/evidence |
|---|---|---|---|
| `exp2_feynman` / random 80/20 | Multi-domain interpolation and method comparison on the 30-equation suite | Baseline comparison across six methods | The reported (R^2) is not sufficient to establish equation recovery; some named methods do not execute the mechanism their names suggest; PureLLM is partly hardcoded |
| `exp2_feynman_extrap` | Generalisation beyond an ordered training region | Directly probes extrapolation failure | The v2 split orders by `X[:, 0]`; the far-region evaluator has method-dependent formula support and a sign-flip correction |
| `exp2_feynman_pca` | PCA-directed 40/60 train/held-out geometry | Tests a different, more aggressive holdout geometry | It is not a controlled PCA-only comparison against random 80/20: both geometry and training fraction change; far-region scores are not available consistently for all methods |
| `exp2` / Protocol-30 all-30 suite | Multi-domain equation cohort across mechanics, thermodynamics, optics, electromagnetism, electrostatics, magnetism, quantum, biology, chemistry, electrochemistry, and probability | Provides breadth beyond a single domain and supports case-level failure analysis | The cohort is a custom 30-equation suite, not an independent unseen-family test; aggregate counts conceal large per-equation differences |
| `exp2_five` | Five-system comparison using the Exp2/Protocol-30 data | Useful for comparing the systems' reported interpolation fits | Its generated extrapolation table has zero valid far-error values for all five systems; no extrapolation statistical test is therefore available |
| Existing Rabi-frequency case records | A focused, interpretable quantum-physics failure case across random/PCA/extrapolation outputs | Shows how an apparently perfect reported fit can fail in the held-out region | It is a case-level diagnostic within existing Exp2 runs, not evidence of a standalone repeated case study or a causal intervention |
| `suppB` noise sweep and `suppB_sc` sample-complexity sweep | Noise sensitivity and sample-count sensitivity on the existing 30-equation cohort | Adds robustness evidence under the tested settings | Noise range is limited; threshold definitions vary across tables/runs; noisy sample-complexity runs above (n=50) are not available |

The current programme therefore has meaningful coverage of predictive fit, domain variation, noise, sample count, and more than one extrapolation geometry. It does **not yet** isolate the causal contribution of LLM guidance, symbolic-search choices, or scientific constraints. Nor does it yet provide uniform end-to-end extrapolation measurements for all systems.

### Important distinction between the two extrapolation geometries

The earlier finding that `build_extrap_split()` sorts on `X[:, 0]` applies to the v2 comparative-suite extrapolation helper. It should not be generalised to every Exp2 split:

- The `exp2_feynman_extrap` / v2 helper sorts by the first input coordinate and constructs a bounded far region from that ordering. This is first-feature extrapolation.
- The `exp2_feynman_pca` runner explicitly replaces the random split with `pca_directed_split(test_size=0.6)`. Its disclosure file records a 40% train / 60% held-out split and confirms that random 80/20 was not used.
- PCA-directed splitting is a principal-component direction protocol. It is not, by itself, a complete one-feature-at-a-time directional suite plus a joint-direction suite.

A previous investigation note refers to a separate multi-direction protocol intended to produce ten equation-direction records and a smoke run producing only three. I could not locate the corresponding protocol specification or run artifact in the current repository tree during this pass. That 3/10 coverage statement is therefore recorded as **reported but not independently verified**, not as a confirmed current-run result. The PCA protocol must not be silently treated as proof that all individual feature directions were tested.

## 12. Five mechanism layers: source-level assessment

### A. LLM guidance and candidate generation

**What the code offers.** `HybridDiscoverySystem` supports `none`, `seed`, `hybrid`, and `fallback` modes and exposes an `llm_n_candidates` parameter. The architecture can therefore support different ways of using LLM suggestions to configure or seed symbolic search.

**What the Exp2 runner actually executes.** In the inspected comparative-suite subprocess:
- The `SymbolicEngineWithLLM` benchmark arm is explicitly constructed with `llm_mode="none"`. The source comment explains that `hybrid` mode can return the LLM answer directly above an R² threshold and skip PySR, so the benchmark deliberately disables that mode.
- The `HybridDiscoverySystem v50_2` arm constructs `HybridDiscoverySystem(discovery_config=..., max_retries=...)` without passing `use_llm=True`. In the class constructor, `use_llm` defaults to false and the active mode is then set to `none`. Thus this Exp2 call path is pure PySR plus its validation/workflow layer, not an LLM-guided PySR hybrid.
- The separate `HybridSystemLLMNN all-domains` arm is genuinely an LLM+NN architecture, but the Feynman physics `force_llm` override can skip the NN and return an LLM-only result.
- The PureLLM baseline is not a clean live-LLM baseline for all Protocol-30 cases. The main paper's source audit states that 11/30 rows bypass the LLM: eight use the exact ground-truth form from the benchmark protocol, and three use a fixed form whose parameters are least-squares fitted to test data. The latter is target-informed test fitting; those rows cannot be used as independent test performance. The eight exact-form rows are also not algorithmic LLM discoveries.

**Scientific consequence.** A comparison table with labels such as “SymbolicEngineWithLLM”, “HybridDiscoverySystem”, “Hybrid”, and “PureLLM” does not imply that the compared rows represent live LLM guidance, LLM+PySR cooperation, or independently generated LLM solutions. In the inspected Exp2 wrapper, two symbolic methods are running with LLM guidance disabled; one LLM+NN method may bypass the NN; and part of PureLLM is hardcoded or fitted using test data.

**Audit judgement:** this is a confirmed method-identity and baseline-validity issue, not merely a theoretical risk. Exp2 does not, in its current runner configuration, isolate the contribution of LLM guidance to HybridDiscovery/PySR. Any claim that it demonstrates an LLM-guided symbolic-search advantage is unsupported by this call path.

**Evidence needed in each result record:** requested and active LLM mode, whether an API call actually occurred, model/version, prompt hash, candidate count, candidate expressions and provenance, operator restrictions, whether the NN ran, and which component contributed to the final prediction.

### B. Symbolic search and optimization

**What the implementation does.** The symbolic methods use PySR with configurable operators, populations, parsimony, iterations, timeouts, and retries. The `HybridDiscoverySystem` implementation retries discovery with seeds derived from the attempt index and retains the best result according to the returned R². The benchmark wrapper derives an adaptive iteration budget from output-scale spread, input dimension, and metadata such as operator depth/difficulty; it also passes a large PySR budget and multiple populations. The `SymbolicEngineWithLLM` subprocess can emit a `pareto_top5` trace, showing several candidate expressions for that method.

**What remains hidden.** The v50_2 result path persists the selected expression and summary metrics, but the Exp2 run logs do not provide a consistent candidate-by-candidate trace for every equation: proposal source, candidate rejection reason, validation outcome, complexity, fit, and resource cost are not uniformly retained. A final “best” expression cannot explain whether the search failed because the correct expression was never proposed, was proposed but discarded, was unreachable under the operator grammar, or was lost through constant optimization.

**Scientific consequence.** Without candidate-level traces, search failures are difficult to attribute to LLM priors, operator grammar, search budget, premature convergence, or numerical optimization. The current adaptive budget also means compute effort is task-dependent. That may be sensible operationally, but method comparisons need to disclose the effective budget per case and cannot be interpreted as equal-budget comparisons merely because all methods share an outer timeout.

**Audit judgement:** symbolic search is strongly represented as an implementation component, but mechanism attribution is partial. The Exp2 logs show selected expressions and, for some arms, a Pareto top-five trace; they do not provide a uniform full search history across methods.

### C. Scientific constraints and equation validity

**What the implementation offers.** The repository contains a layered validation stack:
1. symbolic validation (syntax, undefined variables, symbolic pathologies);
2. dimensional validation using variable-unit mappings;
3. domain validation;
4. numerical validation for non-finite values, overflow, and underflow.

The dimensional validator accepts variable units and optional bounds; the ensemble validator accepts variable definitions, units, and test data. Protocol-30 metadata includes equation units/descriptions and structural hints for at least some cases.

**What this does not establish.**
- The presence of validator classes does not establish that every Exp2 equation supplied complete unit mappings, bounds, or physical constraints.
- A validator interface accepting metadata does not prove that the metadata were populated, passed through the benchmark adapter, and acted on in a given result.
- The v50_2 path runs symbolic discovery and then validates the discovered expression; this is not equivalent to constraining every PySR generation/mutation step by dimensional or physical rules.
- The default physics-aware fallback is disabled in the class constructor. The existence of a physics-aware implementation is not evidence that it participated in the Exp2 results.
- The saved Exp2 result tables do not consistently expose per-layer validation scores, supplied metadata, rejected candidates, or the reason a candidate passed/failed.

**Scientific consequence.** A high (R^2) or a passing validation score cannot, without the actual unit/constraint inputs and validator outputs, establish full physical validity. Missing units or bounds weaken the meaning of a “valid” result; post-search validation can reject an invalid candidate but does not show that scientific constraints guided the search toward the right law.

**Audit judgement:** the repository has useful scientific-validation infrastructure, but Exp2 evidence for its coverage and causal influence is incomplete. The existing 30-equation suite should be audited case-by-case for metadata completeness and validation outcomes before claiming systematic physical validity.

### D. Generalisation and extrapolation

The existing programme has more than one relevant condition: random 80/20 interpolation, first-coordinate extrapolation, PCA-directed 40/60 holdout, and the related noise/sample-complexity sweeps. These conditions should be kept distinct.

**Protocol-30 PCA result.** The main paper reports HybridDiscoverySystem v50_2 at 21/30 under the random 80/20 method-reported score, 18/30 under the PCA method-reported score, but only 13/30 on the held-out 60% when the held-out score is recomputed. The PCA result table is explicitly generated from `pca_test_r2`. Four equations that passed the method-reported column fail on held-out data, and two have no valid held-out score. Thus the method-reported score is not interchangeable with held-out generalisation.

**Rabi-frequency case.** The random-split table reports (R^2=1.0000) for Rabi frequency, while the PCA held-out table reports (R^2=-13.1173) (failure). The main paper identifies Rabi frequency among the cases that pass the method-reported PCA score but fail on held-out observations. This is a concrete example of interpolation/reported-fit success not implying extrapolation reliability. It is a useful existing case for tracing variable scaling, operator choices, and constant fitting; it should not be described as a new standalone experiment.

**Evaluator asymmetry.** The Protocol-30 paper notes that formula-based held-out evaluation is invalid for some methods: Python `def` formula outputs are mis-evaluated by the runner (including an incorrect (e^x) result for one-variable functions and failures for multi-variable functions), while NN and some hybrid methods do not return formula strings. Consequently, valid held-out scores exist for only a subset of methods. The 13/30 HybridDiscovery held-out result is informative for that method, but it does not constitute a complete six-method ranking on the same held-out metric.

**Noise and sample complexity.** Supplementary B reports noise levels from 0 to 1% and noiseless sample counts from (n=50) to (1000). It explicitly notes that noisy (n>50) runs are unavailable and that per-run tables mix recovery thresholds from 0.95 to 0.999999. It also notes that ImprovedNN changes from 0/30 to 29/30 under different thresholds at zero noise, illustrating that threshold choice can dominate the apparent trend. Cross-condition robustness claims must therefore use one fixed threshold and must disclose unavailable conditions.

**Audit judgement:** generalisation is a strong existing theme, but the evidence is uneven by method and protocol. Do not collapse random interpolation, first-axis extrapolation, PCA holdout, noise robustness, and sample complexity into one “generalisation” score.

### E. Evaluation and reproducibility

The existing runner has useful controls—sharding, checkpoints, timeouts, resume, and logs—but scientific reproducibility requires more than successful workflow completion.

**Confirmed Protocol-30 issues.**
- The PureLLM baseline's hardcoded and test-fitted rows invalidate a naïve all-30 baseline interpretation.
- The PCA held-out evaluator is not method-neutral because it depends on formula-string availability and contains a documented function-evaluation defect.
- The five-system `exp2_five` extrapolation table reports (n=0) for all five methods. Its statistical-test table explicitly says “NO DATA”; the supplement explains that neither Hybrid v50_2 nor NN has even one successful finite extrapolation-error measurement. Therefore no extrapolation statistical test is reported for `exp2_five`.
- The generated `exp2_five` performance table is labelled interpolation and reports train (R^2), not held-out extrapolation performance. It cannot substitute for the missing extrapolation comparison.
- The `exp2_five` result set contains multiple timestamped files/shards. Aggregation must establish which canonical files and exact cases contribute to each table; the presence of multiple files is not itself evidence that they are independent replicates.

**Statistical interpretation.** A per-equation table with one result per equation is not a multi-seed estimate of stochastic stability. Confidence intervals computed over equations describe variation across the chosen equation cohort, not repeated-run uncertainty for the same equation. The five-system extrapolation statistical test is absent because the needed finite paired data are absent; it must not be paraphrased as “no significant difference.” It is “not estimable from the current data.”

**Audit judgement:** reproducibility infrastructure is substantial, but current result provenance, method-specific missingness, baseline contamination, and lack of repeated runs constrain the strength of inferential claims.

## 13. Causal evidence: static audit, runtime instrumentation, controlled intervention

The three stages in the investigation brief are retained as an evidence standard for the existing programme.

| Evidence stage | What exists in the current Exp2 work | What it supports | What is still missing |
|---|---|---|---|
| Static source audit | Benchmark runners, method adapters, split utilities, symbolic engines, validator classes, experiment configs, and documented source corrections | Identifies actual method modes, split definitions, budget policies, and post-search validation | A single call-chain map linking each Exp2 ID to the exact method constructor, metadata, split arrays, scoring function, and result writer |
| Runtime instrumentation | Per-run logs, task/domain JSON files, adaptive PySR traces, some `pareto_top5` records, timings, and checkpoints | Shows selected expressions, some search settings, run completion, and case-level failures | Uniform prompt/candidate traces, LLM-call records, candidate rejection/validation traces, per-component timings, token/compute/memory use, and effective budget per method/case |
| Controlled interventions | Existing arm comparisons and different split/noise/sample-size conditions | Shows performance differences under the configured arms/conditions | A clean one-mechanism-at-a-time comparison that holds data, split, search budget, and scoring constant while changing only guidance, candidate diversity, search budget, or constraint enforcement |

The existing three-arm structure of `exp2-feynman-extrapolation` should be interpreted as a method comparison, not automatically as a causal mechanism ablation. A difference between arms can arise from different architectures, search budgets, training information, output representations, or scoring paths. Similarly, the random 80/20 versus PCA 40/60 comparison changes both holdout geometry and training fraction; it does not isolate PCA direction alone.

No new experiment is proposed here. The existing protocols should be used to identify which mechanism claims are already testable and which require improved trace collection or matched analysis before making causal claims.

## 14. Existing Exp2 findings: evidence register

The register below separates code-level facts, recorded run evidence, and unresolved hypotheses. It is intentionally not a list of new experiment proposals.

| Component / existing ID | Mechanism observed | Limitation hypothesis / scientific consequence | Evidence status |
|---|---|---|---|
| `SymbolicEngineWithLLM` arm in `exp2`, `exp2_feynman_pca`, `exp2_five` | Benchmark subprocess forces `llm_mode="none"` | LLM-guidance contribution is not being tested by this arm despite the class name | **Confirmed from source** |
| `HybridDiscoverySystem v50_2` arm | Runner omits `use_llm=True`; constructor default is false and active mode becomes `none` | This Exp2 arm is PySR with the v50_2 workflow/validation layer, not an LLM+PySR hybrid | **Confirmed from source** |
| `HybridSystemLLMNN all-domains` arm | `force_llm` may skip NN for Feynman physics cases | “Hybrid” aggregate can largely or wholly represent LLM-only execution on those cases | **Confirmed from source; case prevalence requires result aggregation** |
| PureLLM baseline in Protocol-30 | 11/30 rows bypass live LLM; 8 use exact ground-truth forms, 3 fit parameters to test data | Baseline is not a clean live-LLM comparator; test-fitted rows are contaminated | **Documented in paper/source audit; must remain excluded or separately labelled** |
| PySR search in v50_2 | Adaptive iteration budget, multiple retries; best result selected by R² on the supplied arrays | Training-fit selection can favour overfit candidates; effective compute differs by task | **Confirmed source behaviour; impact on held-out performance needs case-level analysis** |
| Scientific validators | Symbolic, dimensional, domain, and numerical validators exist and accept units/bounds/test data | A class/API does not prove complete constraints were supplied or enforced during search | **Infrastructure confirmed; per-case activation/coverage unresolved** |
| `exp2_feynman_extrap` | Sorts on first input coordinate | First-axis OOD may miss other directions and joint shifts | **Confirmed from source** |
| `exp2_feynman_pca` | PCA-directed 40/60 split | More demanding held-out geometry, but differs from random 80/20 in both geometry and train fraction | **Confirmed from source and disclosure JSON** |
| Protocol-30 Rabi frequency | Random table (R^2=1.0000); PCA held-out table (R^2=-13.1173) | Near-perfect reported fit can coexist with severe held-out failure | **Confirmed in generated result tables** |
| Protocol-30 held-out evaluation | Function-string parser fails/mis-evaluates some method outputs; NN outputs may not expose formulas | Method comparison uses non-uniform evaluation availability | **Documented in main paper; exact affected cases are enumerated there** |
| `exp2_five` extrapolation | All five systems have (n=0) valid extrapolation-error values | No extrapolation ranking or significance test is estimable | **Confirmed in generated tables and supplement** |
| `suppB` / `suppB_sc` | Noise and noiseless sample-count sweeps | Robustness is only established within tested noise/sample settings and a fixed threshold | **Existing data documented; thresholds/coverage need careful harmonisation** |
| Multi-direction protocol mentioned in prior investigation notes | Intended feature-wise plus joint directional coverage; reported smoke coverage 3/10 | The current repository checkout does not expose the corresponding spec/run artifact, so completeness cannot be assessed | **Unverified reference; do not treat 3/10 as confirmed current evidence** |

## 15. Required runtime evidence for the existing programme

The current logs already demonstrate that useful runtime instrumentation is feasible: the symbolic-engine trace can expose adaptive iteration counts, PySR timeouts, operator/feature transformations, and a Pareto top-five list. The same evidence should be made consistent across existing methods rather than introducing another benchmark.

For each equation × method × split record, the evidence needed to interpret existing results is:

- **Identity and provenance:** experiment ID, equation ID/domain, source commit, run/shard ID, seed, split protocol and exact train/held-out row identifiers.
- **LLM guidance:** whether the API was called; model/version; prompt/template hash; raw candidate list; candidate source; temperature; operator/search restrictions; and whether the final formula descended from an LLM proposal.
- **Symbolic search:** operator set, constants/initialisation, population size, iteration count, retry seeds, stopping reason, Pareto candidates, objective values, complexity, and time per candidate/search stage.
- **Scientific validation:** exact units, bounds, variable descriptions, physical/domain constraints supplied; each validator's score and rejection reason; and whether validation was used only after search or during candidate generation.
- **Hybrid routing:** whether LLM, NN, PySR, or ensemble components ran; predictions from each component; routing decision; blend weights; fallback reason; and the exact final predictor.
- **Evaluation:** training, validation, and final held-out scores computed on named disjoint arrays; raw predictions; absolute errors; missing/failure reason; and denominator/case inclusion.
- **Resources and reproducibility:** wall time, API tokens/cost, CPU/GPU/memory, timeout, package/model versions, effective resolved configuration, and cache status.

These fields make it possible to distinguish: (i) a candidate was never generated; (ii) it was generated but excluded by grammar/constraints; (iii) it was generated but lost during optimization or selection; (iv) it was selected but failed physical validation; or (v) it fit training data but failed independent extrapolation.

## 16. Integrated scientific conclusions and claim boundaries

The existing Exp2 programme can support the following cautious conclusions:

1. **The programme does test multiple regimes.** Random interpolation, first-coordinate extrapolation, PCA-directed 40/60 holdout, multi-domain equations, noise levels, and sample counts are all represented in existing configurations or result streams.
2. **Extrapolation failure is real and case-dependent.** The Rabi-frequency example is a concrete case where the random result is near-perfect while the PCA-held-out score is strongly negative. This supports the need to separate fit from generalisation.
3. **The current method labels overstate mechanism coverage.** In the Exp2 runner, the `SymbolicEngineWithLLM` and `HybridDiscoverySystem v50_2` arms execute with LLM guidance disabled; the all-domain LLM+NN arm can bypass the NN. The current comparison therefore does not cleanly establish the contribution of LLM-guided symbolic search or genuine LLM–NN cooperation.
4. **The PureLLM comparison is not clean across all Protocol-30 equations.** Hardcoded ground-truth formulas and test-fitted parameters must be disclosed and excluded from any claim about live LLM discovery.
5. **Scientific-validity infrastructure exists, but scientific-validity evidence is incomplete.** The validator stack is useful, but per-case units, bounds, domain constraints, validator outputs, and search-time enforcement are not uniformly demonstrated in the Exp2 result artifacts.
6. **The five-system extrapolation comparison is presently unavailable, not negative.** With zero finite far-error observations for the five methods, no extrapolation ranking or significance test can be claimed from `exp2_five`.
7. **Existing arm comparisons are not yet causal mechanism tests.** They compare configured systems, but they do not isolate a single internal mechanism under matched data, search budget, and evaluation conditions.

Accordingly, the strongest current interpretation is that Exp2 provides a useful comparative and failure-discovery foundation, but it does not yet establish a general causal explanation of hybrid advantages. The main barriers are method-identity ambiguity, baseline contamination, inconsistent held-out evaluation, incomplete candidate/validator traces, and absent extrapolation coverage in `exp2_five`.

The existing Exp2 programme should remain the object of investigation. The next analytical work is to reconcile each existing result with its actual execution path and evidence register, not to create another experiment.

## 17. Additional source files and artifacts reviewed for this addendum

- `hypatiax/experiments/benchmarks/run_comparative_suite_benchmark_v2.py`
- `hypatiax/experiments/benchmarks/run_comparative_suite_benchmark_pca.py`
- `hypatiax/protocols/experiment_protocol_all_30.py`
- `hypatiax/tools/symbolic/hybrid_system_v50_2.py`
- `hypatiax/tools/symbolic/symbolic_engine.py`
- `hypatiax/tools/validation/dimensional_validator.py`
- `hypatiax/tools/validation/ensemble_validator.py`
- `hypatiax/data/results/comparison_results/feynman-tests/exp2_pca_4060/split_protocol_disclosure.json`
- `hypatiax/data/results/comparison_results/feynman-tests/exp2_pca_4060/exp2_pca_4060_run.log`
- `paper/tables/randomsplit.tex`
- `paper/tables/pcasplit.tex`
- `paper/tables/five_system_exp2five_performance.tex`
- `paper/tables/five_system_exp2five_extrapolation.tex`
- `paper/tables/five_system_exp2five_stat_tests.tex`
- `paper/supp_benchmark_report.tex`
- `paper/jmlr_paper_main.tex`
- `paper/post_submission_report.tex`



### Clarification to Sections 12B and 12C — candidate visibility and “typed contracts”

The HybridDiscovery architecture can instantiate `SymbolicEngineWithLLM` when `use_llm=True` and an API key is available. In that architecture, the inner engine returns a selected discovery result; the outer workflow then validates that result. This creates a candidate-visibility limitation: unless the engine explicitly returns and the runner persists the full candidate set, the outer validator cannot independently compare every LLM/PySR proposal or reconstruct why a discarded proposal lost. The current Exp2 wrapper makes this distinction even more important: it does **not** pass `use_llm=True`, so the candidate-visibility issue in the Exp2 run is primarily visibility into PySR's inner Pareto/search selection, not evidence that an LLM candidate Pareto stage was active.

I also did not locate a dedicated `ScientificContract`/typed-contract object in the Exp2 execution path. What is directly present is metadata for variable descriptions/units and a validator interface that accepts units, bounds, and test data. Those are valuable typed inputs, but they should not be described as a fully enforced scientific contract unless the audit can show, for each equation, the populated metadata, the exact values passed through the adapter, and the resulting validator decisions. In particular, post-discovery validation is not the same as enforcing dimensional and physical constraints during symbolic candidate generation.
