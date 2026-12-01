# Audit report: FullSupportBarDistribution fix

Date: 2026-11-29. Scope: `pfns/model/bar_distribution.py` (BD) and `tests/model/test_bar_distribution.py` (TF) on branch `fix/full-support-bar-distribution`. Environment of all runs: Python 3.12.12, torch 2.11.0+cu128, NVIDIA GeForce RTX 4050 Laptop GPU, Windows 11.

Terms: FS = `FullSupportBarDistribution`. b[0] < … < b[K] are the borders, p_i = softmax(logits)_i, w_i = b[i+1] − b[i]. "Upstream" = `SamuelGabriel/PFNs` commit `f04d3cad1d4d464f1039ec04d55b8f004b60494a` (head of `main` on 2026-11-29).

## 1. Summary

- The change fixes the FS methods `pdf`, `cdf`, `icdf`, `ei`, `mean_of_square` and `mode`, and `BarDistribution.sample`, so that they agree with the density that `FS.forward` (the training loss) defines.
- `forward`, `__init__`, the buffers and `get_bucket_borders` do not change. `forward` gives bitwise equal outputs and gradients before and after the change.
- Verified domain: float32 logits. With float64 logits, `icdf`, `quantile` and `ucb` can select a wrong inner bucket, and `ei`/`pi` convert a Python-float `best_f` to float32. This behavior comes from unchanged upstream code, and upstream gives the same values (section 4.3). The change does not cause it and does not fix it.
- The upstream test suite does not pass completely: 5 tests fail. The same 5 tests fail with identical errors on unmodified upstream. None of them uses BD (section 6).
- TF has 65 test cases (5 upstream, 60 new). All pass with the fix. 51 of the 60 new cases fail with the upstream BD (section 7).
- Two trained FS checkpoints load strictly and give bitwise equal logits with the earlier fork version and with this branch (section 8).

## 2. Base

The change was first made in a separate repository. Its history: `3ff8913` (import of the upstream files) → `9d24101` (letter-case repair of the package folder `PFNs/` → `pfns/`) → `f7df34c` (fix, BD only) → `aa3c20f` (tests, TF only) → `1fce092` (merge).

Checks (`git ls-tree -r --full-tree`, `git rev-parse <commit>^{tree}`):

| Commit | Result against upstream `f04d3ca` |
|---|---|
| `9d24101`, parent of the first fix commit | same root tree object `9a143439bd15018375eb4b7e3723522e50bd2d37` |
| `3ff8913` | same 90 blobs; 59 paths differ only in letter case |
| `1fce092` | differs only in BD and TF; no path added or removed |

So the base of the change is upstream `f04d3ca`. The letter-case commit `9d24101` is not part of this branch. This branch is upstream `main` plus the content changes of `f7df34c` and `aa3c20f` (applied with `git apply --index`, no conflict), with three test cases removed (section 7.3), plus this report.

## 3. What the change does

Density of `FS.forward` (derived from the code): `map_to_bucket_idx` gives bucket 0 = (−inf, b[1]], inner bucket i = (b[i], b[i+1]] and bucket K−1 = (b[K−1], +inf). With hn(z; s) = (2/s)·φ(z/s) and s = w / HalfNormal(1).icdf(0.5):

- bucket 0: f(y) = p_0 · hn(b[1] − y; s_0);
- inner bucket i: f(y) = p_i / w_i;
- bucket K−1: f(y) = p_{K−1} · hn(y − b[K−1]; s_{K−1}).

| Method | Upstream behavior | Fix |
|---|---|---|
| `FS.pdf` | returns exp(+forward) = 1/density | returns exp(−forward) |
| `FS.cdf` | calls itself (infinite recursion) for inner y; raises `NotImplementedError` in the outer buckets | inner buckets as `BarDistribution.cdf`; tails p_0(1 − F(b[1] − y)) and Σ_{i<K−1} p_i + p_{K−1}F(y − b[K−1]); exact 0 and 1 at ∓inf |
| `FS.icdf` (new) | inherited: linear interpolation also in the outer buckets | tails inverted through the half-normal (`ndtri` form); −inf for left_prob ≤ 0, +inf for left_prob ≥ 1; inner buckets delegate to `BarDistribution.icdf` |
| `FS.ei` | right tail drops max(b[K−1] − f, 0); left tail returns E[min(Z, c)] | right: E[(Z − c)^+] + max(b[K−1] − f, 0); left: c − E[Z] + E[(Z − c)^+]; result cast to the logits dtype |
| `FS.mean_of_square` | fails for float64 logits | cast to the logits dtype (no change for float32) |
| `FS.mode` (new) | inherited: p/w and the bucket midpoint also in the tails | tail peaks p·hn(0) at b[1] and at the next float above b[K−1] |
| `BarDistribution.sample` | works only for 2-D logits | any number of batch dimensions; for 2-D logits the same random numbers as upstream, and for `BarDistribution` the same values |

`quantile`, `median`, `ucb` (call `icdf`) and `variance` (calls `mean_of_square`) of FS change through these methods.

## 4. Mathematics

### 4.1 Method

The reference is computed independently of the code and of TF, in float64 (numpy, scipy): adaptive quadrature of the density of section 3, root finding on its CDF, and a separate numpy sampler. Inputs: 2 border sets (the TF borders and 11 random sorted borders) × 4 logit rows (random, left-heavy, right-heavy, flat); points at every border, at the next float, in all buckets and far in the tails. A second, separate check used its own reference (mpmath, 40 digits, quadrature and bisection only), 6 border sets (also borders 95 to 105) and Monte Carlo with N = 2·10^6.

### 4.2 Results (float32 logits, float32 borders)

Source: first check, 88 of 88 checks pass.

| Quantity | Worst value |
|---|---|
| bucket convention of `forward` at every inner border and the next float | as derived, all 8 cases |
| `pdf`, relative error | 8.4e-6 |
| integral of `pdf` − 1 (Gauss-Legendre) | 1.3e-7 |
| `cdf`, absolute error | 2.3e-7 |
| `cdf`(−inf) = 0 and `cdf`(+inf) = 1 | exact |
| d`cdf`/dy − density | 2.6e-8 |
| `icdf`: \|F(icdf(u)) − u\| | 1.7e-7 |
| `icdf`: relative tail error, left / right | 3.9e-6 / 3.8e-6 |
| `median`, `ucb`, lower `ucb` vs. reference quantile | 2.0e-7, 5.6e-6, 3.7e-7 |
| `ei`, error / max(1, EI) | 2.4e-7 |
| `mean`, `mean_of_square`, `variance`, relative | 1.5e-7, 1.8e-7, 2.5e-7 |
| `mode`: density at the mode = supremum of the density | yes, all 8 cases |
| `sample`: KS test against the reference CDF (n = 4000) | all p ≥ 1e-3 |
| unchanged `FS.pi` vs 1 − `cdf` | 2.4e-7 |

With float64 borders, float64 logits and a float64 `best_f` tensor, the errors are at round-off level: `pdf` 2.8e-14 (relative), `cdf` 4.4e-16, `ei` 3.6e-15, `mean` 8.9e-16, `mean_of_square` 3.6e-15. The second check found the same level at unit scale (`ei` 1.5e-14, E[Y²] 4.2e-15, `pdf` 3.1e-14 relative); the absolute errors grow with the scale of the borders (`ei` 2.9e-13 for borders 95 to 105).

`BarDistribution.sample` with 2-D logits returns bitwise the same values as upstream for the same seed (t = 0.7 in the first check; t = 1 and 0.5, float32 and float64, in the second check).

### 4.3 Limits that the change does not cause and does not fix

1. **`icdf`, `quantile`, `ucb` with float64 logits.** `FS.icdf` delegates the inner buckets to the unchanged `BarDistribution.icdf`. That method searches `left_prob * torch.ones(...)`, which is float32. If float32(u) is on the other side of a cumulative probability than u, it selects a wrong bucket. Example (reproduced on this branch and on upstream, same value): borders `[-3, -1, -0.5, 0, 0.5, 1, 2]` (float64), probabilities `[0.1, 0.2000000005, 1e-12, 0.2, 0.2, rest]`, `icdf(0.3)` = −1.25e-9; the true quantile is −0.50000000125. The second check found `icdf(0.999999999)` = −279176.76 for borders `linspace(95, 105, 9)` and logits `randn(8)·30`. `median` (0.5 is exact in float32) and `sample` (float32 random numbers) are not affected. float32 logits are not affected.
2. **`ei` and `pi` with a Python-float `best_f` and float64 logits.** `torch.full` makes `best_f` float32. `ei` then has an error of 1.3e-8 (f = 0.3) and 5.7e-8 (f = −2.1) with the TF borders and flat logits, and 3.1e-6 for borders 95 to 105 (second check); a float64 `best_f` tensor gives 2.0e-17. The unchanged `FS.pi` raises `RuntimeError: Index put requires the source and destination dtypes match` for this input.
3. **Tail clamp in `forward`.** `forward` clamps the tail distance to at least 1e-8. The relative effect on the density is about 1e-16 for s near 1 and 3.6e-10 for outer buckets of width 2.5e-4.
4. **`FS.forward` with float64 logits and float32 borders** raises `RuntimeError: scatter(): Expected self.dtype to be equal to src.dtype`, on upstream and on this branch.
5. **`FS.pdf` calls `forward`**, so it adds to the buffer `losses_per_bucket`, as on upstream.

Code that uses float32 logits, for example a PFN with float32 output, is in the verified domain.

## 5. Unchanged parts

- **AST** (`ast.dump` per class method and top-level function, upstream BD vs. branch BD): changed `BarDistribution.sample`, `FS.pdf`, `FS.mean_of_square`, `FS.ei`, `FS.cdf`; added `FS.icdf`, `FS.mode`; nothing removed. Equal: `BarDistribution.__init__`, `BarDistribution.forward`, `FS.__init__`, `FS.forward`, `get_bucket_borders`, `map_to_bucket_idx`, `ignore_init`, `compute_scaled_log_probs`, `bucket_widths`, `num_bars`, `halfnormal_with_p_weight_before`, `assert_support`, `__setstate__`, `BarDistributionConfig`, all module-level statements.
- **Buffers**: after construction, names, order and values are equal (`borders`; FS also `losses_per_bucket`).
- **`forward`**: the upstream module and the branch module were loaded side by side. Borders `linspace(-3, 3, 21)` and 1000 quantile borders; targets at b[0], b[1], b[K−1], b[K], the next floats, NaN and ±50 outside the borders; two calls each. Outputs and logits gradients are bitwise equal on CPU (float32, float64) and CUDA (float16, float32, float64). The second check repeated this with its own inputs (also ±1e6) and also compared the y gradient: bitwise equal.
- **`losses_per_bucket` after `forward`**: bitwise equal on CPU. On CUDA it changes from run to run for upstream and for the branch: 30 runs of each module gave 6 to 7 different values (maximum difference 0.0234) with equal forward outputs. Cause: `torch.scatter` with repeated indices in the unchanged `forward`. This buffer is a diagnostic sum; the loss does not use it.
- **`get_bucket_borders`**: bitwise equal for the `ys`, `full_range` and `widen_borders_factor` inputs.

## 6. Upstream test suite

Command (as in `.github/workflows/test.yml`): `python -m pytest -ra tests/`, CUDA visible.

| Code | Passed | Failed |
|---|---|---|
| upstream `f04d3ca` | 37 | 5 |
| this branch | 97 | 5 |

**Result: the check "the complete upstream suite passes" fails.** The 5 failing tests are the same on both sides, with identical error lines. The change adds no failure. Causes (found on upstream code by the second check):

| Test | Cause |
|---|---|
| `tests/priors/test_hyperparameter_sampling.py::test_distribution_normalizers` | `UniformFloatDistConfig.normalize` (log=True) calls `torch.log` with a Python float; torch raises `TypeError` |
| `test_convert_prior_to_x_only_format.py::…::test_x_format_contains_concatenated_features_and_y` | the reference batch and the tested batch come from two unseeded `torch.rand` calls |
| `…::test_target_contains_features_and_target_y` | `get_batch` fills the feature columns of `target` with NaN; the test expects the features |
| `…::test_multiple_targets_per_input` | `get_batch` asserts `n_targets_per_input == 1`; the test uses 3 |
| `…::test_empty_hyperparameters_default` | `get_batch` passes `hyperparameters=None` on; the test expects `{}` |

None of these tests imports BD.

## 7. Test file

### 7.1 Counts

| BD version | Passed | Failed |
|---|---|---|
| this branch | 65 of 65 | 0 |
| upstream `f04d3ca` | 14 (5 upstream tests, 9 new cases) | 51 (all new) |

The 9 new cases that pass with the upstream BD are `test_full_support_ei[{spread,left_heavy,right_heavy}-{1.0,1.5,3.5}]`. These use best_f ≥ b[K−1] = 1.0, where the upstream EI formula is correct.

### 7.2 Mutation check

31 wrong versions of the changed methods were made (for example the upstream formula of each method, a wrong tail scale, a sign error, a shifted tail start, limits checked in float32, no reshape in `sample`). Each of the 60 new cases fails for at least one of them (run on the file before the removal of section 7.3; the removal does not change the other cases). A second check with 50 of its own wrong versions found the same property.

Wrong versions that pass all tests (test gaps; no test was added):

- `FS.mode` with tail density p/w;
- `FS.mode` with the scale of the other tail;
- `sample` with sorted random numbers;
- `sample` with logits·t instead of logits/t;
- `sample` with the logits of row 0 for every row;
- `sample` with the rows in reverse order.

### 7.3 Removed duplicates

`test_full_support_icdf[spread-0.5]`, `[left_heavy-0.5]` and `[right_heavy-0.5]` were removed from the parametrization. Reason: a line trace (`sys.settrace`, lines of BD) shows that each case runs the same 48 lines of `FS.icdf`, `BarDistribution.icdf`, `halfnormal_with_p_weight_before` and `bucket_widths` as the median assertion of `test_full_support_quantile_median_ucb`. The median assertion runs only one more line (`BarDistribution.median`). Both use the same borders and the same three logit rows (bucket choice inner, left, right), with left_prob 0.5. They compare bitwise equal values with the same reference `quantile(0.5)`, with tolerance 1e-5 (`approx(rel=1e-5, abs=1e-5)` and `allclose(atol=1e-5)`). No other test duplicates another test.

## 8. Checkpoints

Two trained FS models (1000 buckets) of the thesis work: SHA-256 `59362ab85eff487ec9dd62fee7cab632e12cc9eb8ad82a43b92213a9c220d2f4` and `b88e17b9a5673bcff54acb4673c86e44a08d5bc4a77d2ddfb1bd09fffd4d211a`. A model-only loader (`TransformerConfig.from_dict`, `create_model`, `load_state_dict(strict=True)`) loads both with no missing and no unexpected keys, with the code of `1fce092` and with this branch. On fixed inputs (4 functions, 20 context points, 64 queries), logits and the FS values `mean`, `variance`, `ei(0)`, `median` and `cdf(0)` are bitwise equal on CPU and CUDA. Note: `1fce092` holds the same BD as this branch before the test removal, so this check proves the load path, not a difference between versions.

## 9. Lint

black 24.4.2 and usort 1.0.8.post1 (`--check`) leave BD and TF unchanged. flake8 with flake8-bugbear and the repository `.flake8` reports nothing. The second check also ran ufmt 2.8.0 with ruff-api 0.1.0 and flake8 7.0.0 with flake8-docstrings: no change, no finding.

## 10. Double check

A second reviewer checked 50 claims of the first check without access to its evidence and with its own scripts. Result: 44 confirmed; 2 confirmed with a limit (the mutation property was checked with the reviewer's own 50 wrong versions, and the list of surviving wrong versions was incomplete); 4 disproved:

| Claim | Finding | How this report states it |
|---|---|---|
| `icdf` is the inverse of the CDF in all buckets | false for float64 logits | section 4.3, item 1; verified domain float32 |
| `quantile`, `median`, `ucb` return the quantiles | false for `quantile` and `ucb` with float64 logits | section 4.3, item 1 |
| float64 errors are at round-off level | false for `icdf` (float64 logits) and for `ei` with a Python-float `best_f`; bounds depend on scale | section 4.2 (float64 `best_f` tensor only), section 4.3, item 2 |
| no test duplicates another test | the three `icdf[*-0.5]` cases repeat the median assertion | confirmed by a line trace; removed (section 7.3) |

The second reviewer also found the causes of the 5 upstream failures (section 6), three more surviving wrong versions (section 7.2) and the `FS.pi` error (section 4.3, item 2).
