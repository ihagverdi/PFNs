# Audit report: fix to the traditional PFN architecture

Date: 2026-12-02. Scope: branch `audit/traditional-pfn`, 1 fix commit and this report on top of `cbe6e97` (head of `fix/full-support-bar-distribution`). Environment of all runs: Python 3.12.12, torch 2.11.0+cu128, NVIDIA GeForce RTX 4050 Laptop GPU, Windows 11.

## 1. Summary

- The branch fixes one bug of the traditional PFN architecture (`attention_between_features=False`): emptying the train-state cache raised an `AssertionError`. The severity is low: this architecture cannot use the train-state cache at all (`PerFeatureLayer` asserts that `cache_trainset_representation` needs `attention_between_features`), so only the reset call failed.
- The new test passes with the fix and fails when the source that the fix changes is reset to the parent commit (section 4).
- Test suite: 97 passed and 5 failed on the base, 98 passed and 5 failed on this branch. The 5 failures are the same on both sides (section 5).
- The checks of the repository's pre-commit configuration report nothing for the changed files (section 6).
- The branch merges without conflict with `audit/shared` and `audit/tabpfn-v2` (section 7).
- The fix changes no output of existing models (section 8).

## 2. Audit scope and method

The audit checked the correctness of the traditional PFN architecture (`attention_between_features=False`), the TabPFN v2 architecture (`attention_between_features=True`), their shared parts, the training code, and the modules that the experiments of the thesis import. References: Müller et al., "Transformers Can Do Bayesian Inference" (ICLR 2022), and Hollmann et al., "Accurate predictions on small data with a tabular foundation model" (Nature 2025). Out of scope: the BO and RL code, the benchmarks, speed and style.

A finding was patched only if a failing test or an unambiguous contradiction with the documented behavior confirmed it. Deliberate deviations from the papers, differences in default hyperparameters and open design questions are not part of this change. This branch holds the fix that concerns the traditional architecture only; fixes to the shared code are on `audit/shared`, and fixes to the TabPFN v2 architecture are on `audit/tabpfn-v2`, each with its own report.

## 3. Fix

| Commit | Symbol | Defect | Fix |
|---|---|---|---|
| `e8a1a63` | `PerFeatureLayer.empty_trainset_representation_cache` | The method asserted that the layer has an attention between features. Layers of the traditional architecture have none, so `TableTransformer.empty_trainset_representation_cache` raised an `AssertionError` for these models, although they have nothing to empty. | The cache of the feature attention is emptied only if that attention exists. |

## 4. Verification

The new test ran twice on a separate worktree: with the commit, and with `pfns/model/layer.py` reset to the parent commit.

| Commit | New test | With the fix | Parent source |
|---|---|---|---|
| `e8a1a63` | `test_empty_cache_without_attention_between_features` | passed | failed |

## 5. Test suite

Command: `python -m pytest -p no:cacheprovider tests/` in a worktree of each commit, CUDA visible.

| Code | Result |
|---|---|
| base `cbe6e97` | 97 passed, 5 failed |
| this branch | 98 passed, 5 failed |

The 5 failures are the same on both sides and do not concern this change: `tests/priors/test_hyperparameter_sampling.py::test_distribution_normalizers` and four tests in `tests/priors/test_convert_prior_to_x_only_format.py`. Their causes are in the report `full_support_bar_distribution.md`, section 6.

The 65 tests of the thesis experiments, which import this package, pass on the base, on this branch and on the merge of section 7.

## 6. Lint

The pre-commit configuration of the repository was run with its pinned versions (ufmt 2.8.0 with black 24.4.2, usort 1.0.8.post1, ruff-api 0.1.0 and stdlibs 2024.1.28; flake8 7.0.0 with flake8-docstrings and flake8-bugbear, settings of `.flake8`) on every Python file that the branch changes. ufmt would change nothing and flake8 reports nothing, on the base and on this branch.

## 7. Merge with the other audit branches

`audit/traditional-pfn` merges with `audit/shared` and `audit/tabpfn-v2` without conflict. Test suite of the merge: 144 passed, 5 failed, with the same 5 failures as in section 5.

## 8. Effect on existing models

None. The fix only lets a reset call return that raised an error before; the forward pass does not change.
