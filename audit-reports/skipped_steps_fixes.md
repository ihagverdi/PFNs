# Audit report: skipped steps with a GradScaler

Date: 2026-12-06. Scope: branch `fix/skipped-steps-mixed-precision`, 2 fix commits and this report on top of `18ba9fe` (`main` after the merge of `audit/follow-up`). Environment of all runs: Python 3.12.12, torch 2.11.0+cu128, NVIDIA GeForce RTX 4050 Laptop GPU (compute capability 8.9), Windows 11.

## 1. Summary

- `bf69f73` skips optimizer steps with an inf or NaN gradient when training runs without mixed precision, and counts them. Steps that the `GradScaler` skipped with mixed precision were not counted. A scaler that disabled itself, as `GradScaler()` does without CUDA, took every step. This report extends the entry of `bf69f73` in `shared_fixes.md`.
- The branch fixes both: each skipped step now counts, whichever scaler the run has, and no scaler state lets a step with an inf or NaN gradient through. Each fix is one commit with its own regression test.
- Each new test passes with its fix and fails when `pfns/train.py` is reset to the parent commit (section 3).
- Test suite: 174 passed and 5 failed on the base, 177 passed and 5 failed on this branch. The 5 failures are the same on both sides (section 4).
- The checks of the repository's pre-commit configuration report nothing for the changed files (section 5).

## 2. Fixes

| Commit | Symbol | Defect | Fix |
|---|---|---|---|
| `0bfc45f` | `train_or_evaluate_epoch` | With mixed precision, the `GradScaler` skips a step whose gradients are inf or NaN and then halves its loss scale. Only the path without a scaler counted skipped steps, so the epoch line and TensorBoard reported no skipped steps for mixed precision runs, whatever the scaler skipped. | A step counts as skipped when the scaler lowers its scale in `update()`. The scaler does so only after a step that it skipped: its scale grows after a run of taken steps, and `train` uses the default backoff factor of 0.5. |
| `26d09df` | `train_or_evaluate_epoch` | Without CUDA, `GradScaler()` disables itself with a warning, so `train` with `train_mixed_precision` on a machine without a GPU gets a disabled scaler. Any scaler took the scaler branch, and a disabled scaler calls `optimizer.step()` without checking the gradients. One inf or NaN gradient then made all weights NaN. | A disabled scaler gets the check of the path without a scaler: the step runs only if the clipped gradient norm is finite, and a skipped step is counted. |

## 3. Verification of each fix

Both tests train with `train` for two epochs of three steps on the CPU, with `train_mixed_precision` and a NaN loss at the steps 1, 2 and 5. The scaler that `train` builds is replaced by the scaler under test. Each test checks four things:

- `train` built one scaler, enabled or disabled as intended;
- the epochs report 2 and 1 skipped steps;
- a global optimizer hook counts 3 optimizer steps, so the counted steps are the steps that were not taken;
- all weights are finite after training.

| Commit | New test (cases) | With the fix | Parent `train.py` |
|---|---|---|---|
| `0bfc45f` | `test_steps_skipped_by_the_grad_scaler_are_counted` (enabled CPU scaler with `growth_interval` 1 and 2000) | 2 passed | 2 failed: the epochs report 0 and 0 skipped steps |
| `26d09df` | `test_steps_with_nan_gradients_are_skipped_with_a_disabled_grad_scaler` (`GradScaler()` built with CUDA reported as unavailable) | passed | failed: the step with the first NaN loss makes the weights NaN, and the next step stops at the model's check for NaN in the embedded y |

The two cases of the first test reject weaker checks of the scale. With `growth_interval` 1, the scale grows after every taken step; with 2000, it stays the same. Two mutations of the check in `0bfc45f` were run against the test:

- counting a step when the scale changes: the case with `growth_interval` 1 fails with 3 and 3 skipped steps;
- counting a step when the scale does not grow: the case with 2000 fails with 3 and 3 skipped steps.

The existing test `test_steps_with_nan_gradients_are_skipped`, for the path without a scaler, passes unchanged.

## 4. Test suite

Command: `python -m pytest -p no:cacheprovider` on `tests/`, CUDA visible.

| Code | Result |
|---|---|
| base `18ba9fe` | 174 passed, 5 failed (`follow_up_fixes.md`, section 5, on the same tree) |
| this branch | 177 passed, 5 failed |

The 5 failures are those of the base: `tests/priors/test_hyperparameter_sampling.py::test_distribution_normalizers` and four tests in `tests/priors/test_convert_prior_to_x_only_format.py`.

The 66 tests of the thesis experiments, which import this package, pass on this branch.

## 5. Lint

ufmt 2.8.0 (black 24.4.2, usort 1.0.8.post1, ruff-api 0.1.0, stdlibs 2024.1.28) and flake8 7.0.0 (flake8-docstrings, flake8-bugbear, settings of `.flake8`) were run on `pfns/train.py` and `tests/test_train.py`. ufmt would change nothing and flake8 reports nothing.

## 6. Effect on existing models and runs

- `0bfc45f`: training does not change. Mixed precision runs now show their skipped steps in the epoch line, if there are any, and in `epoch/skipped_steps` on TensorBoard. Reading the scale costs one synchronization of the GPU with the host per step, after the optimizer step; the loop already synchronizes several times per step, for example to read the loss. The effect on the run time was not measured.
- `26d09df`: only runs with `train_mixed_precision` and a disabled scaler change, i.e. runs on a machine without CUDA or with CUDA hidden. A step with an inf or NaN gradient is now skipped instead of making the weights NaN; all other steps are the same. Runs on a GPU do not change.
