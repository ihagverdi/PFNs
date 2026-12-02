# Audit report: fixes to the shared code

Date: 2026-12-02. Scope: branch `audit/shared`, 23 fix commits, one formatting commit and this report on top of `cbe6e97` (head of `fix/full-support-bar-distribution`). Environment of all runs: Python 3.12.12, torch 2.11.0+cu128, NVIDIA GeForce RTX 4050 Laptop GPU, Windows 11.

## 1. Summary

- The branch fixes 23 bugs in code that the traditional PFN and the TabPFN v2 architecture share: the model core, the encoders, the bar distribution, the loss, the batch shapes, the data loading and the checkpoints. Each fix is one commit with its own regression test. One more commit, `0d7f22b`, formats an import of the new tests.
- Each new test passes with its fix and fails when the sources that the fix changes are reset to the parent commit (section 4).
- Test suite: 97 passed and 5 failed on the base, 136 passed and 5 failed on this branch. The 5 failures are the same on both sides (section 5).
- The checks of the repository's pre-commit configuration report nothing for the changed files (section 6).
- The branch merges without conflict with `audit/tabpfn-v2` and `audit/traditional-pfn` (section 7).
- Several fixes change the outputs of existing models or the data of existing training configurations (section 8).

## 2. Audit scope and method

The audit checked the correctness of:

- the traditional PFN architecture (`attention_between_features=False`) and the TabPFN v2 architecture (`attention_between_features=True`);
- their shared parts: encoders, attention and masking, the bar distribution, the loss and the output heads;
- the training code: the training loop, the split into training and test rows, the loss, the optimizer and scheduler steps, the batch shapes and the data loading;
- the modules that the experiments of the thesis import.

References: Müller et al., "Transformers Can Do Bayesian Inference" (ICLR 2022), and Hollmann et al., "Accurate predictions on small data with a tabular foundation model" (Nature 2025). Out of scope: the BO and RL code, the benchmarks, speed and style.

A finding was patched only if a failing test or an unambiguous contradiction with the documented behavior confirmed it. Deliberate deviations from the papers, differences in default hyperparameters and open design questions are not part of this change. Fixes that concern one architecture only are on the branches `audit/tabpfn-v2` and `audit/traditional-pfn`, each with its own report.

## 3. Fixes

### 3.1 Model

| Commit | Symbol | Defect | Fix |
|---|---|---|---|
| `8d16b0f` | `PerFeatureLayer.forward`, item attention | Without training rows (`single_eval_pos=0`), every test row attended to all other test rows, so a prediction depended on the other queries of the call. With `multiquery_item_attention_for_test_set`, the call raised an `AssertionError` on the empty KV cache. With its defaults, `BatchShapeSamplerConfig` can draw `single_eval_pos=0`, so training reaches this case. | Without training rows the item attention returns its input. Calls with training rows, with `att_src` or with the train-state cache do not change. |
| `7b04ef7` | `LayerStack.forward` | With `min_num_layers_layer_dropout`, the number of layers was drawn at random also in eval mode, so two evaluations of the same input could differ, and each evaluation advanced the global torch RNG. | Eval mode uses all layers and draws no random number. |
| `3eebc09` | `TableTransformer.forward` | With `batch_first=False`, an empty `y` (no training rows) was not transposed, so the batch size became `single_eval_pos` and the call failed with a shape error. | `y` is transposed whenever it has two dimensions. |
| `98cc07b` | `MultiHeadAttention.compute_attention_heads`, flash-attn branch | With separate k and v and d_k < d_v, v was padded into q; `F.pad` got an int instead of a padding tuple; d_k = d_v raised a `NameError`; after the padding the default scale was 1/√d_v instead of 1/√d_k. The kv-packed call ignored `softmax_scale`. | q and k are zero-padded to d_v with the scale kept at 1/√d_k, and every call passes `softmax_scale`. |

### 3.2 Encoders

| Commit | Symbol | Defect | Fix |
|---|---|---|---|
| `5e43beb` | `VariableNumFeaturesEncoderStep._fit` | The count of used features included the test rows, so a test row could change the encoding of the training rows and of all other test rows, and a train-state cache differed from a joint pass. | The count uses the training rows, as the docstring states. With fewer than two training rows all features count as used and the input is not rescaled. |
| `8170338` | `VariableNumFeaturesEncoderStep._transform` | With zero features it returned a tensor instead of a one-element tuple, and `SeqEncStep.forward` failed its assertion. | Returns a tuple. |
| `d35215f` | `NanHandlingEncoderStep._fit` | The fill mean included infinite values: one +inf made it inf, +inf with −inf made it NaN. One infinite training target made the predictions of its dataset non-finite or raised a `ValueError`. | The mean uses the finite values only. |
| `d0df8ac` | `InputNormalizationEncoderStep._fit` | With `normalize_on_train_only` and `single_eval_pos=0`, the statistics came from the test rows, so each test row depended on the other test rows. | Without training rows the step keeps its input. |
| `f4f7689` | `remove_outliers` | With one reference row the std is NaN, the bounds are NaN, and `torch.maximum`/`torch.minimum` turned every input value into NaN. | NaN bounds become −inf and +inf, so the input passes unclipped. |
| `6b29ae6` | `SeqEncStep.forward` | The dispatch tested `hasattr(self, "_fit")`, which is always true, so a step that implements only `_forward` raised `NotImplementedError`. | The dispatch tests whether the subclass overrides `_fit`. |

### 3.3 Bar distribution

| Commit | Symbol | Defect | Fix |
|---|---|---|---|
| `ec72eac` | `FullSupportBarDistribution.forward`, buffer `losses_per_bucket` | Each call added `torch.scatter(buffer, …) / n`, a copy of the old buffer with one loss per hit bucket. The buffer grew geometrically and reached inf after a few thousand calls. | The buffer accumulates the sum of the losses per bucket, divided by the number of targets that are not ignored. |
| `14fccb8` | `get_bucket_borders` | The outer borders were set after the largest `len(ys) % num_outputs` ys had been dropped, so the upper border lay below the largest ys, and the last bucket, which sets the scale of the right half-normal tail, was too narrow. | The range is taken from all ys. |
| `7ff15a7` | `get_bucket_borders(widen_borders_factor=…)` | All borders were multiplied by the factor, which scales them about zero: for ys that do not straddle zero the range no longer contained the ys, and the inner borders left the quantiles of the ys. | The outer borders move away from the center of the range by the factor; the inner borders stay. A factor below 1 is rejected. |

### 3.4 Training, batch shapes and data loading

| Commit | Symbol | Defect | Fix |
|---|---|---|---|
| `0bc2ba3` | `compute_loss`, `CrossEntropyLoss` branch | The flat losses were not reshaped to the target shape, so the means that follow raised an `IndexError`. | Reshaped as in the `MSELoss` branch. |
| `d032eff` | `AdhocPriorConfig.create_get_batch_method` | `prior_kwargs` defaults to `None`, and `**None` raised a `TypeError`. | `None` means no extra arguments. |
| `2b5168a` | `BatchShapeSamplerConfig.sample_batch_shape` | Without `fixed_num_test_instances`, `single_eval_pos` was drawn up to `max_seq_len`, so on average one batch in `max_seq_len + 1` had no test rows and no loss. | The upper bound is `max_seq_len - 1`. |
| `da759b9` | `BatchShapeSamplerConfig.sample_batch_shape` | The seed `seed + epoch * 10000 + step` repeats across epochs when an epoch has more than 10000 steps, so the batch shapes repeated. | The generator is seeded with the string `"{seed}-{epoch}-{step}"`. |
| `7839f8d` | `_BatchedIterableDataset.__iter__` | With workers, each worker yielded ceil(num_steps / num_workers) batches, so an epoch had up to num_workers − 1 extra batches, for example 6 instead of 4 with 3 workers. | Worker i yields the steps i, i + num_workers, … below num_steps. |
| `a4719fe` | `pfns.utils.set_locals_in_self` | `StandardDataLoader.__init__` calls `super()`, so its `locals()` hold the cell `__class__`; setting it as an attribute turned each instance of a subclass into a plain `StandardDataLoader` and silently dropped the overrides of the subclass. | `__class__` is skipped. |
| `5935301` | `worker_init_fn`, `StandardDataLoader`, `train` | Validation workers were seeded like training workers. With `test_priors=None` the first validation drew exactly the training batches of epoch 1. | `StandardDataLoader` takes a `seed_offset` for its workers; `train` gives the validation loader `VALIDATION_SEED_OFFSET`. |
| `f803aa0` | `train`, resume | The epoch counts of the data loader and its dataset, which choose the batch shapes and the worker seeds, restarted at their start values, so a resumed run drew the data of epoch 1 again. | After loading a checkpoint, both counts are set to the epoch at which training continues. |
| `11f001f` | `save_checkpoint`, `load_checkpoint`, `train` | The state of the `GradScaler` was not saved, so a resumed mixed precision run restarted at the initial loss scale of 65536 and skipped steps until the scale had backed off. | The scaler state is saved and restored; `train` creates the scaler before it loads the checkpoint. |
| `60fcd83` | `save_checkpoint` | For a path without a directory, `os.makedirs("")` raised `FileNotFoundError`. The function catches all exceptions and only prints them, so no checkpoint was ever saved. | The directory is created only if the path names one. |

## 4. Verification of each fix

For each fix commit, its new tests ran twice on a separate worktree: with the commit, and with the files outside `tests/` that the commit changes reset to the parent commit. The second run shows that each test detects the defect.

| Commit | New tests (cases) | With the fix | Parent sources |
|---|---|---|---|
| `8d16b0f` | `test_no_training_items_keeps_test_items_independent` (3), `test_no_context_predictions_do_not_depend_on_other_queries` (2) | 5 passed | 5 failed |
| `7b04ef7` | `test_layer_dropout_only_in_training` | passed | failed |
| `3eebc09` | `test_sequence_first_without_training_rows` (2) | 2 passed | 2 failed |
| `98cc07b` | `test_flash_attention_branch` (6) | 6 passed | 4 failed; the cases `qkv-8-8-None` and `kv-8-8-None` pass |
| `5e43beb` | `test_variable_num_features_counts_training_rows_only`, `test_default_x_encoder_does_not_use_test_rows`, `test_variable_num_features_with_fewer_than_two_training_rows` (2) | 4 passed | 2 failed; the 2 cases with fewer than two training rows pass |
| `8170338` | `test_variable_num_features_without_features` | passed | failed |
| `d35215f` | `test_nan_handling_replaces_infinite_values_by_the_finite_mean`, `test_infinite_training_target_gives_finite_predictions` | 2 passed | 2 failed |
| `d0df8ac` | `test_train_normalization_without_training_rows_does_not_use_test_rows` | passed | failed |
| `f4f7689` | `test_train_normalization_with_one_training_row` | passed | failed |
| `6b29ae6` | `test_seq_enc_step_with_forward_only` | passed | failed |
| `ec72eac` | `test_full_support_losses_per_bucket_sums_losses` | passed | failed |
| `14fccb8` | `test_bucket_borders_cover_all_ys` | passed | failed |
| `7ff15a7` | `test_widened_bucket_borders_cover_ys_and_keep_inner_borders` | passed | failed |
| `0bc2ba3` | `test_compute_loss_cross_entropy` | passed | failed |
| `d032eff` | `test_adhoc_prior_without_prior_kwargs` | passed | failed |
| `2b5168a` | `test_batch_shapes_have_test_instances` | passed | failed |
| `da759b9` | `test_batch_shapes_do_not_repeat_across_epochs` | passed | failed |
| `7839f8d` | `test_loader_yields_each_step_once` (0 and 2 workers) | 2 passed | the case with 2 workers fails; the case without workers passes |
| `a4719fe` | `test_loader_subclass_keeps_its_class` | passed | failed |
| `5935301` | `test_validation_batches_differ_from_training_batches` | passed | failed |
| `f803aa0` | `test_resume_continues_the_data_epochs` (0 and 2 workers) | 2 passed | 2 failed |
| `11f001f` | `test_checkpoint_keeps_the_loss_scale` | passed | failed |
| `60fcd83` | `test_checkpoint_in_the_working_directory` | passed | failed |

Limits of the tests:

- `test_flash_attention_branch` replaces the flash-attn functions by a reference implementation with the same arguments and the same default scale. flash-attn itself is not installed, so the branch was not run against the library.
- `test_checkpoint_keeps_the_loss_scale` checks the round trip of the scaler state through `save_checkpoint` and `load_checkpoint` with a CPU `GradScaler`. That `train` creates the scaler before it loads the checkpoint is checked by reading the code.
- The tests of `7839f8d`, `5935301` and `f803aa0` start real worker processes.

## 5. Test suite

Command: `python -m pytest -p no:cacheprovider tests/` in a worktree of each commit, CUDA visible.

| Code | Result |
|---|---|
| base `cbe6e97` | 97 passed, 5 failed |
| this branch | 136 passed, 5 failed |

The 5 failures are the same on both sides and do not concern this change: `tests/priors/test_hyperparameter_sampling.py::test_distribution_normalizers` and four tests in `tests/priors/test_convert_prior_to_x_only_format.py`. Their causes are in the report `full_support_bar_distribution.md`, section 6.

The 65 tests of the thesis experiments, which import this package, pass on the base, on this branch and on the merge of section 7.

## 6. Lint

The pre-commit configuration of the repository was run with its pinned versions (ufmt 2.8.0 with black 24.4.2, usort 1.0.8.post1, ruff-api 0.1.0 and stdlibs 2024.1.28; flake8 7.0.0 with flake8-docstrings and flake8-bugbear, settings of `.flake8`) on every Python file that the branch changes. ufmt would change nothing and flake8 reports nothing, on the base and on this branch. Before `0d7f22b`, ufmt would have joined the wrapped `pfns.train` import of `tests/test_train.py`.

## 7. Merge with the other audit branches

`audit/shared` merges with `audit/tabpfn-v2` and `audit/traditional-pfn` without conflict. Test suite of the merge: 144 passed, 5 failed, with the same 5 failures as in section 5.

## 8. Effect on existing models and configurations

These fixes change results that existing checkpoints or configurations gave before:

- `8d16b0f`: the predictions of trained models at `single_eval_pos=0`, and training on batches with `single_eval_pos=0`.
- `7b04ef7`: the evaluations of models with `min_num_layers_layer_dropout`, which now use all layers.
- `98cc07b`: the outputs of the flash-attn branch (flash-attn 1.x, float16 on CUDA) in the cases that the table in section 3.1 names.
- `5e43beb`, `d35215f`, `d0df8ac` and `f4f7689`: the encodings of models whose encoder contains these steps, in the cases that the table in section 3.2 names.
- `14fccb8` and `7ff15a7`: the borders that `get_bucket_borders` returns for new configurations. A model keeps the borders of its configuration.
- `2b5168a` and `da759b9`: the batch shapes that `BatchShapeSamplerConfig` draws, so a training run with the same seed sees other batches.
- `7839f8d` and `5935301`: the number of batches per epoch and the validation data, when the data loader uses workers.
- `a4719fe`: instances of subclasses of `StandardDataLoader`, which now keep the overrides of their class.
- `f803aa0` and `11f001f`: the data and the loss scale of runs that resume from a checkpoint. A checkpoint saved before `11f001f` holds no scaler state; `load_checkpoint` then keeps the initial scale.

`ec72eac` changes the values of the diagnostic buffer `losses_per_bucket`, which the loss does not use. The remaining fixes, `3eebc09`, `8170338`, `6b29ae6`, `0bc2ba3`, `d032eff` and `60fcd83`, only make calls work that raised an error before.
