# Audit report: learning rate schedule per optimizer update

Date: 2026-12-06. Scope: branch `fix/lr-schedule-per-step`, one change and this report on top of `9d0ce17` (`main` after the merge of `fix/skipped-steps-mixed-precision`). Environment of all runs: Python 3.12.12, torch 2.11.0+cu128, NVIDIA GeForce RTX 4050 Laptop GPU, Windows 11.

## 1. Summary

- `train` stepped the learning rate scheduler once per epoch and gave it its warmup and its length in epochs. The learning rate was 0 during all of epoch 1, it changed in jumps, and its curve depended on how the steps of a run were split into epochs. `shared_fixes.md` lists this as an open point.
- The branch steps the scheduler once per optimizer update. The schedule, `get_cosine_schedule_with_warmup`, and the fields and defaults of `MainConfig` are unchanged: warmup still lasts `warmup_epochs` epochs of training.
- The new curve equals the old one at the first step of every epoch and follows the warmup line and the cosine in between.
- A checkpoint now stores the state of the scheduler. A checkpoint of the code before this change still resumes.
- 12 new test cases pass with the change and fail on the parent code. Six mutations of the change each fail at least one of them (section 5).
- Test suite: 177 passed and 5 failed on the base, 189 passed and 5 failed on this branch. The 5 failures are the same on both sides (section 6).

## 2. Defect

The schedule of `get_cosine_schedule_with_warmup` is `peak × f(position)`: `f` rises linearly from 0 to 1 over the warmup and then falls along a cosine to 0. The function counts positions in calls of `scheduler.step()`. `train` called it once after each epoch, with `warmup_epochs` and `epochs` as the two lengths. Three consequences:

- Epoch 1 runs at position 0, where the rate is 0. With AdamW at rate 0 the weights do not change; only the moment estimates do. All steps of the first epoch are lost.
- The rate is constant within an epoch. The same number of steps gives a different curve for each split into epochs, although an epoch is only a unit of logging and checkpoints: the data is drawn from the prior and never repeats.
- With few epochs the curve loses its shape. With the defaults of `MainConfig`, 10 epochs and 10 warmup epochs, the rate rises to 0.9 of the peak in the last epoch and never decays.

The upstream code has stepped per epoch since its first commit, and the call carried the note "todo move warmup epochs into scheduler args, ideally as steps instead!?". The loss and the gradients were correct; models trained with the old code are valid.

The table gives both curves for a run of 625 epochs of 1000 steps with 10 warmup epochs and a peak of 1e-4, computed with `get_cosine_schedule_with_warmup`.

| Point of the run | Before | After |
|---|---|---|
| Epoch 1, first step | 0 | 0 |
| Epoch 1, second step | 0 | 1e-8 |
| Epoch 1, after 500 steps | 0 | 5e-6 |
| Epoch 2, first step | 1e-5 | 1e-5 |
| Epoch 2, after 500 steps | 1e-5 | 1.5e-5 |
| Epoch 10, last step | 9e-5 | 9.999e-5 |
| Epoch 11, first step | 1e-4 | 1e-4 |
| Epoch 625, last step | 6.5e-10 | 6.5e-16 |

In this run the two curves differ by at most 0.1 of the peak during warmup and by at most 0.0026 of the peak after it. Their sums over all steps are equal. The old curve has 1000 steps at rate 0, the new one has 1.

## 3. Change

| Symbol | Before | After |
|---|---|---|
| `train` | Built the scheduler with `warmup_epochs` and `epochs`, and stepped it after each epoch. | Builds it with `warmup_epochs × updates per epoch` and `epochs × updates per epoch`. An epoch has `len(data_loader) // aggregate_k_gradients` updates. It no longer steps the scheduler. |
| `train` | No check of the settings that the schedule needs. | Raises a `ValueError` if `aggregate_k_gradients` is below 1, if `warmup_epochs` is negative, or if `aggregate_k_gradients` does not divide the number of steps per epoch. |
| `train_or_evaluate_epoch` | Did not know the scheduler. | Takes the scheduler and steps it after each optimizer update that was taken. An evaluation must not get a scheduler. |
| `train_or_evaluate_epoch`, `EpochResult`, `Metrics.get_epoch_result` | The epoch line and `epoch/learning_rate` showed the one rate of the epoch. No rate was logged per step. | The rate is read at the start of each step, before the scheduler sets the rate of the next update. It is logged as `step/learning_rate`, and the rate of the last update of the epoch is returned in `EpochResult.learning_rate` for the epoch line and `epoch/learning_rate`. |
| `save_checkpoint` | Saved no scheduler state. | Saves the state of the scheduler as `scheduler_state_dict`, if it gets a scheduler. |
| `load_checkpoint` | Stepped a new scheduler once per finished epoch. | Loads `scheduler_state_dict`. For a checkpoint without it, calls `move_scheduler` with the number of updates of the finished epochs, from the config of the run or else the config in the checkpoint. |
| `move_scheduler` (new) | | Puts a `LambdaLR` and the learning rate of its optimizer into the state after a given number of updates, without stepping through them. |

## 4. Decisions

**The scheduler counts optimizer updates.** The learning rate scales one update of the weights. With gradient accumulation an update takes `aggregate_k_gradients` steps, so the scheduler counts updates and not steps.

**A skipped update does not step the scheduler.** `train_or_evaluate_epoch` skips an update whose gradient is inf or NaN, and so does the `GradScaler`. The schedule counts the updates that were taken:

- A scaler that starts with too large a loss scale skips updates until the scale has backed off. These updates would use up a part of the warmup without a change of the weights.
- `LRScheduler.step` of torch 2.11 notes that it is to be called after the optimizer's step. It warns if its first call comes before the first optimizer step, which would be the case for a skipped first update.

A run with skipped updates thus ends shortly before the end of the schedule, at a rate slightly above 0.

**The checkpoint stores the scheduler state.** With skipped updates, the position of the scheduler is no longer a function of the epoch, so it is stored. For a `LambdaLR` whose schedule is a function, as here, the state holds the position, the base and the last rates and counters, and not the function. It loads with `torch.load(weights_only=True)`. Loading it takes no scheduler step and raises no warning.

**A checkpoint without scheduler state still resumes.** Such a checkpoint is from the code before this change and holds no count of skipped updates. The scheduler is placed at the first update of the next epoch, where the old and the new curve agree. `move_scheduler` builds a `LambdaLR` at that position, which sets the learning rate of the optimizer, and loads its state into the scheduler of the run. It sets `initial_lr` in the parameter groups if no scheduler has set it. The state then equals that of a scheduler that stepped through the updates. This uses the private counter `_step_count` of `LRScheduler`, which only decides whether the warning above can appear.

**Logged rates are the rates of the updates.** After the last update of an epoch the scheduler already holds the rate of the next epoch, and 0 after the last epoch. The logs therefore use the rate read before the scheduler step.

**Left as it is.**

- `get_cosine_schedule_with_warmup` is unchanged, so the rate of the first update is 0, as in the Hugging Face function that it copies. That is one update instead of one epoch.
- The fields and defaults of `MainConfig` are unchanged. With the defaults, 10 epochs and 10 warmup epochs, a run is warmup only. The warmup is a number of epochs, so its share of a run depends on `epochs`.

## 5. Verification

### New tests

All are in `tests/test_train.py` and train with `train` on the CPU. A global optimizer hook records the learning rate of each update that is taken, and the expected values come from the formula of the schedule written out in the test.

| Test (cases) | Checks |
|---|---|
| `test_learning_rate_follows_the_schedule_at_each_update` | 4 epochs of 5 steps with 2 warmup epochs: the 20 rates follow the schedule, differ within the first epoch, and the peak is at update 10 and nowhere else. |
| `test_schedule_counts_updates_with_gradient_accumulation` | 3 epochs of 4 steps with `aggregate_k_gradients` 2: 6 updates follow the schedule of 2 warmup updates and 6 updates in all. |
| `test_skipped_updates_do_not_advance_the_schedule` (without a scaler, with an enabled CPU `GradScaler`) | A NaN loss at the steps 0, 2 and 3 of 6: the three taken updates have the first three rates of the schedule, the scheduler ends at position 3, and PyTorch gives no warning about the order of the steps. |
| `test_resume_continues_the_schedule` (with and without scheduler state in the checkpoint) | A run that stops after epoch 1 of 3 and resumes has the rates and the final scheduler state of a run without a stop, and no warning. With the state, the skipped update is before the stop. |
| `test_checkpoint_without_scheduler_state_moves_the_scheduler` | A checkpoint after 2 epochs of 500 updates, written without a scheduler and without `initial_lr`: `load_checkpoint` takes at most one scheduler step, and the scheduler state and the learning rate equal those of a scheduler that stepped 1000 times. No warning. |
| `test_logged_learning_rates_are_those_of_the_updates` (`aggregate_k_gradients` 1 and 2) | `step/learning_rate`, `epoch/learning_rate` and the epoch line hold the rate of the update of their step or of the last update of their epoch. |
| `test_train_rejects_invalid_update_settings` (3 cases) | The three `ValueError`s of `train`. |

With the change, the 12 cases pass. With `pfns/train.py` and `pfns/training_utils.py` reset to the parent commit, the 12 cases fail and the 28 other tests of the file pass.

### Mutations

Each mutation was applied to `pfns/train.py` on its own, and the tests of the schedule were run.

| Mutation | Failing tests |
|---|---|
| Step the scheduler also after a skipped update | both cases of `test_skipped_updates_do_not_advance_the_schedule`, both cases of `test_resume_continues_the_schedule` |
| Log `step/learning_rate` after the scheduler step | `test_logged_learning_rates_are_those_of_the_updates` with `aggregate_k_gradients` 1 |
| Return the rate after the scheduler step in the epoch result | both cases of `test_logged_learning_rates_are_those_of_the_updates` |
| Step through the updates for a checkpoint without scheduler state | `test_checkpoint_without_scheduler_state_moves_the_scheduler`, `test_resume_continues_the_schedule` without state |
| Ignore the stored scheduler state | `test_resume_continues_the_schedule` with state |
| Count steps instead of updates per epoch | `test_schedule_counts_updates_with_gradient_accumulation`, `test_logged_learning_rates_are_those_of_the_updates` with `aggregate_k_gradients` 2 |

### Runs outside the test suite

- Mixed precision on the GPU: a small model trained for 4 epochs of 50 steps with 1 warmup epoch, stopped after epoch 2 and resumed. All 200 updates were taken. Their rates deviate from the schedule by at most 8e-15 relative, the peak is at update 50, and no warning about the scheduler appeared.
- A checkpoint of the parent code: the parent commit trained 2 of 4 epochs of 5 steps and wrote its checkpoint, which has no scheduler state. This branch resumed it. The 10 updates of the epochs 3 and 4 have the rates of the schedule at the updates 10 to 19, starting at the rate that the checkpoint holds for the optimizer, and no warning appeared.

## 6. Test suite

Command: `python -m pytest -p no:cacheprovider` on `tests/`, CUDA visible.

| Code | Result |
|---|---|
| base `9d0ce17` | 177 passed, 5 failed |
| this branch | 189 passed, 5 failed |

The 5 failures are those of the base: `tests/priors/test_hyperparameter_sampling.py::test_distribution_normalizers` and four tests in `tests/priors/test_convert_prior_to_x_only_format.py`.

The 66 tests of the thesis experiments, which import this package, pass on this branch.

## 7. Lint

ufmt 2.8.0 (black 24.4.2, usort 1.0.8.post1, ruff-api 0.1.0, stdlibs 2024.1.28) and flake8 7.0.0 (flake8-docstrings, flake8-bugbear, settings of `.flake8`) were run on `pfns/train.py`, `pfns/training_utils.py` and `tests/test_train.py`. ufmt would change nothing and flake8 reports nothing.

## 8. Effect on existing models and runs

- Trained models do not change.
- A new run with `scheduler="cosine_decay"` has other learning rates than a run of the old code with the same config, so its weights differ. The curves agree at the start of each epoch. The effect on the final loss was not measured.
- Runs with `scheduler="constant"` train as before.
- A resumed run of the old code goes on with the new curve, from the rate that it would have had.
- Checkpoints of runs with a scheduler have the new entry `scheduler_state_dict`.
- TensorBoard has the new scalar `step/learning_rate`. `epoch/learning_rate` and the epoch line now show the rate of the last update of the epoch.
- A config with `aggregate_k_gradients` below 1 or with negative `warmup_epochs` now raises an error in `train`.

## 9. Not covered

- Distributed training is covered only by the existing test with one process. Each process has its own scheduler; that all processes skip the same updates was not tested.
- The schedule was not compared with the paper of the cosine decay.
