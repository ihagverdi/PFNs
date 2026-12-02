# Audit report: follow-up fixes

Date: 2026-12-02. Scope: branch `audit/follow-up`, 5 fix commits and this report on top of `72e893d` (`main` after the merge of `audit/shared`, `audit/tabpfn-v2` and `audit/traditional-pfn`). Environment of all runs: Python 3.12.12, torch 2.11.0+cu128, NVIDIA GeForce RTX 4050 Laptop GPU (compute capability 8.9), Windows 11.

## 1. Summary

- The branch fixes 5 bugs: two in `compute_loss`, one in distributed training without training rows, one in `save_checkpoint` and one in the choice of grouped-query attention. Each fix is one commit with its own regression test.
- Each new test passes with its fix and fails when the sources that the fix changes are reset to the parent commit (section 4).
- Test suite: 162 passed and 5 failed on the base, 174 passed and 5 failed on this branch. The 5 failures are the same on both sides (section 5).
- The checks of the repository's pre-commit configuration report nothing for the changed files (section 6).
- `main` has not moved since the base, so the branch merges into `main` without conflict (section 7).
- Distributed runs no longer fail at the first batch without training rows, a failed checkpoint save now stops training, and GPUs with compute capability 10.x or 12.x use grouped-query attention. Otherwise, runs of `train` do not change, apart from floating-point rounding on those GPUs (section 8).
- One more point was checked and needs no fix: the feature embeddings of `8eee959` under CUDA autocast and `torch.compile` (section 9).

## 2. Audit scope and method

The follow-up checked six points on `main` after the merge of the audit branches:

- the gradients of `compute_loss` with `GaussianNLLLoss` and NaN targets, after `12f2663`;
- `compute_loss` with `CrossEntropyLoss` without class weights, after `0bc2ba3`;
- distributed training when the item attention returns its input without training rows, after `8d16b0f`;
- the feature embeddings under CUDA autocast and `torch.compile`, after `8eee959`;
- `save_checkpoint`, which swallowed exceptions;
- the compute capability check for grouped-query attention.

The last two were findings left unchanged in `shared_fixes.md`, section 9; this report supersedes those two entries.

Each point was first reproduced on `72e893d`. A point was patched only if a failing test or a reproduction confirmed it. The distributed training failure had more than one possible fix; the choice is described with its fix in section 3.

## 3. Fixes

| Commit | Symbol | Defect | Fix |
|---|---|---|---|
| `dfe34c7` | `compute_loss`, `GaussianNLLLoss` branch | NaN targets entered `GaussianNLLLoss` unchanged, so their losses were NaN. `compute_loss` drops these losses with `torch.where`, and in `x_only_mode` by indexing, so the loss was finite. But the backward pass multiplied the zero gradient of each dropped loss with its NaN derivative, so the gradient of the output was NaN at each NaN target. | NaN targets are replaced by 0 before the criterion, as the other branches replace them by −100. The loss does not change. |
| `e3e7ff7` | `compute_loss`, `CrossEntropyLoss` branch | The number of classes was `len(criterion.weight)`, so `nn.CrossEntropyLoss` without class weights raised a `TypeError`. | The number of classes is the last dimension of the output. |
| `92a1468` | `save_checkpoint`, new `save_atomically` | Every exception was caught and only printed, so training went on without checkpoints after a failed save. `torch.save` wrote to the checkpoint path itself, so a save that failed partway left a truncated file in place of the previous checkpoint. In a reproduction with a save that failed after writing 7 bytes, a checkpoint of 24,561 bytes became a file of 7 bytes that no longer loaded. | A failed save raises its exception after the print. Without a `save_function`, the checkpoint is written to `<path>.tmp` in the same directory, flushed to disk and moved to the path with `os.replace`. A failed save removes the temporary file. A custom `save_function` is called as before. |
| `bdab719` | `MultiHeadAttention.compute_attention_heads` | `enable_gqa` was chosen by comparing the compute capability as the string `"major.minor"` with `"8"`. As strings, `"10.0"` and `"12.0"` are smaller than `"8"`. GPUs with compute capability 10.x or 12.x therefore copied the shared keys and values to all heads instead of using grouped-query attention. The results were the same; only memory and time suffered. | The capability is compared as the tuple `(major, minor)` with `(8, 0)`. |
| `80671aa` | `train`, `DistributedDataParallel` | Without training rows (`single_eval_pos=0`), the item attention returns its input since `8d16b0f`, so its weights get no gradient in that step. `train` built `DistributedDataParallel` without `find_unused_parameters`, so the step after such a step raised `RuntimeError: Expected to have finished reduction in the prior iteration`. `BatchShapeSamplerConfig` draws `single_eval_pos=0` with its defaults. | `train` passes `find_unused_parameters=True`. The unused weights keep no gradient, as without DDP, so the optimizer leaves them unchanged in that step. In exchange, DDP traverses the autograd graph after each forward pass. |

For `80671aa`, three other fixes were considered:

- **Attend over the empty set of training rows.** Attention over zero keys returns zeros with finite gradients on the CPU and on CUDA in float32, float16 and bfloat16.
- **Add the item attention weights times zero to the output of the layer.**
- **Exclude `single_eval_pos=0` from the batch shapes.**

The first two pass under DDP, but they give the weights a zero gradient instead of none. Adam then still moves the weights in such steps by their momentum, in distributed runs and on one process alike. The third changes the training distribution.

## 4. Verification of each fix

For each fix commit, its new tests ran twice: with the commit, and with the files outside `tests/` that the commit changes reset to the parent commit.

| Commit | New tests (cases) | With the fix | Parent sources |
|---|---|---|---|
| `dfe34c7` | `test_compute_loss_gaussian_nll_nan_targets_give_finite_gradients` (`x_only_mode` false and true) | 2 passed | 2 failed |
| `e3e7ff7` | `test_compute_loss_cross_entropy_without_class_weights` | passed | failed |
| `92a1468` | `test_failed_checkpoint_save_raises` (custom and default save function), `test_failed_checkpoint_save_keeps_the_previous_checkpoint` | 3 passed | 3 failed |
| `bdab719` | `test_grouped_query_attention_by_compute_capability` (7.5, 8.0, 9.0, 10.0, 12.0) | 5 passed | 2 failed; the cases 7.5, 8.0 and 9.0 pass, as the string comparison gives the right answer for them |
| `80671aa` | `test_distributed_training_through_steps_without_training_rows` | passed | failed with `Expected to have finished reduction in the prior iteration` |

`test_grouped_query_attention_by_compute_capability` replaces the CUDA queries by stand-ins, since the GPU of these runs has compute capability 8.9. It also checks the attention output against a reference.

`test_distributed_training_through_steps_without_training_rows` runs `train` in one process of the gloo backend on the CPU. The batch shapes have no training rows at every second step. `train` initializes NCCL, which Windows lacks, so the test replaces `init_dist`. It also replaces `DistributedDataParallel` by a subclass that drops the GPU arguments `device_ids` and `output_device` and passes all others on.

A separate check built DDP with the arguments of `train` in two gloo processes on the CPU, with steps of `single_eval_pos` 3, 0 and 3:

- Without the fix, the third step failed in the same way for the traditional PFN, TabPFN v2, and TabPFN v2 with `multiquery_item_attention_for_test_set`.
- With `find_unused_parameters=True`, the TabPFN v2 run went through. The output weights of the item attention had no gradient in the step without training rows, and Adam left them unchanged.

## 5. Test suite

Command: `python -m pytest -p no:cacheprovider` on `tests/`, CUDA visible.

| Code | Result |
|---|---|
| base `72e893d` | 162 passed, 5 failed |
| this branch | 174 passed, 5 failed |

The 5 failures are the same on both sides and do not concern this change: `tests/priors/test_hyperparameter_sampling.py::test_distribution_normalizers` and four tests in `tests/priors/test_convert_prior_to_x_only_format.py`. Their causes are in the report `full_support_bar_distribution.md`, section 6.

The 66 tests of the thesis experiments, which import this package, pass on the base and on this branch.

## 6. Lint

The pre-commit configuration of the repository was run with its pinned versions on every Python file that the branch changes:

- ufmt 2.8.0 with black 24.4.2, usort 1.0.8.post1, ruff-api 0.1.0 and stdlibs 2024.1.28;
- flake8 7.0.0 with flake8-docstrings and flake8-bugbear, settings of `.flake8`.

ufmt would change nothing and flake8 reports nothing, on the base and on this branch.

## 7. Merge into main

`main` has not moved since `72e893d`, the base of this branch, so the branch merges into `main` without conflict, and the merge has the tree of this branch.

## 8. Effect on existing models and runs

- `dfe34c7`, `e3e7ff7`: `train` with a `TransformerConfig` builds neither criterion: it supports the bar distributions and `CrossEntropyLoss` with class weights. Its runs therefore do not change. Only code that calls `compute_loss` with these criteria changes: `GaussianNLLLoss` with NaN targets now gives finite gradients, and `CrossEntropyLoss` without class weights no longer raises.
- `92a1468`: a failed save now stops training with its exception, and the previous checkpoint stays loadable. During a save, the file `<path>.tmp` exists next to the checkpoint. Saved checkpoints load as before.
- `bdab719`: on GPUs with compute capability 10.x or 12.x, attention now uses `enable_gqa` of `scaled_dot_product_attention` instead of copying the keys and values to all heads. The results agree up to floating-point rounding; the test compares both paths on the CPU with a tolerance of 1e-5. On GPUs with a lower capability, such as the GPU of these runs, nothing changes.
- `80671aa`: only distributed runs change. Before, they failed at the step after the first batch without training rows, which the default batch shape sampler draws with probability 1/`max_seq_len` per step. Runs in one process do not change.

## 9. Checked without a fix: feature embeddings under autocast and `torch.compile`

Setup: `TableTransformer` with attention between features (TabPFN v2), `emsize` 16, 2 layers, 2 heads, `zero_init=False`; 4 features, 6 training and 4 test rows. All four embedding kinds were checked: `normal_rand_vec`, `uni_rand_vec`, `learned` and `subspace`. Reference: float32 on the CPU; the largest output values are 0.41 to 0.49. Entries: maximum absolute difference over the four kinds.

| Check | Result |
|---|---|
| CUDA float32 | Outputs differ by at most 1.8e-7. Embeddings are bitwise equal, except `subspace` with 1.2e-7. |
| CUDA autocast float16 | No error, finite outputs. Outputs differ by at most 5.1e-4, embeddings by at most 5.3e-4. |
| CUDA autocast bfloat16 | No error, finite outputs. Outputs differ by at most 3.6e-3, embeddings by at most 6.0e-3. |
| Backward pass under autocast, training mode | Finite gradients in float16 and bfloat16. The weights of the `learned` and `subspace` embeddings get gradients. |
| `torch.compile`, backends `eager` and `aot_eager` | Runs on the CPU in float32 (evaluation and training), on CUDA in bfloat16 (evaluation) and in float16 (training). Compiled outputs equal the outputs without compilation exactly, and repeated calls are bitwise equal. |
| Graph breaks | 10 in the model, 1 of them in `add_embeddings`: dynamo cannot trace the construction of `torch.Generator`. On the parent of `8eee959` the model had 11, with the one in `add_embeddings` at `torch.get_rng_state` in `isolate_torch_rng`. |

The differences under autocast are of the size of the rounding of float16 and bfloat16. `8eee959` added no graph break and removed one. The Inductor backend could not be tested: on the CPU it needs the MSVC compiler `cl`, and on CUDA it needs Triton, and neither is installed on this machine.
