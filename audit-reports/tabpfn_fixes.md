# Audit report: fixes to the TabPFN v2 architecture

Date: 2026-12-02. Scope: branch `audit/tabpfn-v2`, 3 fix commits and this report on top of `cbe6e97` (head of `fix/full-support-bar-distribution`). Environment of all runs: Python 3.12.12, torch 2.11.0+cu128, NVIDIA GeForce RTX 4050 Laptop GPU, Windows 11.

## 1. Summary

- The branch fixes 3 bugs in parts of the TabPFN v2 architecture (`attention_between_features=True`): the random feature embeddings, and the rotary position embedding (RoPE) together with the train-state cache, which only this architecture supports. Each fix is one commit with its own regression test.
- Each new test passes with its fix and fails when the sources that the fix changes are reset to the parent commit (section 4).
- Test suite: 97 passed and 5 failed on the base, 104 passed and 5 failed on this branch. The 5 failures are the same on both sides (section 5).
- The checks of the repository's pre-commit configuration report nothing for the changed files (section 6).
- The branch merges without conflict with `audit/shared` and `audit/traditional-pfn` (section 7).
- `8eee959` changes the feature embeddings of models whose embeddings were drawn on CUDA or in half precision. Without the cache, the RoPE outputs were bitwise equal before and after in a check on the CPU and on CUDA (section 8).

## 2. Audit scope and method

The audit checked the correctness of the traditional PFN architecture (`attention_between_features=False`), the TabPFN v2 architecture (`attention_between_features=True`), their shared parts, the training code, and the modules that the experiments of the thesis import. References: Müller et al., "Transformers Can Do Bayesian Inference" (ICLR 2022), and Hollmann et al., "Accurate predictions on small data with a tabular foundation model" (Nature 2025). Out of scope: the BO and RL code, the benchmarks, speed and style.

A finding was patched only if a failing test or an unambiguous contradiction with the documented behavior confirmed it. Deliberate deviations from the papers, differences in default hyperparameters and open design questions are not part of this change. This branch holds the fixes that concern the TabPFN v2 architecture only; fixes to the shared code are on `audit/shared`, and the fix to the traditional architecture is on `audit/traditional-pfn`, each with its own report.

One question was checked and needs no fix: `add_embeddings` draws one embedding per feature group, not one per feature, whereas the paper says "We generate one embedding per feature". The reference implementation does the same as this code: in `PriorLabs/TabPFN` at tag `v2.0.9_` (`src/tabpfn/model/transformer.py`), `PerFeatureTransformer._forward` reshapes the input to one token per group of `features_per_group` features, and `add_embeddings` draws `torch.randn((x.shape[2], x.shape[3] // 4))`, one vector per group.

## 3. Fixes

| Commit | Symbol | Defect | Fix |
|---|---|---|---|
| `15d4095` | `TableTransformer.__init__` | Without a `seed` argument, the model drew a random seed for its feature embeddings. The seed is neither in the state dict nor in `TransformerConfig`, so a model rebuilt from its configuration and loaded from a checkpoint got other embeddings than the ones its weights were trained with, and its predictions changed. | The default seed is 0. |
| `8eee959` | `TableTransformer.add_embeddings` | The random values were drawn with the global generators, in the dtype and on the device of `x`. torch draws other values for one seed on the CPU and on CUDA, and in other dtypes, so a model trained on a GPU or under autocast saw unrelated embeddings on the CPU or in float32. | The values are drawn in float32 from a CPU generator seeded with the seed of the model, then moved to the device and dtype in use. The global random state is no longer touched. |
| `ed0a6de` | `MultiHeadAttention.compute_qkv`, `MultiHeadAttention._compute` | With `use_rope` and `cache_trainset_representation`, the keys of the training rows were cached before RoPE rotated them. A later call with test rows only rotated the cached keys with the rope values of the test rows, which belong to other rows, and wrote the result back to the cache, so each further call rotated them again. The predictions differed from those without the cache, and with fewer test rows than training rows the call failed on a shape assertion. | `compute_qkv` applies RoPE before it caches the keys, and keys taken from the cache are not rotated again. |

## 4. Verification of each fix

For each fix commit, its new tests ran twice on a separate worktree: with the commit, and with the files outside `tests/` that the commit changes reset to the parent commit.

| Commit | New tests (cases) | With the fix | Parent sources |
|---|---|---|---|
| `15d4095` | `test_reloaded_model_has_the_same_feature_embeddings` | passed | failed |
| `8eee959` | `test_feature_embeddings_do_not_depend_on_dtype_or_device` (4 embedding kinds) | 4 passed | 3 failed; the case `learned` passes, because its random indices were drawn on the CPU before as well |
| `ed0a6de` | `test_rope_with_cached_trainset` (4 training and 6 test rows; 6 training and 3 test rows) | 2 passed | 2 failed |

`test_feature_embeddings_do_not_depend_on_dtype_or_device` compares CUDA with the CPU only when CUDA is available; it was available in these runs.

## 5. Test suite

Command: `python -m pytest -p no:cacheprovider tests/` in a worktree of each commit, CUDA visible.

| Code | Result |
|---|---|
| base `cbe6e97` | 97 passed, 5 failed |
| this branch | 104 passed, 5 failed |

The 5 failures are the same on both sides and do not concern this change: `tests/priors/test_hyperparameter_sampling.py::test_distribution_normalizers` and four tests in `tests/priors/test_convert_prior_to_x_only_format.py`. Their causes are in the report `full_support_bar_distribution.md`, section 6.

The 65 tests of the thesis experiments, which import this package, pass on the base, on this branch and on the merge of section 7.

## 6. Lint

The pre-commit configuration of the repository was run with its pinned versions (ufmt 2.8.0 with black 24.4.2, usort 1.0.8.post1, ruff-api 0.1.0 and stdlibs 2024.1.28; flake8 7.0.0 with flake8-docstrings and flake8-bugbear, settings of `.flake8`) on every Python file that the branch changes. ufmt would change nothing and flake8 reports nothing, on the base and on this branch.

## 7. Merge with the other audit branches

`audit/tabpfn-v2` merges with `audit/shared` and `audit/traditional-pfn` without conflict. Test suite of the merge: 144 passed, 5 failed, with the same 5 failures as in section 5.

## 8. Effect on existing models

Comparison of the base and this branch: `TableTransformer` with `ninp=64`, `seed=1` and 5 feature groups; half precision under autocast, as in mixed precision training. Entries: maximum absolute difference of the embeddings.

| Embedding kind | CPU float32 | CPU bfloat16 | CUDA float32 | CUDA bfloat16 | CUDA float16 |
|---|---|---|---|---|---|
| `normal_rand_vec` | bitwise equal | 4.64 | 4.92 | 4.92 | 4.93 |
| `uni_rand_vec` | bitwise equal | 1.93 | 1.90 | 1.90 | 1.90 |
| `learned` | bitwise equal | bitwise equal | bitwise equal | bitwise equal | bitwise equal |
| `subspace` | bitwise equal | 2.85 | 2.97 | 2.96 | 2.97 |

- `8eee959`: models with `learned` embeddings, and models whose embeddings were drawn on the CPU in float32, keep their embeddings. Models with the other kinds that were trained on CUDA or under autocast were trained with embeddings that this branch no longer draws. They need retraining, or the base code with inference on the device and in the dtype of their training.
- `15d4095`: models built with an explicit seed do not change. A model built without a seed had a random seed that was never saved, so its embeddings could not be reproduced before this change either.
- `ed0a6de`: without the cache, the outputs of a model with `use_rope` (2 layers, 4 training and 6 test rows) are bitwise equal on the base and on this branch, on the CPU and on CUDA. Only calls that use the cache change.
